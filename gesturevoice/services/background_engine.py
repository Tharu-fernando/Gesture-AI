"""AI Background Replacement Engine for GestureVoice.

Supports five mutually-exclusive background modes on top of MediaPipe Selfie Segmentation:
- "none"   : Original webcam background (zero overhead passthrough).
- "blur"   : Natural background blur (Low / Medium / Strong) keeping person sharp.
- "image"  : Custom image background (JPG, JPEG, PNG, WEBP) with aspect-ratio cover-crop.
- "video"  : Custom looping video background (MP4, MOV, AVI, MKV) with FPS sync & pause/resume.
- "remove" : AI background removal with RGBA alpha output + configurable solid RGB fallback
             for RGB-only outputs such as OBS Virtual Camera (NV12) and Stream Pop-Out.

Reuses an existing `segment_fn` (e.g. from `InvisibilityEngine`) when provided so only one
MediaPipe Selfie Segmenter instance runs per camera worker.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

BackgroundMode = Literal["none", "blur", "image", "video", "remove"]
BlurStrength = Literal["low", "medium", "strong"]

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
_SEG_256_PATH = _ASSETS_DIR / "selfie_segmenter_256x256.tflite"
_SEG_LANDSCAPE_PATH = _ASSETS_DIR / "selfie_segmenter.tflite"
DEFAULT_SEGMENTER_PATH = _SEG_256_PATH if _SEG_256_PATH.is_file() else _SEG_LANDSCAPE_PATH
_PRIVACY_SLATE_RGB: tuple[int, int, int] = (18, 22, 34)

# Blur tuning per strength: (downscale_factor, gaussian_kernel, sigma)
_BLUR_PRESETS: dict[str, tuple[int, int, float]] = {
    "low": (2, 15, 5.0),
    "medium": (3, 25, 9.5),
    "strong": (4, 39, 16.0),
}


@dataclass
class BackgroundStatus:
    """Snapshot of AI Background Replacement state for UI & logging."""

    mode: BackgroundMode = "none"
    blur_strength: BlurStrength = "medium"
    source_path: str = ""
    video_paused: bool = False
    remove_bg_color: tuple[int, int, int] = (11, 17, 32)  # RGB fallback for non-alpha outputs
    relight_foreground: bool = True                       # "Natural Match" switch (ON by default)
    relight_strength: float = 0.65                        # 0.0 .. 1.0 Natural Match strength
    active: bool = False
    yielded_to_invisibility: bool = False
    error: str = ""
    segmenter_ready: bool = False
    lighting_tip: str = ""                                # Tip when person & BG light directions clearly disagree
    image_warning: str = ""                               # Warning for small / blurry / wrong-shape images
    quality_tier: str = "high"                            # "high" | "balanced" | "fast" (auto slow-PC scaling)
    performance_notice: str = ""                          # Plain-language note when auto-scaled on slow PC
    match_soften: bool = True                             # Advanced: subtle BG micro-softening
    match_noise: bool = True                              # Advanced: subtle camera grain matching
    edge_refine: bool = True                              # Advanced: full-res guided edge refinement
    decontaminate: bool = True                            # Advanced: old-room edge spill removal
    last_lighting_ms: float = 0.0                         # Measured lighting match cost (ms) for telemetry


# Precomputed sRGB (uint8) -> Linear Light (float32 in [0, 1]) lookup table
_SRGB_TO_LIN = np.power(np.arange(256, dtype=np.float32) / 255.0, 2.2)


def inspect_image_quality(rgb: np.ndarray, target_aspect: float = 16.0 / 9.0) -> str:
    """Return a plain-language warning if an uploaded background image is too small, blurry, or wrong shape."""
    if rgb is None or rgb.ndim != 3 or rgb.size == 0:
        return ""
    h, w = rgb.shape[:2]
    issues: list[str] = []
    if w < 960 or h < 540:
        issues.append(f"low resolution ({w}×{h}; 1280×720+ looks sharper)")
    ar = w / float(max(1, h))
    if ar < target_aspect / 1.45:
        issues.append("tall/portrait shape (top & bottom will be cropped)")
    elif ar > target_aspect * 1.45:
        issues.append("very wide shape (left & right edges will be cropped)")

    # Check blurriness only for non-flat photographic images (std > 12 avoids flagging solid test colours)
    sample = cv2.resize(rgb, (min(w, 640), max(1, int(round(h * min(w, 640) / max(1, w))))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    if float(np.std(gray)) > 12.0:
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var < 35.0:
            issues.append("looks blurry")

    if not issues:
        return ""
    return "Image tip: " + "; ".join(issues) + "."


def cover_resize_rgb(src_rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize and center-crop `src_rgb` to `(target_h, target_w)` without stretching/distortion."""
    sh, sw = src_rgb.shape[:2]
    if sw <= 0 or sh <= 0 or target_w <= 0 or target_h <= 0:
        return np.zeros((max(1, target_h), max(1, target_w), 3), dtype=np.uint8)
    if sw == target_w and sh == target_h:
        return src_rgb

    scale = max(target_w / float(sw), target_h / float(sh))
    new_w = max(target_w, int(round(sw * scale)))
    new_h = max(target_h, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(src_rgb, (new_w, new_h), interpolation=interp)

    x0 = max(0, (new_w - target_w) // 2)
    y0 = max(0, (new_h - target_h) // 2)
    cropped = resized[y0 : y0 + target_h, x0 : x0 + target_w]
    return np.ascontiguousarray(cropped)


def load_image_rgb(path: Path | str) -> np.ndarray:
    """Load JPG/JPEG/PNG/WEBP image cleanly as uint8 RGB (honoring EXIF orientation)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p.name}")
    if p.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
        raise ValueError(f"Unsupported image format '{p.suffix}'. Supported: JPG, JPEG, PNG, WEBP.")
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im)
        rgb_im = im.convert("RGB")
        arr = np.asarray(rgb_im, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        raise ValueError(f"Invalid image data in {p.name}")
    return np.ascontiguousarray(arr)


class BackgroundReplacementEngine:
    """Real-time AI Background Replacement (Blur, Image, Video, Removal) for webcam frames."""

    def __init__(
        self,
        segment_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        segmenter_ready_fn: Callable[[], bool] | None = None,
        model_path: Path | str | None = None,
    ) -> None:
        self._external_segment_fn = segment_fn
        self._external_ready_fn = segmenter_ready_fn
        self._model_path = Path(model_path) if model_path else DEFAULT_SEGMENTER_PATH
        self._own_segmenter = None
        self._last_ts_ms: int = 0

        if self._external_segment_fn is None:
            self._init_own_segmenter()

        # Active mode configuration
        self._mode: BackgroundMode = "none"
        self._blur_strength: BlurStrength = "medium"
        self._source_path: str = ""
        self._remove_bg_color: tuple[int, int, int] = (11, 17, 32)
        self._last_error: str = ""

        # Image background cache (raw, fitted, and prepared-once lit+softened+matched copy)
        self._image_raw_rgb: np.ndarray | None = None
        self._image_cached_rgb: np.ndarray | None = None
        self._image_cached_size: tuple[int, int] = (0, 0)
        self._image_prepared_rgb: np.ndarray | None = None
        self._image_prepared_key: tuple | None = None
        self._image_warning: str = ""

        # Video background decoder & playback sync
        self._video_cap: cv2.VideoCapture | None = None
        self._video_fps: float = 30.0
        self._video_total_frames: int = 0
        self._video_paused: bool = False
        self._video_last_frame_ts: float = 0.0
        self._video_current_rgb: np.ndarray | None = None
        self._video_cached_rgb: np.ndarray | None = None
        self._video_cached_size: tuple[int, int] = (0, 0)
        self._video_loop_prev_rgb: np.ndarray | None = None
        self._video_loop_fade_remaining: int = 0
        self._video_loop_fade_total: int = 8

        # Temporal mask stability & edge refinement state
        self._prev_mask_small: np.ndarray | None = None
        self._prev_live_small: np.ndarray | None = None
        self._last_rgba: np.ndarray | None = None
        self._erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._guided_refinement: bool = True
        self._decontaminate_edges: bool = True

        # Stage 3: Natural Match (linear-light balanced BG+FG matching, skin protection, light direction)
        self._relight_foreground: bool = True   # "Natural Match" switch (ON by default)
        self._relight_strength: float = 0.65
        self._match_soften: bool = True
        self._match_noise: bool = True
        self._relight_ema: tuple[float, ...] | None = None
        self._cached_bg_lut: np.ndarray | None = None
        self._cached_fg_lut: np.ndarray | None = None
        self._locked_room_profile: tuple[float, float, float, float, float, float, float] | None = None
        self._room_drift_count: int = 0
        self._lighting_frame_idx: int = 0
        self._bg_light_dir: float = 0.0
        self._person_light_dir: float = 0.0
        self._lighting_tip: str = ""
        self._last_lighting_ms: float = 0.0
        self._lut_x = np.arange(256, dtype=np.float32)

        # Stage 4: Automatic slow-PC quality scaling & reusable 720p buffers
        self._quality_tier: str = "high"  # "high" | "balanced" | "fast"
        self._performance_notice: str = ""
        self._frame_ms_ema: float = 0.0
        self._slow_frame_streak: int = 0
        self._auto_quality_scaling: bool = True
        self._out_buf: np.ndarray | None = None
        self._solid_mask_buf: np.ndarray | None = None
        self._edge_band_buf: np.ndarray | None = None

    def _init_own_segmenter(self) -> None:
        if not self._model_path.exists():
            logger.warning("BackgroundReplacementEngine: segmenter model missing at %s", self._model_path)
            self._own_segmenter = None
            return
        try:
            from mediapipe.tasks.python import BaseOptions, vision

            opts = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self._own_segmenter = vision.ImageSegmenter.create_from_options(opts)
        except Exception as exc:
            logger.warning("BackgroundReplacementEngine: failed to initialize MediaPipe segmenter: %s", exc)
            self._own_segmenter = None

    @property
    def mode(self) -> BackgroundMode:
        return self._mode

    @property
    def blur_strength(self) -> BlurStrength:
        return self._blur_strength

    @property
    def video_paused(self) -> bool:
        return self._video_paused

    @property
    def segmenter_ready(self) -> bool:
        if self._external_ready_fn is not None:
            return bool(self._external_ready_fn())
        return self._own_segmenter is not None

    def get_last_rgba(self) -> np.ndarray | None:
        """Return the latest RGBA uint8 frame (with alpha transparency) when in 'remove' mode."""
        return self._last_rgba

    def status(self, yielded_to_invisibility: bool = False) -> BackgroundStatus:
        return BackgroundStatus(
            mode=self._mode,
            blur_strength=self._blur_strength,
            source_path=self._source_path,
            video_paused=self._video_paused,
            remove_bg_color=self._remove_bg_color,
            relight_foreground=self._relight_foreground,
            relight_strength=self._relight_strength,
            active=(self._mode != "none" and not yielded_to_invisibility),
            yielded_to_invisibility=yielded_to_invisibility,
            error=self._last_error,
            segmenter_ready=self.segmenter_ready,
            lighting_tip=self._lighting_tip,
            image_warning=self._image_warning,
            quality_tier=self._quality_tier,
            performance_notice=self._performance_notice,
            match_soften=self._match_soften,
            match_noise=self._match_noise,
            edge_refine=self._guided_refinement,
            decontaminate=self._decontaminate_edges,
            last_lighting_ms=self._last_lighting_ms,
        )

    def _reset_lighting_state(self) -> None:
        """Clear all cached lighting, direction, and prepared-BG state when switching scenes."""
        self._relight_ema = None
        self._cached_bg_lut = None
        self._cached_fg_lut = None
        self._locked_room_profile = None
        self._room_drift_count = 0
        self._lighting_frame_idx = 0
        self._bg_light_dir = 0.0
        self._person_light_dir = 0.0
        self._lighting_tip = ""
        self._image_prepared_rgb = None
        self._image_prepared_key = None

    def set_relight(self, enabled: bool | None = None, strength: float | None = None) -> BackgroundStatus:
        """Enable/disable or tune Natural Match (balanced linear-light BG & skin-safe FG match)."""
        if enabled is not None:
            self._relight_foreground = bool(enabled)
        if strength is not None:
            self._relight_strength = max(0.0, min(1.0, float(strength)))
        self._reset_lighting_state()
        return self.status()

    def set_advanced_options(
        self,
        *,
        match_soften: bool | None = None,
        match_noise: bool | None = None,
        edge_refine: bool | None = None,
        decontaminate: bool | None = None,
        auto_quality_scaling: bool | None = None,
    ) -> BackgroundStatus:
        """Configure Advanced background quality options."""
        if match_soften is not None:
            self._match_soften = bool(match_soften)
            self._image_prepared_rgb = None
            self._image_prepared_key = None
        if match_noise is not None:
            self._match_noise = bool(match_noise)
            self._image_prepared_rgb = None
            self._image_prepared_key = None
        if edge_refine is not None:
            self._guided_refinement = bool(edge_refine)
        if decontaminate is not None:
            self._decontaminate_edges = bool(decontaminate)
        if auto_quality_scaling is not None:
            self._auto_quality_scaling = bool(auto_quality_scaling)
            if not self._auto_quality_scaling:
                self._quality_tier = "high"
                self._performance_notice = ""
        return self.status()

    # ------------------------------------------------------------------
    # Mode Configuration (executed on camera thread or directly in tests)
    # ------------------------------------------------------------------

    def reset(self) -> BackgroundStatus:
        """Reset to original webcam background and release any active video decoder."""
        self._release_video()
        self._mode = "none"
        self._source_path = ""
        self._image_raw_rgb = None
        self._image_cached_rgb = None
        self._image_cached_size = (0, 0)
        self._image_warning = ""
        self._prev_mask_small = None
        self._prev_live_small = None
        self._last_rgba = None
        self._last_error = ""
        self._reset_lighting_state()
        self._quality_tier = "high"
        self._performance_notice = ""
        self._slow_frame_streak = 0
        return self.status()

    def set_blur(self, strength: BlurStrength = "medium") -> BackgroundStatus:
        self._release_video()
        st = strength.lower()
        self._blur_strength = st if st in _BLUR_PRESETS else "medium"  # type: ignore[assignment]
        self._mode = "blur"
        self._source_path = ""
        self._image_warning = ""
        self._last_rgba = None
        self._last_error = ""
        self._reset_lighting_state()
        return self.status()

    def set_remove_background(self, fallback_color: tuple[int, int, int] | None = None) -> BackgroundStatus:
        self._release_video()
        if fallback_color is not None and len(fallback_color) == 3:
            self._remove_bg_color = (
                int(max(0, min(255, fallback_color[0]))),
                int(max(0, min(255, fallback_color[1]))),
                int(max(0, min(255, fallback_color[2]))),
            )
        self._mode = "remove"
        self._source_path = ""
        self._image_warning = ""
        self._last_error = ""
        self._reset_lighting_state()
        return self.status()

    def set_image_background(self, path: Path | str) -> BackgroundStatus:
        try:
            rgb = load_image_rgb(path)
        except Exception as exc:
            logger.warning("Failed to load background image %s: %s", path, exc)
            self._last_error = f"Could not load image: {exc}"
            return self.status()

        self._release_video()
        self._image_raw_rgb = rgb
        self._image_cached_rgb = None
        self._image_cached_size = (0, 0)
        self._image_warning = inspect_image_quality(rgb)
        self._source_path = str(path)
        self._mode = "image"
        self._last_rgba = None
        self._last_error = ""
        self._reset_lighting_state()
        return self.status()

    def set_video_background(self, path: Path | str) -> BackgroundStatus:
        p = Path(path)
        if not p.is_file():
            self._last_error = f"Video file not found: {p.name}"
            return self.status()
        if p.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
            self._last_error = f"Unsupported video format '{p.suffix}'. Supported: MP4, MOV, AVI, MKV."
            return self.status()

        cap = cv2.VideoCapture(str(p))
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            self._last_error = f"Could not open video '{p.name}' (unsupported codec or corrupted file)."
            logger.warning(self._last_error)
            return self.status()

        ok, first_bgr = cap.read()
        if not ok or first_bgr is None or first_bgr.size == 0:
            cap.release()
            self._last_error = f"Could not decode frames from '{p.name}' (codec unavailable)."
            logger.warning(self._last_error)
            return self.status()

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not (1.0 <= fps <= 120.0):
            fps = 30.0

        self._release_video()
        self._video_cap = cap
        self._video_fps = fps
        self._video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._video_paused = False
        self._video_last_frame_ts = time.perf_counter()
        self._video_current_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
        self._video_cached_rgb = None
        self._video_cached_size = (0, 0)
        self._video_loop_prev_rgb = None
        self._video_loop_fade_remaining = 0
        self._image_warning = ""
        self._source_path = str(p)
        self._mode = "video"
        self._last_rgba = None
        self._last_error = ""
        self._reset_lighting_state()
        return self.status()

    def set_video_paused(self, paused: bool) -> BackgroundStatus:
        self._video_paused = bool(paused)
        if not self._video_paused:
            self._video_last_frame_ts = time.perf_counter()
        return self.status()

    def toggle_video_paused(self) -> BackgroundStatus:
        return self.set_video_paused(not self._video_paused)

    def _release_video(self) -> None:
        if self._video_cap is not None:
            try:
                self._video_cap.release()
            except Exception:
                pass
            self._video_cap = None
        self._video_current_rgb = None
        self._video_cached_rgb = None
        self._video_cached_size = (0, 0)
        self._video_total_frames = 0
        self._video_loop_prev_rgb = None
        self._video_loop_fade_remaining = 0
        self._video_paused = False

    def close(self) -> None:
        self._release_video()
        if self._own_segmenter is not None:
            try:
                self._own_segmenter.close()
            except Exception:
                pass
            self._own_segmenter = None
        self._prev_mask_small = None
        self._prev_live_small = None
        self._last_rgba = None

    # ------------------------------------------------------------------
    # AI Segmentation & Edge Refinement
    # ------------------------------------------------------------------

    def _get_raw_person_mask_small(self, rgb_small: np.ndarray) -> np.ndarray | None:
        h, w = rgb_small.shape[:2]
        if self._external_segment_fn is not None:
            try:
                if not self.segmenter_ready:
                    return None
                mask = self._external_segment_fn(rgb_small)
                if mask is None:
                    return None
                mask = np.squeeze(np.asarray(mask, dtype=np.float32))
                if mask.ndim != 2 or mask.size == 0 or not np.all(np.isfinite(mask)):
                    return None
                if mask.shape != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                return np.clip(mask, 0.0, 1.0)
            except Exception as exc:
                logger.warning("BackgroundReplacementEngine external segmentation error: %s", exc)
                return None

        if self._own_segmenter is not None:
            try:
                import mediapipe as mp

                ts_ms = int(time.perf_counter() * 1000)
                if ts_ms <= self._last_ts_ms:
                    ts_ms = self._last_ts_ms + 1
                self._last_ts_ms = ts_ms
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_small))
                result = self._own_segmenter.segment_for_video(mp_img, ts_ms)
                if result.confidence_masks:
                    raw = result.confidence_masks[0].numpy_view()
                    mask = np.squeeze(raw).astype(np.float32)
                    if mask.ndim != 2 or mask.size == 0 or not np.all(np.isfinite(mask)):
                        return None
                    if mask.shape != (h, w):
                        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                    return np.clip(mask, 0.0, 1.0)
            except Exception as exc:
                logger.warning("BackgroundReplacementEngine segmentation error: %s", exc)
                return None
        return None

    def _refine_person_mask(
        self,
        raw_mask: np.ndarray,
        live_small: np.ndarray | None = None,
    ) -> np.ndarray:
        """Refine segmentation mask: eliminate edge trembling via image-motion-gated stabilization.

        - When camera pixels around the body have NOT actually moved (even if MediaPipe's neural
          mask jitters ±0.40 on hair, shoulders, or chair edges), the silhouette stays locked so
          the background around the user's body never trembles or flickers.
        - When camera pixels DO move (head turn, arm raise, leaning), `img_motion -> 1.0` snaps
          immediately to the new mask with ZERO trailing ghosts and ZERO real-room leakage.
        """
        # Gentle 3x3 close fills interior pinholes while preserving thin fingers, glasses & headphones
        closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, self._close_kernel, iterations=1)
        # Clean flickering low-confidence exterior specks (chair headrest / wall behind raised arms)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, self._erode_kernel, iterations=1)
        cleaned = np.where(raw_mask >= 0.52, np.maximum(closed, raw_mask * 0.96), opened)
        # Firm background rejection floor (0.30) stops real-room wall patches behind raised arms/shoulders
        t = np.clip((cleaned - 0.30) / 0.56, 0.0, 1.0)
        refined = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        # Sub-pixel contour smoothing stops single-pixel stair-step crawling along shoulders & hair
        refined = cv2.GaussianBlur(refined, (3, 3), 0.75)

        if self._prev_mask_small is not None and self._prev_mask_small.shape == refined.shape:
            mask_diff = np.abs(refined - self._prev_mask_small)
            if (
                live_small is not None
                and self._prev_live_small is not None
                and self._prev_live_small.shape == live_small.shape
            ):
                # Measure real camera pixel movement (5x5 average cancels webcam sensor grain)
                rgb_diff = cv2.absdiff(live_small, self._prev_live_small)
                pix_delta = np.max(rgb_diff, axis=2).astype(np.float32)
                smooth_delta = cv2.boxFilter(pix_delta, cv2.CV_32F, (5, 5))
                img_motion = np.clip((smooth_delta - 7.0) / 15.0, 0.0, 1.0)
                # Dilate motion mask so leading/trailing silhouette edges follow movement immediately
                img_motion = cv2.dilate(img_motion, self._close_kernel, iterations=2)

                # For still camera pixels:
                # - mask jitter <= 0.10 -> 0.0 (deadzone: completely frozen silhouette!)
                # - medium neural jitter (0.10..0.55) -> 0.05 (95% locked against trembling!)
                # - full flip (>= 0.80, e.g. dark shirt against same-colour dark wall) -> gentle 0.30 catch-up
                still_blend = np.where(
                    mask_diff <= 0.10,
                    0.0,
                    np.where(mask_diff <= 0.55, 0.05, 0.05 + 0.30 * np.clip((mask_diff - 0.55) / 0.25, 0.0, 1.0)),
                ).astype(np.float32)
                blend_new = np.maximum(still_blend, img_motion)
            else:
                motion_t = np.clip((mask_diff - 0.09) / 0.22, 0.0, 1.0)
                blend_new = np.where(mask_diff <= 0.06, 0.0, 0.10 + 0.90 * motion_t).astype(np.float32)

            refined = refined * blend_new + self._prev_mask_small * (1.0 - blend_new)

        self._prev_mask_small = refined
        if live_small is not None:
            self._prev_live_small = live_small.copy()
        return np.clip(refined, 0.0, 1.0).astype(np.float32)

    def _compute_guided_coeffs_small(
        self,
        fg_small: np.ndarray,
        live_small: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Fast Guided Filter (He & Sun, 2015) linear edge coefficients at working res (~0.5 ms).

        Uses noise-resistant regularization (`eps = 0.015`) so webcam sensor grain does not cause
        edge boiling/trembling around hair or shoulders.
        """
        i_s = cv2.cvtColor(live_small, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
        p_s = fg_small
        k = (7, 7)
        mean_i = cv2.boxFilter(i_s, cv2.CV_32F, k)
        mean_p = cv2.boxFilter(p_s, cv2.CV_32F, k)
        corr_ip = cv2.boxFilter(i_s * p_s, cv2.CV_32F, k)
        corr_ii = cv2.boxFilter(i_s * i_s, cv2.CV_32F, k)
        cov_ip = corr_ip - mean_i * mean_p
        var_i = np.maximum(0.0, corr_ii - mean_i * mean_i)

        a_s = cov_ip / (var_i + 0.015)
        b_s = mean_p - a_s * mean_i
        mean_a_s = cv2.boxFilter(a_s, cv2.CV_32F, k) * (1.0 / 255.0)
        mean_b_s = cv2.boxFilter(b_s, cv2.CV_32F, k)
        return mean_a_s, mean_b_s

    def _compute_fg_spill_fill_small(
        self,
        live_small: np.ndarray,
        fg_small: np.ndarray,
    ) -> np.ndarray | None:
        """Propagate confident interior foreground colours outward across the edge band (~0.6 ms)."""
        if not self._decontaminate_edges:
            return None
        solid_s = np.clip((fg_small - 0.78) / 0.20, 0.0, 1.0).astype(np.float32)
        if float(np.sum(solid_s)) < 16.0:
            return None
        num = cv2.GaussianBlur(live_small.astype(np.float32) * solid_s[:, :, None], (13, 13), 0)
        den = cv2.GaussianBlur(solid_s, (13, 13), 0)
        valid = den > 1e-3
        fg_fill = live_small.astype(np.float32)
        fg_fill[valid] = num[valid] / den[valid, None]
        return np.clip(fg_fill, 0.0, 255.0).astype(np.uint8)

    def _composite_clean(
        self,
        fg_rgb: np.ndarray,
        bg_rgb: np.ndarray,
        live_small: np.ndarray,
        fg_small: np.ndarray,
        *,
        return_alpha_u8: bool = False,
        fg_opacity: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Single-pass fast 720p compositing with full-res Guided Filter + edge colour decontamination.

        - Confident background (`fg_u8 <= 3`): untouched background pixels (0% real room, pixel-exact).
        - Confident interior (`fg_u8 >= 248`): fast C++ SIMD `cv2.copyTo` (100% crisp original person).
        - Boundary transition band (`4 <= fg_u8 <= 247`, ~2-4% of pixels): full-resolution guided
          edge snapping + old-room colour decontamination + smooth alpha compositing.
        - `fg_opacity` in [0, 1]: smoothly fades ONLY the person into `bg_rgb` for Invisible Mode
          while keeping every background pixel 100% unchanged.
        """
        h, w = fg_rgb.shape[:2]
        sh, sw = fg_small.shape[:2]
        op = max(0.0, min(1.0, float(fg_opacity)))
        if op <= 0.005:
            out = bg_rgb.copy()
            if return_alpha_u8:
                return out, np.zeros((h, w), dtype=np.uint8)
            return out, None

        fg_u8_s = np.clip(fg_small * 255.0, 0.0, 255.0).astype(np.uint8)
        fg_u8 = cv2.resize(fg_u8_s, (w, h), interpolation=cv2.INTER_LINEAR)

        # Reuse internal scratch mask buffers (avoid per-frame mask allocs; fresh out prevents aliasing)
        if self._solid_mask_buf is None or self._solid_mask_buf.shape != (h, w):
            self._solid_mask_buf = np.empty((h, w), dtype=np.uint8)
            self._edge_band_buf = np.empty((h, w), dtype=np.uint8)
        out = bg_rgb.copy()
        solid_mask = cv2.compare(fg_u8, 247, cv2.CMP_GT, dst=self._solid_mask_buf)
        cv2.copyTo(fg_rgb, solid_mask, out)

        # Refine and composite ONLY the sparse edge band (typically 2-4% of pixels!)
        edge_band = cv2.inRange(fg_u8, 4, 247, dst=self._edge_band_buf)
        pts = cv2.findNonZero(edge_band)
        if pts is not None:
            p2 = pts.reshape(-1, 2)
            xs = p2[:, 0]
            ys = p2[:, 1]
            sx = np.minimum((xs * sw) // max(1, w), sw - 1)
            sy = np.minimum((ys * sh) // max(1, h), sh - 1)

            fl = fg_u8[ys, xs].astype(np.float32) * (1.0 / 255.0)
            px_fg = fg_rgb[ys, xs].astype(np.float32)

            if self._guided_refinement:
                a_s, b_s = self._compute_guided_coeffs_small(fg_small, live_small)
                # Sub-pixel bilinear interpolation of guided coefficients (eliminates 4x4 block jumping!)
                fx = (xs.astype(np.float32) + 0.5) * (sw / float(max(1, w))) - 0.5
                fy = (ys.astype(np.float32) + 0.5) * (sh / float(max(1, h))) - 0.5
                x0 = np.clip(np.floor(fx).astype(np.int32), 0, sw - 1)
                y0 = np.clip(np.floor(fy).astype(np.int32), 0, sh - 1)
                x1 = np.minimum(x0 + 1, sw - 1)
                y1 = np.minimum(y0 + 1, sh - 1)
                wx = np.clip(fx - x0, 0.0, 1.0)
                wy = np.clip(fy - y0, 0.0, 1.0)
                w00 = (1.0 - wx) * (1.0 - wy)
                w10 = wx * (1.0 - wy)
                w01 = (1.0 - wx) * wy
                w11 = wx * wy
                a_val = a_s[y0, x0] * w00 + a_s[y0, x1] * w10 + a_s[y1, x0] * w01 + a_s[y1, x1] * w11
                b_val = b_s[y0, x0] * w00 + b_s[y0, x1] * w10 + b_s[y1, x0] * w01 + b_s[y1, x1] * w11

                luma = 0.299 * px_fg[:, 0] + 0.587 * px_fg[:, 1] + 0.114 * px_fg[:, 2]
                q = np.clip(a_val * luma + b_val, 0.0, 1.0)
                # Cap guided pull to ±0.22 around stabilized mask so noisy webcam pixels never boil/tremble
                q = np.clip(q, fl - 0.22, fl + 0.22)
                ew = np.clip(np.minimum(fl * 6.0, (1.0 - fl) * 6.0), 0.0, 1.0) * 0.55
                alpha = np.clip(fl * (1.0 - ew) + q * ew, 0.0, 1.0)
                # Never let bright real-room walls pull outer-edge alpha upward into a halo
                alpha = np.where(fl < 0.14, np.minimum(alpha, fl), alpha)
            else:
                alpha = fl

            # Decontaminate old-room colour spill on semi-transparent fringe only
            fill_s = self._compute_fg_spill_fill_small(live_small, fg_small)
            if fill_s is not None:
                spill_w = np.clip((0.85 - alpha) / 0.72, 0.0, 1.0)[:, None]
                px_fg = px_fg * (1.0 - spill_w) + fill_s[sy, sx].astype(np.float32) * spill_w

            a1 = alpha[:, None]
            px_bg = bg_rgb[ys, xs].astype(np.float32)
            out[ys, xs] = np.clip(px_fg * a1 + px_bg * (1.0 - a1) + 0.5, 0.0, 255.0).astype(np.uint8)

            if return_alpha_u8:
                fg_u8[ys, xs] = np.clip(alpha * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

        if op < 0.995:
            # Smoothly fade ONLY the person into the exact active background (0-diff on BG pixels)
            out = cv2.addWeighted(out, op, bg_rgb, 1.0 - op, 0.0)

        if return_alpha_u8:
            fg_u8 = np.where(fg_u8 <= 3, 0, np.where(fg_u8 >= 248, 255, fg_u8)).astype(np.uint8)
            if op < 0.995:
                fg_u8 = np.clip(fg_u8.astype(np.float32) * op + 0.5, 0.0, 255.0).astype(np.uint8)
            return out, fg_u8
        return out, None

    def fail_closed_frame(
        self,
        shape: tuple[int, ...],
        rgb_frame: np.ndarray | None = None,
    ) -> np.ndarray:
        """CRITICAL PRIVACY: return a safe frame that NEVER exposes the unmasked real room.

        - image mode  -> chosen custom image background (or dark privacy slate)
        - video mode  -> current custom video frame (or dark privacy slate)
        - remove mode -> solid fallback colour (and RGBA alpha=0)
        - blur mode   -> ultra-heavy full-frame privacy blur (or dark privacy slate)
        """
        h = max(1, int(shape[0]))
        w = max(1, int(shape[1]))
        if self._mode == "image":
            bg = self._get_image_bg(w, h)
            if bg is not None:
                return bg.copy()
        elif self._mode == "video":
            bg = self._get_video_bg(w, h)
            if bg is not None:
                return bg.copy()
        elif self._mode == "remove":
            solid = np.empty((h, w, 3), dtype=np.uint8)
            solid[:, :] = self._remove_bg_color
            self._last_rgba = np.zeros((h, w, 4), dtype=np.uint8)
            self._last_rgba[:, :, :3] = self._remove_bg_color
            return solid
        elif self._mode == "blur" and rgb_frame is not None and rgb_frame.size > 0:
            # Heavy full-frame privacy obscure so room details are never exposed clearly
            tiny = cv2.resize(rgb_frame, (max(16, w // 24), max(9, h // 24)), interpolation=cv2.INTER_AREA)
            tiny = cv2.GaussianBlur(tiny, (9, 9), 0)
            return cv2.resize(tiny, (w, h), interpolation=cv2.INTER_LINEAR)

        slate = np.empty((h, w, 3), dtype=np.uint8)
        slate[:, :] = _PRIVACY_SLATE_RGB
        return slate

    # ------------------------------------------------------------------
    # Background Frame Generators
    # ------------------------------------------------------------------

    def _make_blur_bg(
        self,
        rgb_frame: np.ndarray,
        fg_small: np.ndarray | None = None,
    ) -> np.ndarray:
        """Create natural background blur, excluding the person's body via normalized convolution
        so hair/clothes/arms never bleed a trembling halo into the blurred background around the body.
        """
        h, w = rgb_frame.shape[:2]
        down, ksize, sigma = _BLUR_PRESETS.get(self._blur_strength, _BLUR_PRESETS["medium"])
        sw = max(32, w // down)
        sh = max(32, h // down)
        small = cv2.resize(rgb_frame, (sw, sh), interpolation=cv2.INTER_AREA)

        if fg_small is not None and fg_small.size > 0:
            fg_b = cv2.resize(fg_small, (sw, sh), interpolation=cv2.INTER_LINEAR)
            fg_d = cv2.dilate(fg_b, self._close_kernel, iterations=1)
            bg_w = np.clip(1.0 - fg_d, 0.0, 1.0).astype(np.float32)
            num = cv2.GaussianBlur(small.astype(np.float32) * bg_w[:, :, None], (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
            den = cv2.GaussianBlur(bg_w, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
            clean = num / np.maximum(1e-3, den)[:, :, None]
            if float(np.min(den)) < 0.08:
                reg = cv2.GaussianBlur(small, (ksize, ksize), sigmaX=sigma, sigmaY=sigma).astype(np.float32)
                valid = np.clip(den / 0.08, 0.0, 1.0)[:, :, None]
                clean = clean * valid + reg * (1.0 - valid)
            blurred_small = np.clip(clean + 0.5, 0.0, 255.0).astype(np.uint8)
        else:
            blurred_small = cv2.GaussianBlur(small, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

        return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)

    def _get_image_bg(self, w: int, h: int) -> np.ndarray | None:
        if self._image_raw_rgb is None:
            return None
        if self._image_cached_rgb is None or self._image_cached_size != (w, h):
            self._image_cached_rgb = cover_resize_rgb(self._image_raw_rgb, w, h)
            self._image_cached_size = (w, h)
        return self._image_cached_rgb

    def _get_video_bg(self, w: int, h: int) -> np.ndarray | None:
        if self._video_cap is None:
            return None

        now = time.perf_counter()
        frame_interval = 1.0 / max(1.0, self._video_fps)
        elapsed = now - self._video_last_frame_ts
        need_advance = (not self._video_paused) and (elapsed >= frame_interval)

        if need_advance:
            # Drift-free native-FPS pacing (advance by exact frame intervals, cap catch-up at 3)
            steps = min(3, max(1, int(elapsed / frame_interval)))
            if elapsed > frame_interval * 4.0:
                self._video_last_frame_ts = now
            else:
                self._video_last_frame_ts += steps * frame_interval

            frame_bgr = None
            wrapped_loop = False
            for _ in range(steps):
                ok, frm = self._video_cap.read()
                if not ok or frm is None or frm.size == 0:
                    wrapped_loop = True
                    # Seamless auto-loop back to frame 0
                    self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frm = self._video_cap.read()
                    if not ok or frm is None or frm.size == 0:
                        # Reopen fallback for codecs that don't support seeking cleanly
                        try:
                            self._video_cap.release()
                            self._video_cap = cv2.VideoCapture(self._source_path)
                            ok, frm = self._video_cap.read()
                        except Exception as exc:
                            logger.warning("Background video reopen fallback failed: %s", exc)
                            ok, frm = False, None
                if ok and frm is not None and frm.size > 0:
                    frame_bgr = frm
                else:
                    self._last_error = "Video background playback encountered a decoding error."
                    logger.warning(self._last_error)
                    break

            if frame_bgr is not None:
                # Start a smooth loop crossfade on wrap-around so loops don't visibly jump
                if wrapped_loop and self._video_cached_rgb is not None and self._video_total_frames >= 12:
                    self._video_loop_prev_rgb = self._video_cached_rgb.copy()
                    self._video_loop_fade_total = min(8, max(3, self._video_total_frames // 6))
                    self._video_loop_fade_remaining = self._video_loop_fade_total

                self._video_current_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                fitted = cover_resize_rgb(self._video_current_rgb, w, h)

                if self._video_loop_fade_remaining > 0 and self._video_loop_prev_rgb is not None:
                    if self._video_loop_prev_rgb.shape == fitted.shape:
                        t = 1.0 - (self._video_loop_fade_remaining / float(self._video_loop_fade_total + 1))
                        fitted = cv2.addWeighted(fitted, t, self._video_loop_prev_rgb, 1.0 - t, 0.0)
                    self._video_loop_fade_remaining -= 1
                    if self._video_loop_fade_remaining <= 0:
                        self._video_loop_prev_rgb = None

                self._video_cached_rgb = fitted
                self._video_cached_size = (w, h)

        if self._video_current_rgb is None:
            return None
        if self._video_cached_rgb is None or self._video_cached_size != (w, h):
            self._video_cached_rgb = cover_resize_rgb(self._video_current_rgb, w, h)
            self._video_cached_size = (w, h)
        return self._video_cached_rgb

    # ------------------------------------------------------------------
    # Stage 3: Natural Colour & Light (Linear Light, Skin-Safe, Direction)
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_skin_mask_small(live_small: np.ndarray, fg_small: np.ndarray) -> np.ndarray:
        """Luminance-invariant YCrCb chrominance skin mask (works for light, medium & dark skin).

        Uses chroma (Cr, Cb) independently of Y brightness (except ignoring near-black noise Y<16)
        so light, medium, olive, brown, and deep dark skin tones are protected equally.
        """
        ycrcb = cv2.cvtColor(live_small, cv2.COLOR_RGB2YCrCb)
        y = ycrcb[:, :, 0]
        cr = ycrcb[:, :, 1].astype(np.float32)
        cb = ycrcb[:, :, 2].astype(np.float32)
        # Elliptical skin chrominance region centered around (Cr=153, Cb=104)
        dist2 = ((cr - 153.0) / 25.0) ** 2 + ((cb - 104.0) / 26.0) ** 2
        skin = (dist2 <= 1.0) & (y >= 16) & (fg_small > 0.25)
        skin_u8 = (skin.astype(np.uint8) * 255)
        # Light close + dilate so eyes/eyebrows/lips inside skin region stay cohesive and seam-free
        skin_u8 = cv2.morphologyEx(skin_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        skin_u8 = cv2.dilate(skin_u8, np.ones((3, 3), np.uint8), iterations=1)
        return skin_u8

    @staticmethod
    def _analyze_linear_profile(
        rgb_tiny: np.ndarray,
        mask_tiny: np.ndarray | None = None,
        *,
        measure_quality: bool = False,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """Measure linear-light (mean_L, R/G, B/G, p05_L, p90_L, light_dir, sharpness, noise_sigma)."""
        lin = _SRGB_TO_LIN[rgb_tiny]  # (H, W, 3) float32 in [0, 1]
        lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]

        if mask_tiny is not None:
            sel = mask_tiny > 0.45
            if int(np.count_nonzero(sel)) >= 40:
                r_m = float(np.mean(lin[:, :, 0][sel]))
                g_m = float(np.mean(lin[:, :, 1][sel]))
                b_m = float(np.mean(lin[:, :, 2][sel]))
                l_vals = lum[sel]
            else:
                r_m = float(np.mean(lin[:, :, 0]))
                g_m = float(np.mean(lin[:, :, 1]))
                b_m = float(np.mean(lin[:, :, 2]))
                l_vals = lum.reshape(-1)
        else:
            upper_h = max(1, int(rgb_tiny.shape[0] * 0.78))
            r_m = float(np.mean(lin[:upper_h, :, 0]))
            g_m = float(np.mean(lin[:upper_h, :, 1]))
            b_m = float(np.mean(lin[:upper_h, :, 2]))
            l_vals = lum.reshape(-1)

        mean_l = max(0.015, 0.2126 * r_m + 0.7152 * g_m + 0.0722 * b_m)
        g_safe = max(0.02, g_m)
        rg = max(0.65, min(1.55, r_m / g_safe))
        bg = max(0.65, min(1.55, b_m / g_safe))
        p05 = float(np.percentile(l_vals, 5))
        p90 = float(np.percentile(l_vals, 90))

        # Horizontal main light direction: -1 = bright left, +1 = bright right
        h_t, w_t = lum.shape
        mid_x = max(1, w_t // 2)
        if mask_tiny is not None:
            sel_l = (mask_tiny[:, :mid_x] > 0.45)
            sel_r = (mask_tiny[:, mid_x:] > 0.45)
            if int(np.count_nonzero(sel_l)) >= 20 and int(np.count_nonzero(sel_r)) >= 20:
                ll = float(np.mean(lum[:, :mid_x][sel_l]))
                lr = float(np.mean(lum[:, mid_x:][sel_r]))
                light_dir = float((lr - ll) / (lr + ll + 1e-4))
            else:
                light_dir = 0.0
        else:
            uh = max(1, int(h_t * 0.75))
            ll = float(np.mean(lum[:uh, :mid_x]))
            lr = float(np.mean(lum[:uh, mid_x:]))
            light_dir = float((lr - ll) / (lr + ll + 1e-4))

        sharpness = 0.0
        noise_sigma = 0.0
        if measure_quality:
            gray = cv2.cvtColor(rgb_tiny, cv2.COLOR_RGB2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            med = cv2.medianBlur(gray, 3)
            diff = np.abs(gray.astype(np.float32) - med.astype(np.float32))
            # Estimate sensor noise from smooth regions (low 50% of local residuals)
            noise_sigma = float(np.clip(np.percentile(diff, 65) * 1.15, 0.0, 4.0))

        return (mean_l, rg, bg, p05, p90, light_dir, sharpness, noise_sigma)

    @staticmethod
    def _build_linear_match_lut(
        src: tuple[float, float, float, float, float],
        dst: tuple[float, float, float, float, float],
        weight: float,
        *,
        min_gain: float = 0.72,
        max_gain: float = 1.38,
        max_wb_shift: float = 0.22,
        black_match: float = 0.65,
    ) -> np.ndarray:
        """Build a 256-entry RGB uint8 LUT matching brightness, WB, contrast & black level in linear light."""
        s_l, s_rg, s_bg, s_p05, s_p90 = src
        d_l, d_rg, d_bg, d_p05, d_p90 = dst
        w = max(0.0, min(1.0, float(weight)))
        if w <= 0.005:
            x = np.arange(256, dtype=np.uint8)
            return np.stack((x, x, x), axis=-1).reshape((1, 256, 3))

        # 1. Brightness gain in linear light
        raw_gain = (d_l + 0.02) / (s_l + 0.02)
        gain = 1.0 + (max(min_gain, min(max_gain, raw_gain)) - 1.0) * w

        # 2. Contrast & black-level alignment in linear light
        s_span = max(0.08, s_p90 - s_p05)
        d_span = max(0.08, d_p90 - d_p05)
        c_ratio = max(0.82, min(1.22, d_span / s_span))
        contrast = 1.0 + (c_ratio - 1.0) * (0.45 * w)
        black_shift = max(-0.04, min(0.05, (d_p05 - s_p05) * black_match * w))

        # 3. Warm/cool white-balance ratio shift in linear light
        r_mult = 1.0 + max(-max_wb_shift, min(max_wb_shift, (d_rg / max(0.5, s_rg) - 1.0) * 0.75 * w))
        b_mult = 1.0 + max(-max_wb_shift, min(max_wb_shift, (d_bg / max(0.5, s_bg) - 1.0) * 0.75 * w))
        # Preserve luminance across R/G/B WB shift
        l_norm = 0.2126 * r_mult + 0.7152 + 0.0722 * b_mult
        r_mult /= l_norm
        g_mult = 1.0 / l_norm
        b_mult /= l_norm

        lin_x = _SRGB_TO_LIN  # (256,)
        pivot = max(0.05, min(0.65, s_l))
        base = (lin_x - pivot) * contrast + pivot
        base = base * gain + black_shift

        lut_r = np.clip(np.round(np.power(np.clip(base * r_mult, 0.0, 1.0), 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)
        lut_g = np.clip(np.round(np.power(np.clip(base * g_mult, 0.0, 1.0), 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)
        lut_b = np.clip(np.round(np.power(np.clip(base * b_mult, 0.0, 1.0), 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)
        return np.stack((lut_r, lut_g, lut_b), axis=-1).reshape((1, 256, 3))

    def _prepare_static_image_background(
        self,
        raw_fitted_bg: np.ndarray,
        cam_prof: tuple[float, float, float, float, float, float, float, float],
        bg_prof: tuple[float, float, float, float, float, float, float, float],
        bg_lut: np.ndarray,
    ) -> np.ndarray:
        """Prepare a custom image background ONCE (linear match + micro-soften + static camera noise).

        Runs ONCE per image/setting selection (0 ms/frame afterwards), so quality-tier changes
        never alter or shift the prepared background mid-call.
        """
        prepared = cv2.LUT(raw_fitted_bg, bg_lut)

        # Slightly soften background if it is noticeably sharper than the webcam (prevents pasted look)
        cam_sharp = cam_prof[6]
        bg_sharp = bg_prof[6]
        if self._match_soften and bg_sharp > max(25.0, cam_sharp * 1.25):
            sigma = min(1.35, max(0.6, 0.55 + 0.35 * self._relight_strength))
            prepared = cv2.GaussianBlur(prepared, (3, 3), sigmaX=sigma, sigmaY=sigma)

        # Bake subtle static camera-matched luma noise ONCE (deterministic -> zero boiling / 0px drift!)
        cam_noise = cam_prof[7]
        if self._match_noise and cam_noise >= 0.4:
            h, w = prepared.shape[:2]
            sigma_n = min(3.2, cam_noise * 0.65 * self._relight_strength)
            if sigma_n >= 0.35:
                rng = np.random.default_rng(1337)
                # Generate at half-res + upscale lightly so grain scale matches 720p webcam codec blocks
                noise_s = rng.normal(0.0, sigma_n, size=(max(1, h // 2), max(1, w // 2))).astype(np.float32)
                noise_f = cv2.resize(noise_s, (w, h), interpolation=cv2.INTER_LINEAR)
                prep_f = prepared.astype(np.float32)
                prep_f[:, :, 0] += noise_f
                prep_f[:, :, 1] += noise_f
                prep_f[:, :, 2] += noise_f
                prepared = np.clip(prep_f + 0.5, 0.0, 255.0).astype(np.uint8)

        return prepared

    def _apply_balanced_lighting(
        self,
        rgb_frame: np.ndarray,
        live_small: np.ndarray,
        bg_rgb: np.ndarray,
        fg_small: np.ndarray,
        *,
        is_static_image: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stage 3 balanced linear-light match: ~80% on BG, ~18% skin-safe touch on FG.

        - Room ambient light (`_locked_room_profile`) is calibrated ONCE per background/setting
          choice and strictly LOCKED so moving, raising arms, webcam AE/AWB drift, Auto Framing
          zoom, or quality-tier stepping NEVER shift or flicker the background.
        - Light, medium, and dark skin tones are 100% protected (never brightened/darkened/tinted).
        - Estimates main light direction in both images, adds only a gentle directional touch on
          non-skin areas (zero glowing outline), and sets `lighting_tip` when directions disagree.
        """
        t0 = time.perf_counter()
        if not self._relight_foreground or self._relight_strength <= 0.01:
            self._lighting_tip = ""
            self._last_lighting_ms = 0.0
            return rgb_frame, bg_rgb

        strength = self._relight_strength
        h, w = rgb_frame.shape[:2]
        self._lighting_frame_idx += 1

        static_key = (
            w,
            h,
            round(strength, 3),
            self._match_soften,
            self._match_noise,
        )
        need_static_prep = is_static_image and (
            self._image_prepared_rgb is None
            or self._image_prepared_key != static_key
            or self._cached_bg_lut is None
            or self._cached_fg_lut is None
        )
        # For video backgrounds, lock room profile ONCE and only update video-side EMA smoothly
        video_cadence = 20 if self._quality_tier != "high" else 12
        need_video_analysis = (not is_static_image) and (
            self._locked_room_profile is None
            or self._cached_bg_lut is None
            or self._cached_fg_lut is None
            or (self._lighting_frame_idx % video_cadence == 0)
        )
        # Optional low-cost light-direction tip check (never modifies background pixels!)
        need_tip_only = (
            is_static_image
            and not need_static_prep
            and (self._lighting_frame_idx % 45 == 0)
        )

        if need_static_prep or need_video_analysis or need_tip_only:
            tw, th = 160, 90
            live_tiny = cv2.resize(live_small, (tw, th), interpolation=cv2.INTER_AREA)
            fg_tiny = cv2.resize(fg_small, (tw, th), interpolation=cv2.INTER_AREA)
            person_prof = self._analyze_linear_profile(live_tiny, fg_tiny, measure_quality=False)

            if need_tip_only:
                self._person_light_dir = person_prof[5]
            else:
                bg_tiny = cv2.resize(bg_rgb, (tw, th), interpolation=cv2.INTER_AREA)
                bg_prof = self._analyze_linear_profile(bg_tiny, None, measure_quality=need_static_prep)
                self._person_light_dir = person_prof[5]
                self._bg_light_dir = bg_prof[5]

                # Calibrate & strictly LOCK room ambient profile ONCE (immune to webcam AE/AWB drift & movement!)
                if self._locked_room_profile is None:
                    room_mask_tiny = 1.0 - fg_tiny
                    if int(np.count_nonzero(room_mask_tiny > 0.55)) >= 120:
                        cam_prof = self._analyze_linear_profile(
                            live_tiny, room_mask_tiny, measure_quality=need_static_prep
                        )
                    else:
                        cam_prof = self._analyze_linear_profile(
                            live_tiny, None, measure_quality=need_static_prep
                        )
                    self._locked_room_profile = (*cam_prof[:5], cam_prof[6], cam_prof[7])
                else:
                    cam_prof = (
                        self._locked_room_profile[0],
                        self._locked_room_profile[1],
                        self._locked_room_profile[2],
                        self._locked_room_profile[3],
                        self._locked_room_profile[4],
                        0.0,
                        self._locked_room_profile[5],
                        self._locked_room_profile[6],
                    )

                locked_cam = self._locked_room_profile[:5]
                if is_static_image:
                    # ~80% of balanced match applied ONCE to the BACKGROUND toward locked camera light
                    self._cached_bg_lut = self._build_linear_match_lut(
                        bg_prof[:5], locked_cam, weight=0.78 * strength, min_gain=0.72, max_gain=1.35, max_wb_shift=0.18
                    )
                    # ~18% subtle harmonization on non-skin foreground toward adapted scene
                    self._cached_fg_lut = self._build_linear_match_lut(
                        person_prof[:5], bg_prof[:5], weight=0.18 * strength, min_gain=0.88, max_gain=1.12, max_wb_shift=0.08
                    )
                    self._image_prepared_rgb = self._prepare_static_image_background(
                        bg_rgb, cam_prof, bg_prof, self._cached_bg_lut
                    )
                    self._image_prepared_key = static_key
                    self._relight_ema = (*locked_cam, bg_prof[0], bg_prof[1], bg_prof[2])
                else:
                    # Video background: lock room side completely (ZERO shift from user movement / webcam AE)
                    # and smoothly track ONLY the video's own luminance/WB across scene changes
                    if self._relight_ema is None or len(self._relight_ema) != 10:
                        smooth_bg = bg_prof[:5]
                    else:
                        ema = 0.14
                        smooth_bg = tuple(
                            self._relight_ema[5 + i] + (bg_prof[i] - self._relight_ema[5 + i]) * ema
                            for i in range(5)
                        )
                    self._relight_ema = (*locked_cam, *smooth_bg)
                    self._cached_bg_lut = self._build_linear_match_lut(
                        smooth_bg, locked_cam, weight=0.78 * strength, min_gain=0.72, max_gain=1.35, max_wb_shift=0.18
                    )
                    self._cached_fg_lut = self._build_linear_match_lut(
                        person_prof[:5], smooth_bg, weight=0.18 * strength, min_gain=0.88, max_gain=1.12, max_wb_shift=0.08
                    )

            # Update clear light-direction mismatch tip
            if (
                abs(self._person_light_dir) > 0.14
                and abs(self._bg_light_dir) > 0.14
                and (self._person_light_dir * self._bg_light_dir) < 0.0
            ):
                side = "left" if self._bg_light_dir < 0.0 else "right"
                self._lighting_tip = (
                    f"The light in this background comes from the {side}. "
                    "Turn your lamp or choose another background."
                )
            else:
                self._lighting_tip = ""

        # 1. Background output (0.0 ms cached reuse for Image, ~1.2 ms LUT for Video!)
        if is_static_image and self._image_prepared_rgb is not None and self._image_prepared_rgb.shape == bg_rgb.shape:
            matched_bg = self._image_prepared_rgb
        elif self._cached_bg_lut is not None:
            matched_bg = cv2.LUT(bg_rgb, self._cached_bg_lut)
        else:
            matched_bg = bg_rgb

        # 2. Gentle foreground harmonization with 100% skin protection (~1.8 ms via C++ SIMD LUT + copyTo)
        fg_out = rgb_frame
        if self._cached_fg_lut is not None:
            fg_tinted = cv2.LUT(rgb_frame, self._cached_fg_lut)
            # Soft directional side-light modulation (smooth 8-band gradient, ±5% max on clothing/hair, NO glowing outline)
            if abs(self._bg_light_dir) > 0.10 and self._quality_tier != "fast":
                dir_amt = max(-0.055, min(0.055, self._bg_light_dir * 0.12 * strength))
                if abs(dir_amt) > 0.008:
                    bands = 8
                    bw = max(1, w // bands)
                    for i in range(bands):
                        x0 = i * bw
                        x1 = w if i == bands - 1 else (i + 1) * bw
                        t = (i / float(bands - 1)) * 2.0 - 1.0  # -1 (left) .. +1 (right)
                        scale = 1.0 + dir_amt * t
                        fg_tinted[:, x0:x1] = cv2.convertScaleAbs(fg_tinted[:, x0:x1], alpha=scale)

            # 100% Skin Tone Protection (light, medium, and dark skin stay untouched!)
            skin_s = self._estimate_skin_mask_small(live_small, fg_small)
            if int(np.count_nonzero(skin_s)) > 0:
                skin_full = cv2.resize(skin_s, (w, h), interpolation=cv2.INTER_NEAREST)
                cv2.copyTo(rgb_frame, skin_full, fg_tinted)
            fg_out = fg_tinted

        self._last_lighting_ms = (time.perf_counter() - t0) * 1000.0
        return fg_out, matched_bg

    def _relight_foreground_to_scene(
        self,
        rgb_frame: np.ndarray,
        live_small: np.ndarray,
        bg_rgb: np.ndarray,
        fg_small: np.ndarray,
    ) -> np.ndarray:
        """Backward-compatible wrapper returning the skin-protected matched foreground."""
        fg_out, _ = self._apply_balanced_lighting(
            rgb_frame, live_small, bg_rgb, fg_small, is_static_image=(self._mode == "image")
        )
        return fg_out

    def _update_auto_quality(self, frame_ms: float) -> None:
        """Stage 4: Automatically step down quality on slow PCs before video becomes choppy."""
        if not self._auto_quality_scaling:
            return
        self._frame_ms_ema = frame_ms if self._frame_ms_ema <= 0.0 else (0.85 * self._frame_ms_ema + 0.15 * frame_ms)
        if self._frame_ms_ema > 34.0:
            self._slow_frame_streak += 1
            if self._slow_frame_streak >= 25:
                self._slow_frame_streak = 0
                if self._quality_tier == "high":
                    self._quality_tier = "balanced"
                    self._performance_notice = "Lowered background detail slightly so your video stays smooth."
                elif self._quality_tier == "balanced":
                    self._quality_tier = "fast"
                    self._performance_notice = "Using fast background mode so your video and hand controls stay smooth."
        else:
            self._slow_frame_streak = max(0, self._slow_frame_streak - 1)

    # ------------------------------------------------------------------
    # Per-Frame Processing
    # ------------------------------------------------------------------

    def apply(
        self,
        rgb_frame: np.ndarray,
        *,
        invisible_alpha: float = 0.0,
        empty_room_rgb: np.ndarray | None = None,
    ) -> tuple[np.ndarray, BackgroundStatus]:
        """Apply the active AI Background Replacement mode to one RGB frame.

        When `invisible_alpha > 0.0` (Invisible Mode active), the user smoothly fades out into
        the EXACT SAME active chosen background (Image, Video, Remove BG, or Blur) so the
        background stays 100% consistent whether Invisible Mode is ON or OFF.
        """
        if self._mode == "none":
            self._prev_mask_small = None
            self._prev_live_small = None
            self._reset_lighting_state()
            self._last_rgba = None
            self._last_lighting_ms = 0.0
            return rgb_frame, self.status()

        if (
            rgb_frame is None
            or not isinstance(rgb_frame, np.ndarray)
            or rgb_frame.ndim != 3
            or rgb_frame.shape[2] != 3
            or rgb_frame.size == 0
        ):
            return rgb_frame, self.status()

        t_frame0 = time.perf_counter()
        h, w = rgb_frame.shape[:2]
        inv_a = max(0.0, min(1.0, float(invisible_alpha)))
        fg_opacity = 1.0 - inv_a

        # Keep working mask grid constant (320x180) across quality tiers so switching tiers
        # never resets _prev_mask_small or causes a visible edge jump
        mw = 320
        mh = max(180, int(round(mw * h / max(1, w))))
        live_small = cv2.resize(rgb_frame, (mw, mh), interpolation=cv2.INTER_AREA)

        # Fast-path when fully invisible (inv_a >= 0.995): output the exact active background
        # with 0% person and 0% real-room exposure, preserving Natural Match calibration!
        if fg_opacity <= 0.005:
            zero_mask = np.zeros((mh, mw), dtype=np.float32)
            if self._mode == "image":
                bg_rgb = self._get_image_bg(w, h)
                if bg_rgb is None:
                    self._last_error = "Background image unavailable — privacy fallback active."
                    return self.fail_closed_frame(rgb_frame.shape), self.status()
                _, matched_bg = self._apply_balanced_lighting(
                    rgb_frame, live_small, bg_rgb, zero_mask, is_static_image=True
                )
                self._last_rgba = None
                return matched_bg.copy(), self.status()

            if self._mode == "video":
                bg_rgb = self._get_video_bg(w, h)
                if bg_rgb is None:
                    self._last_error = "Background video unavailable — privacy fallback active."
                    return self.fail_closed_frame(rgb_frame.shape), self.status()
                _, matched_bg = self._apply_balanced_lighting(
                    rgb_frame, live_small, bg_rgb, zero_mask, is_static_image=False
                )
                self._last_rgba = None
                return matched_bg.copy(), self.status()

            if self._mode == "remove":
                solid = np.empty((h, w, 3), dtype=np.uint8)
                solid[:, :] = self._remove_bg_color
                self._last_rgba = np.zeros((h, w, 4), dtype=np.uint8)
                self._last_rgba[:, :, :3] = self._remove_bg_color
                self._last_lighting_ms = 0.0
                return solid, self.status()

            if self._mode == "blur":
                blur_src = rgb_frame
                if (
                    empty_room_rgb is not None
                    and isinstance(empty_room_rgb, np.ndarray)
                    and empty_room_rgb.ndim == 3
                    and empty_room_rgb.shape[2] == 3
                    and empty_room_rgb.size > 0
                ):
                    blur_src = (
                        empty_room_rgb
                        if empty_room_rgb.shape[:2] == (h, w)
                        else cv2.resize(empty_room_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
                    )
                self._last_rgba = None
                self._last_lighting_ms = 0.0
                return self._make_blur_bg(blur_src), self.status()

        raw_mask = self._get_raw_person_mask_small(live_small)
        if raw_mask is None:
            self._last_error = "AI segmentation model unavailable — privacy fallback active (real room hidden)."
            return self.fail_closed_frame(rgb_frame.shape, rgb_frame), self.status()

        fg_small = self._refine_person_mask(raw_mask, live_small=live_small)

        # In fast tier, skip full-res guided pass but KEEP edge colour decontamination ON (~0.5ms)
        # so bright room walls never create halos around hair or raised arms
        orig_guided = self._guided_refinement
        if self._quality_tier == "fast":
            self._guided_refinement = False

        try:
            if self._mode == "blur":
                blur_src = rgb_frame
                use_empty_room = False
                if (
                    inv_a > 0.005
                    and empty_room_rgb is not None
                    and isinstance(empty_room_rgb, np.ndarray)
                    and empty_room_rgb.ndim == 3
                    and empty_room_rgb.shape[2] == 3
                    and empty_room_rgb.size > 0
                ):
                    blur_src = (
                        empty_room_rgb
                        if empty_room_rgb.shape[:2] == (h, w)
                        else cv2.resize(empty_room_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
                    )
                    use_empty_room = True
                # Exclude person's body from blur kernel when blurring live frame so moving shoulders/hair
                # never bleed a trembling halo into the background around the body
                bg_rgb = self._make_blur_bg(blur_src, fg_small=None if use_empty_room else fg_small)
                out_rgb, _ = self._composite_clean(
                    rgb_frame, bg_rgb, live_small, fg_small, fg_opacity=fg_opacity
                )
                self._last_rgba = None
                self._last_lighting_ms = 0.0
                return out_rgb, self.status()

            if self._mode == "image":
                bg_rgb = self._get_image_bg(w, h)
                if bg_rgb is None:
                    self._last_error = "Background image unavailable — privacy fallback active."
                    return self.fail_closed_frame(rgb_frame.shape), self.status()
                matched_fg, matched_bg = self._apply_balanced_lighting(
                    rgb_frame, live_small, bg_rgb, fg_small, is_static_image=True
                )
                out_rgb, _ = self._composite_clean(
                    matched_fg, matched_bg, live_small, fg_small, fg_opacity=fg_opacity
                )
                self._last_rgba = None
                return out_rgb, self.status()

            if self._mode == "video":
                bg_rgb = self._get_video_bg(w, h)
                if bg_rgb is None:
                    self._last_error = "Background video unavailable — privacy fallback active."
                    return self.fail_closed_frame(rgb_frame.shape), self.status()
                matched_fg, matched_bg = self._apply_balanced_lighting(
                    rgb_frame, live_small, bg_rgb, fg_small, is_static_image=False
                )
                out_rgb, _ = self._composite_clean(
                    matched_fg, matched_bg, live_small, fg_small, fg_opacity=fg_opacity
                )
                self._last_rgba = None
                return out_rgb, self.status()

            if self._mode == "remove":
                solid_bg = np.empty_like(rgb_frame)
                solid_bg[:, :] = self._remove_bg_color
                out_rgb, alpha_u8 = self._composite_clean(
                    rgb_frame, solid_bg, live_small, fg_small, return_alpha_u8=True, fg_opacity=fg_opacity
                )
                assert alpha_u8 is not None
                self._last_rgba = np.dstack((rgb_frame, alpha_u8))
                self._last_lighting_ms = 0.0
                return out_rgb, self.status()

            return self.fail_closed_frame(rgb_frame.shape), self.status()
        finally:
            self._guided_refinement = orig_guided
            self._update_auto_quality((time.perf_counter() - t_frame0) * 1000.0)
