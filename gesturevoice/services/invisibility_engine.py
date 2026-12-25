"""Option A True Empty-Room Invisibility Engine powered by MediaPipe Selfie Segmentation.

How it eliminates the 'bright white person ghost' on white/bright walls:
1. Captures a clean 10-frame median empty-room background snapshot (3-second countdown).
2. On every frame while invisible, computes a real-time **spatially-varying photometric
   illumination map** (via normalized convolution on non-person pixels) to match the saved
   background's exact live webcam auto-exposure, auto-white-balance, and lighting gradient
   to the current frame.
3. Combines MediaPipe's person mask with a shadow-aware halo around the person so shadows
   cast onto nearby white walls disappear cleanly with zero seam or bright/dark outline.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
_SEG_256_PATH = _ASSETS_DIR / "selfie_segmenter_256x256.tflite"
_SEG_LANDSCAPE_PATH = _ASSETS_DIR / "selfie_segmenter.tflite"
DEFAULT_SEGMENTER_PATH = _SEG_256_PATH if _SEG_256_PATH.is_file() else _SEG_LANDSCAPE_PATH


@dataclass
class InvisibilityStatus:
    """Snapshot of invisibility cloak & background capture state for HUD overlays."""

    enabled: bool = False
    alpha: float = 0.0                 # 0.0 (fully visible) .. 1.0 (fully invisible)
    has_background: bool = False
    capturing_bg: bool = False
    countdown_remaining: float = 0.0   # > 0 while counting down 3..2..1 before snapshot
    bg_capture_progress: float = 0.0   # 0..1 while averaging empty-room frames
    valid_samples_captured: int = 0    # number of valid frames captured so far (target: 8)
    just_captured: bool = False        # True on the exact frame background capture completes
    person_in_view: bool = False       # True when a person is still detected during BG sampling
    capture_error: str = ""            # Non-empty on the frame capture fails/aborts
    segmenter_ready: bool = False


class InvisibilityEngine:
    """Real-time person-removal invisibility cloak with live photometric background matching."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self._model_path = Path(model_path) if model_path else DEFAULT_SEGMENTER_PATH
        self._segmenter = None
        self._last_ts_ms: int = 0

        self._enabled: bool = False
        self._alpha: float = 0.0
        self._last_frame_ts: float = time.perf_counter()

        # Clean empty-room reference background (RGB uint8)
        self._background: np.ndarray | None = None
        self._prev_mask: np.ndarray | None = None
        self._prev_gain: np.ndarray | None = None

        # Background capture countdown + fast running accumulator (zero median freeze)
        self._capture_start_ts: float | None = None
        self._sampling_start_ts: float | None = None
        self._countdown_s: float = 3.0
        self._bg_accum: np.ndarray | None = None
        self._bg_sample_count: int = 0
        self._bg_target_samples: int = 8
        self._last_bg_small: np.ndarray | None = None
        self._bg_motion_skips: int = 0
        self._capture_timeout_s: float = 6.0

        self._person_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._halo_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._init_segmenter()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def has_background(self) -> bool:
        return self._background is not None

    @property
    def segmenter_ready(self) -> bool:
        return self._segmenter is not None

    def _init_segmenter(self) -> None:
        if not self._model_path.exists():
            logger.warning("Selfie segmenter model not found at %s", self._model_path)
            self._segmenter = None
            return
        try:
            from mediapipe.tasks.python import BaseOptions, vision

            opts = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self._segmenter = vision.ImageSegmenter.create_from_options(opts)
        except Exception as exc:
            logger.warning("Failed to initialize MediaPipe Selfie Segmenter: %s", exc)
            self._segmenter = None

    def close(self) -> None:
        if self._segmenter is not None:
            try:
                self._segmenter.close()
            except Exception:
                pass
            self._segmenter = None

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def toggle(self) -> bool:
        self._enabled = not self._enabled
        return self._enabled

    def start_background_capture(self, countdown_s: float = 3.0) -> None:
        """Start a 3-second countdown so the user can step aside, then capture a clean room snapshot."""
        self._countdown_s = max(0.0, float(countdown_s))
        self._capture_start_ts = time.perf_counter()
        self._sampling_start_ts = None
        self._bg_accum = None
        self._bg_sample_count = 0
        self._last_bg_small = None
        self._bg_motion_skips = 0

    def cancel_background_capture(self, reason: str = "Background capture cancelled") -> InvisibilityStatus:
        """Abort an in-progress capture (e.g. camera disconnected) without corrupting any saved BG."""
        self._capture_start_ts = None
        self._sampling_start_ts = None
        self._bg_accum = None
        self._bg_sample_count = 0
        self._last_bg_small = None
        self._bg_motion_skips = 0
        return InvisibilityStatus(
            enabled=self._enabled,
            alpha=self._alpha,
            has_background=self._background is not None,
            capturing_bg=False,
            capture_error=reason,
            segmenter_ready=self._segmenter is not None,
        )

    def get_background(self) -> np.ndarray | None:
        return self._background.copy() if self._background is not None else None

    def set_background(self, bg: np.ndarray | None) -> None:
        if bg is None:
            self._background = None
        elif isinstance(bg, np.ndarray) and bg.ndim == 3 and bg.shape[2] == 3 and bg.size > 0:
            self._background = bg.astype(np.uint8, copy=True)
        self._prev_gain = None
        self._prev_mask = None

    def flip_background_horizontal(self) -> None:
        """Keep the captured background aligned when the user toggles Mirror."""
        if self._background is not None:
            self._background = cv2.flip(self._background, 1)
            self._prev_gain = None
        if self._bg_accum is not None:
            self._bg_accum = cv2.flip(self._bg_accum, 1)

    def clear_background(self) -> None:
        self._background = None
        self._capture_start_ts = None
        self._sampling_start_ts = None
        self._bg_accum = None
        self._bg_sample_count = 0
        self._last_bg_small = None
        self._bg_motion_skips = 0
        self._prev_gain = None

    def segment_person_mask_strict(self, rgb_small: np.ndarray) -> np.ndarray | None:
        """Privacy-safe segmentation for AI Background Replacement.

        Returns a float32 (H, W) confidence mask in [0, 1], or None on ANY failure
        (never falls back to an all-ones mask that would leak the real room).
        """
        if self._segmenter is None:
            return None
        h, w = rgb_small.shape[:2]
        try:
            import mediapipe as mp

            ts_ms = int(time.perf_counter() * 1000)
            if ts_ms <= self._last_ts_ms:
                ts_ms = self._last_ts_ms + 1
            self._last_ts_ms = ts_ms

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_small))
            result = self._segmenter.segment_for_video(mp_img, ts_ms)
            if result.confidence_masks:
                raw = result.confidence_masks[0].numpy_view()
                mask = np.squeeze(raw).astype(np.float32)
                if mask.ndim != 2 or mask.size == 0 or not np.all(np.isfinite(mask)):
                    return None
                if mask.shape != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                return np.clip(mask, 0.0, 1.0)
        except Exception as exc:
            logger.warning("Strict selfie segmentation error (fail-closed): %s", exc)
        return None

    def _segment_person_mask_small(self, rgb_small: np.ndarray) -> np.ndarray:
        """Return a float32 (H, W) mask at working resolution where 1.0 = person, 0.0 = room."""
        h, w = rgb_small.shape[:2]
        if self._segmenter is not None:
            try:
                import mediapipe as mp

                ts_ms = int(time.perf_counter() * 1000)
                if ts_ms <= self._last_ts_ms:
                    ts_ms = self._last_ts_ms + 1
                self._last_ts_ms = ts_ms

                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_small))
                result = self._segmenter.segment_for_video(mp_img, ts_ms)
                if result.confidence_masks:
                    raw = result.confidence_masks[0].numpy_view()
                    mask = np.squeeze(raw).astype(np.float32)
                    if mask.shape != (h, w):
                        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                    return np.clip(mask, 0.0, 1.0)
            except Exception as exc:
                logger.warning("Selfie segmentation frame error, falling back: %s", exc)

        if self._background is not None:
            bg_s = cv2.resize(self._background, (w, h), interpolation=cv2.INTER_AREA)
            diff = np.mean(np.abs(rgb_small.astype(np.float32) - bg_s.astype(np.float32)), axis=2)
            return np.clip((diff - 12.0) / 26.0, 0.0, 1.0).astype(np.float32)

        return np.ones((h, w), dtype=np.float32)

    def _segment_person_mask(self, rgb_frame: np.ndarray) -> np.ndarray:
        """Backward-compatible wrapper returning a person mask at rgb_frame resolution."""
        h, w = rgb_frame.shape[:2]
        mw = min(w, 320)
        mh = max(180, int(round(mw * h / max(1, w)))) if w > 320 else h
        small = cv2.resize(rgb_frame, (mw, mh), interpolation=cv2.INTER_AREA) if (mw != w or mh != h) else rgb_frame
        mask_s = self._segment_person_mask_small(small)
        if mask_s.shape != (h, w):
            return cv2.resize(mask_s, (w, h), interpolation=cv2.INTER_LINEAR)
        return mask_s

    def _match_background_exposure(
        self,
        live_small_u8: np.ndarray,
        saved_bg: np.ndarray,
        person_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Match saved_bg's lighting & color to live frame across ANY background.

        Returns `(matched_bg_full_u8, matched_bg_small_u8)` using fast C++ OpenCV SIMD ops
        (no full-HD float32 Python allocations -> ~10x faster at 1280x720).
        """
        h, w = saved_bg.shape[:2]
        mh, mw = live_small_u8.shape[:2]
        sw, sh = 96, max(54, int(round(96 * h / max(1, w))))

        live_s = cv2.resize(live_small_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        bg_s = cv2.resize(saved_bg, (sw, sh), interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(person_mask, (sw, sh), interpolation=cv2.INTER_LINEAR)

        # Convert to CIE LAB (float32): L = lightness [0..255], a/b = chrominance [0..255]
        live_lab_s = cv2.cvtColor(live_s, cv2.COLOR_RGB2LAB).astype(np.float32)
        bg_lab_s = cv2.cvtColor(bg_s, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Non-person visible background mask (eroded slightly so edge fringes never pollute colors)
        bg_valid = np.clip(1.0 - mask_s * 1.45, 0.0, 1.0)
        bg_valid = cv2.erode(bg_valid, np.ones((3, 3), np.float32), iterations=1)

        if float(np.mean(bg_valid)) < 0.05:
            # Person fills nearly the whole frame: reuse last stable LAB adjustment if available
            if self._prev_gain is not None and self._prev_gain.shape == (sh, sw, 3):
                matched_lab_s = np.clip(bg_lab_s + self._prev_gain, 0.0, 255.0).astype(np.uint8)
                matched_rgb_s = cv2.cvtColor(matched_lab_s, cv2.COLOR_LAB2RGB)
                return self._apply_rgb_delta(saved_bg, bg_s, matched_rgb_s, mw, mh)
            return saved_bg, cv2.resize(saved_bg, (mw, mh), interpolation=cv2.INTER_AREA)

        # Give extra weight to the visible ring immediately surrounding the person silhouette
        near_ring = cv2.dilate((mask_s > 0.15).astype(np.float32), np.ones((15, 15), np.float32), iterations=1)
        weights = bg_valid * (1.0 + 3.0 * near_ring)
        w3 = weights[..., None]
        w_sum = np.maximum(1e-3, np.sum(w3, axis=(0, 1)))

        # Stage 1: Weighted per-channel LAB affine transfer (mean + gentle contrast/std match)
        mean_live = np.sum(live_lab_s * w3, axis=(0, 1)) / w_sum
        mean_bg = np.sum(bg_lab_s * w3, axis=(0, 1)) / w_sum

        var_live = np.sum(((live_lab_s - mean_live) ** 2) * w3, axis=(0, 1)) / w_sum
        var_bg = np.sum(((bg_lab_s - mean_bg) ** 2) * w3, axis=(0, 1)) / w_sum
        std_live = np.sqrt(np.maximum(1.0, var_live))
        std_bg = np.sqrt(np.maximum(1.0, var_bg))

        scale = np.clip(std_live / std_bg, 0.72, 1.38)
        scale[1] = np.clip(scale[1], 0.85, 1.18)
        scale[2] = np.clip(scale[2], 0.85, 1.18)

        affine_bg_s = (bg_lab_s - mean_bg) * scale + mean_live

        # Stage 2: Spatially-varying residual field in LAB via normalized convolution
        residual_s = np.clip(live_lab_s - affine_bg_s, -65.0, 65.0)
        bw3 = bg_valid[..., None]
        num = cv2.GaussianBlur(residual_s * bw3, (0, 0), sigmaX=16.0, sigmaY=16.0)
        den = cv2.GaussianBlur(bg_valid, (0, 0), sigmaX=16.0, sigmaY=16.0)[..., None]
        local_delta_s = np.clip(num / np.maximum(0.03, den), -55.0, 55.0)
        conf_w = np.clip(den * 3.0, 0.0, 1.0)
        local_delta_s = local_delta_s * conf_w

        total_delta_s = (affine_bg_s - bg_lab_s) + local_delta_s

        # Smooth temporally so auto-exposure adjustments never visibly pulse
        if self._prev_gain is not None and self._prev_gain.shape == total_delta_s.shape:
            total_delta_s = total_delta_s * 0.40 + self._prev_gain * 0.60
        self._prev_gain = total_delta_s

        matched_lab_s = np.clip(bg_lab_s + total_delta_s, 0.0, 255.0).astype(np.uint8)
        matched_rgb_s = cv2.cvtColor(matched_lab_s, cv2.COLOR_LAB2RGB)
        return self._apply_rgb_delta(saved_bg, bg_s, matched_rgb_s, mw, mh)

    @staticmethod
    def _apply_rgb_delta(
        saved_bg: np.ndarray,
        bg_s: np.ndarray,
        matched_rgb_s: np.ndarray,
        mw: int,
        mh: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply positive/negative RGB lighting delta in pure C++ uint8 OpenCV (saturating add/sub)."""
        h, w = saved_bg.shape[:2]
        delta_i16 = matched_rgb_s.astype(np.int16) - bg_s.astype(np.int16)
        pos_s = np.clip(delta_i16, 0, 255).astype(np.uint8)
        neg_s = np.clip(-delta_i16, 0, 255).astype(np.uint8)

        pos_full = cv2.resize(pos_s, (w, h), interpolation=cv2.INTER_LINEAR)
        neg_full = cv2.resize(neg_s, (w, h), interpolation=cv2.INTER_LINEAR)
        matched_full = cv2.subtract(cv2.add(saved_bg, pos_full), neg_full)
        matched_small = cv2.resize(matched_rgb_s, (mw, mh), interpolation=cv2.INTER_LINEAR)
        return matched_full, matched_small

    @staticmethod
    def _is_valid_rgb_frame(frame: np.ndarray | None) -> bool:
        """Verify frame is a non-empty 3-channel uint8 image and not a completely blank/black signal."""
        if frame is None or not isinstance(frame, np.ndarray):
            return False
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < 32 or frame.shape[1] < 32:
            return False
        if frame.dtype != np.uint8:
            return False
        # Reject completely dead/all-zero frames (mean < 2.0)
        if float(frame[::8, ::8].mean()) < 2.0:
            return False
        return True

    def _validate_bg_sample(self, rgb_frame: np.ndarray) -> tuple[bool, bool]:
        """Validate one candidate empty-room frame.

        Returns `(is_acceptable, person_detected)`.
        Rejects frames with a person still in view or sudden heavy motion blur while stepping out.
        """
        h, w = rgb_frame.shape[:2]
        mw = 320
        mh = max(180, int(round(mw * h / max(1, w))))
        small = cv2.resize(rgb_frame, (mw, mh), interpolation=cv2.INTER_AREA)

        # 1. Person-in-view check using MediaPipe Selfie Segmentation
        if self._segmenter is not None:
            mask = self._segment_person_mask_small(small)
            if float(np.mean(mask > 0.5)) > 0.08:
                self._last_bg_small = small
                return False, True

        # 2. Sudden motion / exit blur check (skip transient high-motion frames up to a small cap)
        if self._last_bg_small is not None and self._last_bg_small.shape == small.shape:
            motion = float(np.mean(cv2.absdiff(small, self._last_bg_small)))
            if motion > 14.0 and self._bg_motion_skips < 12:
                self._bg_motion_skips += 1
                self._last_bg_small = small
                return False, False

        self._last_bg_small = small
        return True, False

    def step_alpha_only(self) -> InvisibilityStatus:
        """Advance the smooth 0.6s invisibility fade timer without modifying the camera frame.

        Used when an AI Background Replacement (Image / Video / Remove / Blur) is active so
        Invisible Mode fades the user smoothly into their active chosen background instead of
        dropping it to reveal the real room.
        """
        now = time.perf_counter()
        dt = max(0.005, min(0.1, now - self._last_frame_ts))
        self._last_frame_ts = now
        target_alpha = 1.0 if self._enabled else 0.0
        if self._alpha < target_alpha:
            self._alpha = min(1.0, self._alpha + dt * 1.67)
        elif self._alpha > target_alpha:
            self._alpha = max(0.0, self._alpha - dt * 1.67)
        if self._alpha <= 0.005:
            self._prev_mask = None
        return InvisibilityStatus(
            enabled=self._enabled,
            alpha=self._alpha,
            has_background=self._background is not None,
            capturing_bg=self._capture_start_ts is not None,
            segmenter_ready=self._segmenter is not None,
        )

    def apply(self, rgb_frame: np.ndarray) -> tuple[np.ndarray, InvisibilityStatus]:
        """Process one RGB frame: handle background capture and composite invisibility cloak."""
        now = time.perf_counter()
        dt = max(0.005, min(0.1, now - self._last_frame_ts))
        self._last_frame_ts = now

        status = InvisibilityStatus(
            enabled=self._enabled,
            alpha=self._alpha,
            has_background=self._background is not None,
            segmenter_ready=self._segmenter is not None,
        )

        # Guard against invalid / empty / black frames so the pipeline never crashes
        if not self._is_valid_rgb_frame(rgb_frame):
            if self._capture_start_ts is not None:
                status.capturing_bg = True
                status.valid_samples_captured = self._bg_sample_count
                status.bg_capture_progress = min(1.0, self._bg_sample_count / self._bg_target_samples)
            return rgb_frame, status

        # 1. Handle active empty-room background capture countdown & validated 8-frame accumulation
        if self._capture_start_ts is not None:
            elapsed = now - self._capture_start_ts
            if elapsed < self._countdown_s:
                status.capturing_bg = True
                status.countdown_remaining = max(0.0, self._countdown_s - elapsed)
                status.valid_samples_captured = 0
                status.bg_capture_progress = 0.0
                return rgb_frame, status

            if self._sampling_start_ts is None:
                self._sampling_start_ts = now

            acceptable, person_seen = self._validate_bg_sample(rgb_frame)
            if not acceptable:
                if (now - self._sampling_start_ts) >= self._capture_timeout_s:
                    reason = (
                        "Person remained in camera view — step completely out of frame and try again."
                        if person_seen
                        else "Camera image stayed unstable — please try capturing background again."
                    )
                    logger.warning("Background capture aborted: %s", reason)
                    return rgb_frame, self.cancel_background_capture(reason)
                status.capturing_bg = True
                status.person_in_view = person_seen
                status.valid_samples_captured = self._bg_sample_count
                status.bg_capture_progress = min(1.0, self._bg_sample_count / self._bg_target_samples)
                return rgb_frame, status

            if self._bg_accum is None or self._bg_accum.shape != rgb_frame.shape:
                self._bg_accum = rgb_frame.astype(np.float32)
                self._bg_sample_count = 1
            else:
                cv2.accumulate(rgb_frame, self._bg_accum)
                self._bg_sample_count += 1

            status.capturing_bg = True
            status.valid_samples_captured = self._bg_sample_count
            status.bg_capture_progress = min(1.0, self._bg_sample_count / self._bg_target_samples)
            if self._bg_sample_count >= self._bg_target_samples:
                self._background = np.clip(
                    self._bg_accum / float(self._bg_sample_count), 0.0, 255.0
                ).astype(np.uint8)
                self._prev_gain = None
                self._prev_mask = None
                self._capture_start_ts = None
                self._sampling_start_ts = None
                self._bg_accum = None
                self._bg_sample_count = 0
                self._last_bg_small = None
                self._bg_motion_skips = 0
                status.capturing_bg = False
                status.has_background = True
                status.just_captured = True

            # Always show the live uncloaked frame while capturing BG so the user can step out cleanly
            if status.capturing_bg:
                return rgb_frame, status

        # 2. Smoothly animate invisibility fade (~0.6s both in and out: 1 / 1.67 ≈ 0.60s)
        target_alpha = 1.0 if self._enabled else 0.0
        if self._alpha < target_alpha:
            self._alpha = min(1.0, self._alpha + dt * 1.67)
        elif self._alpha > target_alpha:
            self._alpha = max(0.0, self._alpha - dt * 1.67)
        status.alpha = self._alpha

        if self._alpha <= 0.005:
            self._prev_mask = None
            return rgb_frame, status

        # 3. Compute soft person mask + shadow-aware halo at fast working resolution (320px wide)
        h, w = rgb_frame.shape[:2]
        mw = 320
        mh = max(180, int(round(mw * h / max(1, w))))

        live_m_u8 = cv2.resize(rgb_frame, (mw, mh), interpolation=cv2.INTER_AREA)
        raw_s = self._segment_person_mask_small(live_m_u8)
        if raw_s.shape != (mh, mw):
            raw_s = cv2.resize(raw_s, (mw, mh), interpolation=cv2.INTER_LINEAR)
        # Sensitive threshold catches translucent hair / bright clothes against white walls
        person_s = np.clip((raw_s - 0.10) / 0.45, 0.0, 1.0)
        core_s = cv2.dilate(person_s, self._person_dilate_kernel, iterations=1)

        # 4. Prepare exposure- & white-balance-matched replacement background (uint8 SIMD)
        if self._background is not None:
            saved_bg = self._background
            if saved_bg.shape[:2] != (h, w):
                saved_bg = cv2.resize(saved_bg, (w, h), interpolation=cv2.INTER_LINEAR)
            matched_bg_u8, bg_m_u8 = self._match_background_exposure(live_m_u8, saved_bg, core_s)

            # Shadow-aware halo at 320px: absorbs cast wall shadows & unsegmented fringe around body
            halo_s = cv2.dilate(core_s, self._halo_dilate_kernel, iterations=1)
            diff_s = np.mean(cv2.absdiff(live_m_u8, bg_m_u8), axis=2, dtype=np.float32)
            shadow_s = np.clip((diff_s - 6.0) / 14.0, 0.0, 1.0) * halo_s
            final_s = cv2.dilate(np.maximum(core_s, shadow_s), self._person_dilate_kernel, iterations=1)
        else:
            small_bg = cv2.resize(live_m_u8, (max(16, w // 12), max(16, h // 12)), interpolation=cv2.INTER_AREA)
            matched_bg_u8 = cv2.GaussianBlur(
                cv2.resize(small_bg, (w, h), interpolation=cv2.INTER_LINEAR),
                (31, 31),
                0,
            )
            final_s = core_s

        # Wide smooth feathering at 320px (~60px soft blend at 720p — eliminates visible seams on any wall)
        final_s = cv2.GaussianBlur(final_s, (15, 15), 0)
        if self._prev_mask is not None and self._prev_mask.shape == final_s.shape:
            final_s = final_s * 0.65 + self._prev_mask * 0.35
        self._prev_mask = final_s

        # Fast C++ SIMD linear blend at full resolution (replaces slow Python float32 full-HD arrays)
        w_bg = cv2.resize(final_s * float(self._alpha), (w, h), interpolation=cv2.INTER_LINEAR)
        w_fg = 1.0 - w_bg
        out_u8 = cv2.blendLinear(rgb_frame, matched_bg_u8, w_fg, w_bg)

        # 5. Subtle cyan cloaking shimmer ONLY during the 0.6s transition (disappears at alpha=1.0)
        if 0.08 < self._alpha < 0.90:
            edge = np.clip((w_bg * (1.0 - w_bg)) * 4.0, 0.0, 1.0)
            shimmer_w = (edge * (math.sin(self._alpha * math.pi) * 0.45)).astype(np.float32)
            tint = np.empty_like(out_u8)
            tint[:, :] = (34, 211, 238)
            out_u8 = cv2.blendLinear(out_u8, tint, 1.0 - shimmer_w, shimmer_w)

        return out_u8, status
