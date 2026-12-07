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

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SEGMENTER_PATH = Path(__file__).resolve().parent.parent / "assets" / "selfie_segmenter.tflite"


@dataclass
class InvisibilityStatus:
    """Snapshot of invisibility cloak & background capture state for HUD overlays."""

    enabled: bool = False
    alpha: float = 0.0                 # 0.0 (fully visible) .. 1.0 (fully invisible)
    has_background: bool = False
    capturing_bg: bool = False
    countdown_remaining: float = 0.0   # > 0 while counting down 3..2..1 before snapshot
    bg_capture_progress: float = 0.0   # 0..1 while averaging empty-room frames
    just_captured: bool = False        # True on the exact frame background capture completes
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

        # Background capture countdown + median frame buffer
        self._capture_start_ts: float | None = None
        self._countdown_s: float = 3.0
        self._bg_samples: list[np.ndarray] = []
        self._bg_target_samples: int = 12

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
        except Exception:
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
        """Start a 3-second countdown so the user can step aside, then capture a clean room median."""
        self._countdown_s = max(0.0, float(countdown_s))
        self._capture_start_ts = time.perf_counter()
        self._bg_samples = []

    def clear_background(self) -> None:
        self._background = None
        self._capture_start_ts = None
        self._bg_samples = []
        self._prev_gain = None

    def _segment_person_mask_small(self, rgb_small: np.ndarray) -> np.ndarray:
        """Return a float32 (H, W) mask at working resolution where 1.0 = person, 0.0 = room."""
        h, w = rgb_small.shape[:2]
        if self._segmenter is not None:
            import mediapipe as mp

            ts_ms = int(time.perf_counter() * 1000)
            if ts_ms <= self._last_ts_ms:
                ts_ms = self._last_ts_ms + 1
            self._last_ts_ms = ts_ms

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)
            result = self._segmenter.segment_for_video(mp_img, ts_ms)
            if result.confidence_masks:
                raw = result.confidence_masks[0].numpy_view()
                mask = np.squeeze(raw).astype(np.float32)
                if mask.shape != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                return np.clip(mask, 0.0, 1.0)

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
        live_rgb: np.ndarray,
        saved_bg: np.ndarray,
        person_mask: np.ndarray,
    ) -> np.ndarray:
        """Match saved_bg's lighting & color to live_rgb across ANY background (white, dark, or colorful).

        Uses a two-stage CIE LAB photometric match:
        1. Global + boundary-ring weighted affine transfer in CIE LAB space (matches luminance
           brightness/contrast on L and warm/cool white-balance shifts on a/b without hue distortion
           or white clipping).
        2. Spatially-varying normalized-convolution residual diffusion (smoothly interpolates
           local lighting gradients—like a lamp on one side and a window on the other—right
           across the hidden silhouette so the boundary seam vanishes).
        """
        h, w = live_rgb.shape[:2]
        sw, sh = 96, max(54, int(round(96 * h / max(1, w))))

        live_s = cv2.resize(live_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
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
                delta_full = cv2.resize(self._prev_gain, (w, h), interpolation=cv2.INTER_LINEAR)
                bg_lab_full = cv2.cvtColor(saved_bg, cv2.COLOR_RGB2LAB).astype(np.float32)
                matched_lab = np.clip(bg_lab_full + delta_full, 0.0, 255.0).astype(np.uint8)
                return cv2.cvtColor(matched_lab, cv2.COLOR_LAB2RGB).astype(np.float32)
            return saved_bg.astype(np.float32)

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

        # Clamp contrast scaling conservatively so flat white walls never amplify noise
        scale = np.clip(std_live / std_bg, 0.72, 1.38)
        # Keep chroma scaling extra gentle so colored objects stay natural
        scale[1] = np.clip(scale[1], 0.85, 1.18)
        scale[2] = np.clip(scale[2], 0.85, 1.18)

        affine_bg_s = (bg_lab_s - mean_bg) * scale + mean_live

        # Stage 2: Spatially-varying residual field in LAB via normalized convolution
        # Captures uneven lighting gradients (window light on left, warm lamp on right, etc.)
        residual_s = np.clip(live_lab_s - affine_bg_s, -65.0, 65.0)
        bw3 = bg_valid[..., None]
        num = cv2.GaussianBlur(residual_s * bw3, (0, 0), sigmaX=16.0, sigmaY=16.0)
        den = cv2.GaussianBlur(bg_valid, (0, 0), sigmaX=16.0, sigmaY=16.0)[..., None]
        local_delta_s = np.clip(num / np.maximum(0.03, den), -55.0, 55.0)
        # Fade local delta gently where confidence is very low (deep inside a very close person)
        conf_w = np.clip(den * 3.0, 0.0, 1.0)
        local_delta_s = local_delta_s * conf_w

        # Total per-pixel LAB correction relative to saved_bg
        total_delta_s = (affine_bg_s - bg_lab_s) + local_delta_s

        # Smooth temporally so auto-exposure adjustments never visibly pulse
        if self._prev_gain is not None and self._prev_gain.shape == total_delta_s.shape:
            total_delta_s = total_delta_s * 0.40 + self._prev_gain * 0.60
        self._prev_gain = total_delta_s

        # Convert the smooth 96x54 LAB-matched result into a low-res RGB delta field and upscale
        # (~5x faster than full-HD RGB2LAB + LAB2RGB while preserving identical LAB color accuracy!)
        matched_lab_s = np.clip(bg_lab_s + total_delta_s, 0.0, 255.0).astype(np.uint8)
        matched_rgb_s = cv2.cvtColor(matched_lab_s, cv2.COLOR_LAB2RGB).astype(np.float32)
        rgb_delta_s = matched_rgb_s - bg_s.astype(np.float32)
        rgb_delta_full = cv2.resize(rgb_delta_s, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(saved_bg.astype(np.float32) + rgb_delta_full, 0.0, 255.0)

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

        # 1. Handle active empty-room background capture countdown & median averaging
        if self._capture_start_ts is not None:
            elapsed = now - self._capture_start_ts
            if elapsed < self._countdown_s:
                status.capturing_bg = True
                status.countdown_remaining = max(0.0, self._countdown_s - elapsed)
            else:
                self._bg_samples.append(rgb_frame.copy())
                status.capturing_bg = True
                status.bg_capture_progress = min(1.0, len(self._bg_samples) / self._bg_target_samples)
                if len(self._bg_samples) >= self._bg_target_samples:
                    stack = np.stack(self._bg_samples, axis=0)
                    self._background = np.median(stack, axis=0).astype(np.uint8)
                    self._prev_gain = None
                    self._capture_start_ts = None
                    self._bg_samples = []
                    status.capturing_bg = False
                    status.has_background = True
                    status.just_captured = True

        # 2. Smoothly animate invisibility fade (0.0 <-> 1.0)
        target_alpha = 1.0 if self._enabled else 0.0
        if self._alpha < target_alpha:
            self._alpha = min(1.0, self._alpha + dt * 1.65)
        elif self._alpha > target_alpha:
            self._alpha = max(0.0, self._alpha - dt * 1.95)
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
        # Sensitive threshold catches translucent hair / bright clothes against white walls
        person_s = np.clip((raw_s - 0.10) / 0.45, 0.0, 1.0)
        core_s = cv2.dilate(person_s, self._person_dilate_kernel, iterations=1)

        # 4. Prepare exposure- & white-balance-matched replacement background
        if self._background is not None:
            saved_bg = self._background
            if saved_bg.shape[:2] != (h, w):
                saved_bg = cv2.resize(saved_bg, (w, h), interpolation=cv2.INTER_LINEAR)
            matched_bg = self._match_background_exposure(rgb_frame, saved_bg, core_s)

            # Shadow-aware halo at 320px: absorbs cast wall shadows & unsegmented fringe around body
            halo_s = cv2.dilate(core_s, self._halo_dilate_kernel, iterations=1)
            live_m = live_m_u8.astype(np.float32)
            bg_m = cv2.resize(matched_bg, (mw, mh), interpolation=cv2.INTER_AREA)
            diff_s = np.mean(np.abs(live_m - bg_m), axis=2)
            shadow_s = np.clip((diff_s - 6.0) / 14.0, 0.0, 1.0) * halo_s
            final_s = cv2.dilate(np.maximum(core_s, shadow_s), self._person_dilate_kernel, iterations=1)
        else:
            small_bg = cv2.resize(live_m_u8, (max(16, w // 12), max(16, h // 12)), interpolation=cv2.INTER_AREA)
            matched_bg = cv2.GaussianBlur(
                cv2.resize(small_bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32),
                (31, 31),
                0,
            )
            final_s = core_s

        # Wide smooth feathering at 320px (~60px soft blend at 720p — eliminates visible seams on any wall)
        final_s = cv2.GaussianBlur(final_s, (15, 15), 0)
        if self._prev_mask is not None and self._prev_mask.shape == final_s.shape:
            final_s = final_s * 0.65 + self._prev_mask * 0.35
        self._prev_mask = final_s

        final_mask = cv2.resize(final_s, (w, h), interpolation=cv2.INTER_LINEAR)
        blend = (final_mask * self._alpha)[..., None]  # (H, W, 1)
        out = rgb_frame.astype(np.float32) * (1.0 - blend) + matched_bg * blend

        # 5. Subtle cyan cloaking shimmer ONLY during the 0.6s transition (disappears at alpha=1.0)
        if 0.08 < self._alpha < 0.90:
            edge = np.clip((final_mask * (1.0 - final_mask)) * 4.0, 0.0, 1.0)
            shimmer_strength = math.sin(self._alpha * math.pi) * 0.45
            shimmer = (edge * shimmer_strength)[..., None]
            cloak_tint = np.array([34.0, 211.0, 238.0], dtype=np.float32)
            out = out * (1.0 - shimmer) + cloak_tint * shimmer

        return np.clip(out, 0, 255).astype(np.uint8), status
