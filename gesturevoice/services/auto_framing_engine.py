"""AI Auto Framing Engine for GestureVoice.

Uses MediaPipe BlazeFace (`blaze_face_short_range.tflite`) with automatic OpenCV Haar Cascade
fallback to detect one or multiple faces and smoothly pan/zoom a digital crop window so the
speaker(s) stay naturally framed with broadcast headroom — without physical PTZ hardware.

Supported modes:
- "smart"  : Automatically switches between Single Person (<= 1 face) and Group (>= 2 faces).
- "single" : Tracks the primary speaker and keeps them smoothly centered.
- "group"  : Computes a group bounding region keeping all detected people in frame.
- "manual" : Disables automatic framing and returns the original full camera frame.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)

FramingMode = Literal["smart", "single", "group", "manual"]

DEFAULT_FACE_MODEL_PATH = Path(__file__).resolve().parent.parent / "assets" / "blaze_face_short_range.tflite"


@dataclass
class FaceBox:
    """Normalized face bounding box in [0..1] camera coordinates."""

    x: float
    y: float
    w: float
    h: float
    score: float = 0.9

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    @property
    def area(self) -> float:
        return max(0.0, self.w * self.h)


@dataclass
class AutoFramingStatus:
    """Per-frame status snapshot for UI indicators and framing preview diagram."""

    enabled: bool = False
    mode: FramingMode = "smart"
    effective_mode: Literal["single", "group", "manual"] = "manual"
    face_centering: bool = True
    max_zoom: float = 1.6
    current_zoom: float = 1.0
    face_count: int = 0
    faces: list[tuple[float, float, float, float]] = field(default_factory=list)
    crop_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    detector_name: str = "MediaPipe BlazeFace"
    tracking_state: str = "Manual"
    error: str = ""


class AutoFramingEngine:
    """Smooth digital pan & zoom auto-framing powered by MediaPipe FaceDetector."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        detect_fn: Callable[[np.ndarray], list[FaceBox]] | None = None,
    ) -> None:
        self._model_path = Path(model_path) if model_path else DEFAULT_FACE_MODEL_PATH
        self._custom_detect_fn = detect_fn
        self._mp_detector = None
        self._haar_cascade = None
        self._detector_name: str = "Unavailable"
        self._last_ts_ms: int = 0
        self._last_error: str = ""

        # User configuration
        self._enabled: bool = False
        self._mode: FramingMode = "smart"
        self._face_centering: bool = True
        self._max_zoom: float = 1.6

        # Smooth crop state in normalized [0..1] coordinates: center (cx, cy) and zoom >= 1.0
        self._cur_cx: float = 0.5
        self._cur_cy: float = 0.5
        self._cur_zoom: float = 1.0
        self._target_cx: float = 0.5
        self._target_cy: float = 0.5
        self._target_zoom: float = 1.0

        # Tracking continuity & disappearance hold
        self._last_frame_ts: float = time.perf_counter()
        self._last_face_seen_ts: float = 0.0
        self._last_primary_xy: tuple[float, float] | None = None
        self._hold_duration_s: float = 1.5
        self._last_faces: list[FaceBox] = []
        self._detect_counter: int = 0

        if self._custom_detect_fn is None:
            self._init_detector()
        else:
            self._detector_name = "Custom Face Detector"

    def _init_detector(self) -> None:
        # 1. Primary: MediaPipe BlazeFace (fast, multi-face, robust across lighting/angles)
        if self._model_path.exists():
            try:
                from mediapipe.tasks.python import BaseOptions, vision

                opts = vision.FaceDetectorOptions(
                    base_options=BaseOptions(model_asset_path=str(self._model_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    min_detection_confidence=0.45,
                )
                self._mp_detector = vision.FaceDetector.create_from_options(opts)
                self._detector_name = "MediaPipe BlazeFace"
                self._last_error = ""
                return
            except Exception as exc:
                logger.warning("AutoFramingEngine: MediaPipe FaceDetector init failed: %s", exc)
                self._mp_detector = None

        # 2. Automatic fallback: OpenCV Haar Cascade (zero external download)
        try:
            haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if haar_path.is_file():
                cc = cv2.CascadeClassifier(str(haar_path))
                if not cc.empty():
                    self._haar_cascade = cc
                    self._detector_name = "OpenCV Haar Fallback"
                    self._last_error = ""
                    return
        except Exception as exc:
            logger.warning("AutoFramingEngine: OpenCV Haar fallback init failed: %s", exc)

        self._detector_name = "Unavailable"
        self._last_error = "Face detection model unavailable — using original camera framing."

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def mode(self) -> FramingMode:
        return self._mode

    @property
    def face_centering(self) -> bool:
        return self._face_centering

    @property
    def max_zoom(self) -> float:
        return self._max_zoom

    @property
    def detector_ready(self) -> bool:
        return (
            self._custom_detect_fn is not None
            or self._mp_detector is not None
            or self._haar_cascade is not None
        )

    def set_enabled(self, enabled: bool) -> AutoFramingStatus:
        self._enabled = bool(enabled)
        if not self._enabled:
            self._target_cx, self._target_cy, self._target_zoom = 0.5, 0.5, 1.0
        return self.status()

    def set_mode(self, mode: FramingMode) -> AutoFramingStatus:
        if mode in ("smart", "single", "group", "manual"):
            self._mode = mode
            if mode == "manual":
                self._target_cx, self._target_cy, self._target_zoom = 0.5, 0.5, 1.0
            else:
                self._enabled = True
        return self.status()

    def set_face_centering(self, enabled: bool) -> AutoFramingStatus:
        self._face_centering = bool(enabled)
        return self.status()

    def set_max_zoom(self, max_zoom: float) -> AutoFramingStatus:
        self._max_zoom = max(1.0, min(2.2, float(max_zoom)))
        return self.status()

    def reset(self) -> AutoFramingStatus:
        self._enabled = False
        self._mode = "manual"
        self._cur_cx = self._target_cx = 0.5
        self._cur_cy = self._target_cy = 0.5
        self._cur_zoom = self._target_zoom = 1.0
        self._last_faces = []
        self._last_primary_xy = None
        return self.status()

    def close(self) -> None:
        if self._mp_detector is not None:
            try:
                self._mp_detector.close()
            except Exception:
                pass
            self._mp_detector = None
        self._haar_cascade = None

    # ------------------------------------------------------------------
    # Face Detection
    # ------------------------------------------------------------------

    def _detect_faces(self, rgb_frame: np.ndarray) -> list[FaceBox]:
        if self._custom_detect_fn is not None:
            try:
                return list(self._custom_detect_fn(rgb_frame))
            except Exception as exc:
                logger.warning("Custom face detector error: %s", exc)
                return []

        h, w = rgb_frame.shape[:2]
        dw = min(w, 320)
        dh = max(120, int(round(dw * h / max(1, w)))) if w > 320 else h
        small = cv2.resize(rgb_frame, (dw, dh), interpolation=cv2.INTER_AREA) if (dw != w or dh != h) else rgb_frame

        if self._mp_detector is not None:
            try:
                import mediapipe as mp

                ts_ms = int(time.perf_counter() * 1000)
                if ts_ms <= self._last_ts_ms:
                    ts_ms = self._last_ts_ms + 1
                self._last_ts_ms = ts_ms
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
                res = self._mp_detector.detect_for_video(mp_img, ts_ms)
                boxes: list[FaceBox] = []
                for det in res.detections or []:
                    bb = det.bounding_box
                    score = float(det.categories[0].score) if det.categories else 0.85
                    fx = max(0.0, min(1.0, bb.origin_x / float(dw)))
                    fy = max(0.0, min(1.0, bb.origin_y / float(dh)))
                    fw = max(0.01, min(1.0 - fx, bb.width / float(dw)))
                    fh = max(0.01, min(1.0 - fy, bb.height / float(dh)))
                    boxes.append(FaceBox(fx, fy, fw, fh, score))
                return boxes
            except Exception as exc:
                logger.warning("MediaPipe FaceDetector runtime error: %s", exc)
                return []

        if self._haar_cascade is not None:
            try:
                gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
                rects = self._haar_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
                return [
                    FaceBox(
                        x=float(x) / dw,
                        y=float(y) / dh,
                        w=float(rw) / dw,
                        h=float(rh) / dh,
                        score=0.8,
                    )
                    for (x, y, rw, rh) in rects
                ]
            except Exception as exc:
                logger.warning("OpenCV Haar face detection error: %s", exc)
                return []

        return []

    # ------------------------------------------------------------------
    # Framing Target Calculation & Smooth Pan/Zoom
    # ------------------------------------------------------------------

    def _select_primary_face(self, faces: list[FaceBox]) -> FaceBox:
        """Pick the primary speaker (preferring largest face with gentle continuity toward previous)."""
        if len(faces) == 1:
            return faces[0]

        def _score(f: FaceBox) -> float:
            prox = 0.0
            if self._last_primary_xy is not None:
                d = math.hypot(f.cx - self._last_primary_xy[0], f.cy - self._last_primary_xy[1])
                prox = max(0.0, 0.25 - d) * 0.4
            return f.area + prox

        return max(faces, key=_score)

    def _compute_crop_rect(self, cx: float, cy: float, zoom: float) -> tuple[float, float, float, float]:
        z = max(1.0, min(self._max_zoom, zoom))
        cw = 1.0 / z
        ch = 1.0 / z
        x0 = max(0.0, min(1.0 - cw, cx - cw * 0.5))
        y0 = max(0.0, min(1.0 - ch, cy - ch * 0.5))
        return (x0, y0, cw, ch)

    def _effective_mode(self, face_count: int) -> Literal["single", "group", "manual"]:
        if not self._enabled or self._mode == "manual":
            return "manual"
        if self._mode == "smart":
            return "group" if face_count >= 2 else "single"
        return self._mode

    def status(self, tracking_state: str = "") -> AutoFramingStatus:
        eff = self._effective_mode(len(self._last_faces))
        if not tracking_state:
            if eff == "manual":
                tracking_state = "Manual (Full Frame)"
            elif len(self._last_faces) == 0:
                tracking_state = "No face found"
            elif eff == "group":
                tracking_state = f"Group Framing ({len(self._last_faces)} people)"
            else:
                tracking_state = "Tracking Primary Speaker"
        return AutoFramingStatus(
            enabled=self._enabled,
            mode=self._mode,
            effective_mode=eff,
            face_centering=self._face_centering,
            max_zoom=self._max_zoom,
            current_zoom=round(self._cur_zoom, 2),
            face_count=len(self._last_faces),
            faces=[(f.x, f.y, f.w, f.h) for f in self._last_faces],
            crop_rect=self._compute_crop_rect(self._cur_cx, self._cur_cy, self._cur_zoom),
            detector_name=self._detector_name,
            tracking_state=tracking_state,
            error=self._last_error,
        )

    def apply(
        self,
        display_rgb: np.ndarray,
        detect_rgb: np.ndarray | None = None,
    ) -> tuple[np.ndarray, AutoFramingStatus]:
        """Detect faces on `detect_rgb` (or `display_rgb`) and apply smooth digital auto-framing."""
        now = time.perf_counter()
        dt = max(0.005, min(0.15, now - self._last_frame_ts))
        self._last_frame_ts = now

        if (
            display_rgb is None
            or not isinstance(display_rgb, np.ndarray)
            or display_rgb.ndim != 3
            or display_rgb.shape[2] != 3
            or display_rgb.size == 0
        ):
            return display_rgb, self.status("Invalid Frame")

        # Manual / disabled fast path: smoothly ease back to 1.0x then zero-copy passthrough
        if not self._enabled or self._mode == "manual":
            self._target_cx, self._target_cy, self._target_zoom = 0.5, 0.5, 1.0
            if self._cur_zoom <= 1.005 and abs(self._cur_cx - 0.5) < 0.004 and abs(self._cur_cy - 0.5) < 0.004:
                self._cur_cx, self._cur_cy, self._cur_zoom = 0.5, 0.5, 1.0
                self._last_faces = []
                return display_rgb, self.status("Manual (Full Frame)")
        else:
            if not self.detector_ready:
                self._last_error = "Face detection model unavailable — using original camera framing."
                return display_rgb, self.status("Detector Unavailable")

            # Run face detection on every 2nd frame while smoothly interpolating at full camera FPS
            # (cuts CPU load in half while maintaining <66ms detection responsiveness).
            self._detect_counter = (self._detect_counter + 1) % 2
            if self._detect_counter == 1 or not self._last_faces:
                src_det = detect_rgb if detect_rgb is not None else display_rgb
                self._last_faces = self._detect_faces(src_det)

            faces = self._last_faces
            eff = self._effective_mode(len(faces))

            if faces:
                self._last_face_seen_ts = now
                if eff == "single":
                    primary = self._select_primary_face(faces)
                    self._last_primary_xy = (primary.cx, primary.cy)
                    # Ideal face height ~24% of cropped height -> smooth distance-based zoom in/out
                    desired_zoom = 0.24 / max(0.08, primary.h)
                    # Off-center pan headroom: if Face Centering is ON and the speaker sits off-center
                    # at normal desk distance (where height-based zoom alone would stall at 1.00x and
                    # leave zero room to pan), apply gentle digital zoom so the camera actually centers them.
                    if self._face_centering and self._max_zoom > 1.0:
                        off_x = abs(primary.cx - 0.5)
                        off_y = abs(primary.cy - 0.40)
                        off_center = max(off_x, off_y * 0.85)
                        if off_center > 0.06:
                            safe_face_cap = min(self._max_zoom, 0.52 / max(0.10, primary.h))
                            pan_zoom = 1.0 + (off_center - 0.06) * 2.2
                            desired_zoom = max(desired_zoom, min(safe_face_cap, pan_zoom))
                    desired_zoom = max(1.0, min(self._max_zoom, desired_zoom))
                    if self._face_centering:
                        # Natural broadcast headroom: place face slightly above vertical center (~40% from top)
                        crop_h = 1.0 / desired_zoom
                        tcx = primary.cx
                        tcy = primary.cy + 0.09 * crop_h
                    else:
                        tcx, tcy = 0.5, 0.5
                    # Anti-jitter dead-zone for micro head movements
                    if abs(tcx - self._target_cx) > 0.015:
                        self._target_cx = tcx
                    if abs(tcy - self._target_cy) > 0.015:
                        self._target_cy = tcy
                    if abs(desired_zoom - self._target_zoom) > 0.03:
                        self._target_zoom = desired_zoom
                else:
                    # Group Mode: union box of ALL detected faces with generous margins
                    min_x = min(f.x for f in faces)
                    min_y = min(f.y for f in faces)
                    max_x = max(f.x + f.w for f in faces)
                    max_y = max(f.y + f.h for f in faces)
                    gw = max_x - min_x
                    gh = max_y - min_y
                    gcx = (min_x + max_x) * 0.5
                    gcy = (min_y + max_y) * 0.5

                    # Generous horizontal/vertical breathing room so nobody gets clipped
                    needed_w = min(1.0, gw * 1.65 + 0.14)
                    needed_h = min(1.0, gh * 2.40 + 0.16)
                    needed_span = max(needed_w, needed_h)
                    # Prioritize keeping everyone visible over zooming
                    desired_zoom = 1.0 / max(0.45, needed_span)
                    desired_zoom = max(1.0, min(self._max_zoom, desired_zoom))
                    if self._face_centering:
                        crop_h = 1.0 / desired_zoom
                        tcx = gcx
                        tcy = gcy + 0.07 * crop_h
                    else:
                        tcx, tcy = 0.5, 0.5
                    self._target_cx = tcx
                    self._target_cy = tcy
                    self._target_zoom = desired_zoom
            else:
                # Face temporarily disappeared: hold steady for 1.5s, then ease gently back to 1.0x
                if self._last_face_seen_ts == 0.0 or (now - self._last_face_seen_ts) > self._hold_duration_s:
                    self._target_cx, self._target_cy, self._target_zoom = 0.5, 0.5, 1.0

        # Exponential time-based smoothing (cinematic pan/zoom with zero sudden jumps)
        k_pan = 1.0 - math.exp(-dt / 0.22)
        k_zoom = 1.0 - math.exp(-dt / 0.30)
        self._cur_cx += (self._target_cx - self._cur_cx) * k_pan
        self._cur_cy += (self._target_cy - self._cur_cy) * k_pan
        self._cur_zoom += (self._target_zoom - self._cur_zoom) * k_zoom

        if self._cur_zoom <= 1.005:
            return display_rgb, self.status()

        h, w = display_rgb.shape[:2]
        x0_n, y0_n, cw_n, ch_n = self._compute_crop_rect(self._cur_cx, self._cur_cy, self._cur_zoom)
        cw_px = max(64, min(w, int(round(cw_n * w))))
        ch_px = max(64, min(h, int(round(ch_n * h))))
        x0_px = max(0, min(w - cw_px, int(round(x0_n * w))))
        y0_px = max(0, min(h - ch_px, int(round(y0_n * h))))

        cropped = display_rgb[y0_px : y0_px + ch_px, x0_px : x0_px + cw_px]
        framed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(framed), self.status()
