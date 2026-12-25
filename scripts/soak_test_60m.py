"""Endurance / Long-Run Soak Test for GestureVoice (Requirement #7).

Runs the active GestureVoice processing pipeline (GestureEngine + BackgroundReplacementEngine +
AutoFramingEngine + AudioEnhancementEngine + AudioOutputRouter + OBSVirtualCamOutput +
AppController with mocked mouse/camera/mic and ZERO network access) and samples:
- RSS Memory (MB)
- Process CPU (%)
- Thread count
- Win32 Handle count (GetProcessHandleCount)
- Win32 GDI & USER object counts (GetGuiResources)
- Achieved pipeline FPS

Supports:
  --minutes N         Real wall-clock continuous soak duration (default: 60.0)
  --sample-every S    Sample interval in seconds (default: 30.0)
  --accelerated-frames N  Optional frame-count accelerated mode (e.g. 108000 = 60 min @ 30 FPS)
  --csv PATH          Optional CSV output path for time-series samples
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gc
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from gesturevoice.services.audio_enhancement import AudioEnhancementConfig
from gesturevoice.services.auto_framing_engine import AutoFramingEngine, FaceBox
from gesturevoice.services.background_engine import BackgroundReplacementEngine
from gesturevoice.services.gesture_engine import GestureEngine
from gesturevoice.services.health_monitor import ProcessResourceSampler
from gesturevoice.services.system_executor import SystemExecutor
from gesturevoice.services.virtual_camera import OBSVirtualCamOutput
from gesturevoice.services.virtual_microphone import AudioOutputRouter
from gesturevoice.state import AppController
from tests.test_hand_control import _FakeClock, _MockMouseBackend, make_hand


def _get_win32_handle_and_gui_counts() -> tuple[int, int, int]:
    """Return (handles, gdi_objects, user_objects) for the current Windows process."""
    try:
        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        hproc = kernel32.GetCurrentProcess()
        hcount = ctypes.c_ulong(0)
        kernel32.GetProcessHandleCount(hproc, ctypes.byref(hcount))
        gdi = int(user32.GetGuiResources(hproc, 0))
        usr = int(user32.GetGuiResources(hproc, 1))
        return int(hcount.value), gdi, usr
    except Exception:
        return -1, -1, -1


def _linear_slope(xs: list[float], ys: list[float]) -> float:
    """Compute least-squares slope dy/dx (units per minute when xs are minutes)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-12:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def run_soak(
    minutes: float,
    sample_every: float,
    accelerated_frames: int = 0,
    csv_path: Path | None = None,
) -> int:
    app = QApplication.instance() or QApplication([])

    def _deny_net(*_a, **_kw):
        raise OSError("Network disabled during soak test")

    with (
        patch.object(socket, "socket", side_effect=_deny_net),
        tempfile.TemporaryDirectory(prefix="gv_soak_") as td,
    ):
        td_path = Path(td)
        bg_path = td_path / "soak_bg.png"
        bg_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
        bg_bgr[:, :] = (145, 105, 75)
        cv2.imwrite(str(bg_path), bg_bgr)

        ctrl = AppController(settings_path=td_path / "settings.json")
        ctrl.executor.close()
        mock_mouse = _MockMouseBackend()
        ctrl.executor = SystemExecutor(mouse_backend=mock_mouse)
        ctrl.set_os_control_enabled(True)
        ctrl.set_gesture_paused(False)
        ctrl.update_settings(speak_confirmations=False)

        clock = _FakeClock()
        ge = GestureEngine(model_path="__no_model__", clock_fn=clock)
        ge.set_screen_size(1920, 1080)

        bg_eng = BackgroundReplacementEngine(
            segment_fn=lambda img: np.where(
                np.indices(img.shape[:2])[1] > img.shape[1] // 3, 0.95, 0.0
            ).astype(np.float32)
        )
        bg_eng.set_image_background(str(bg_path))
        bg_eng.set_relight(True)

        af_eng = AutoFramingEngine(detect_fn=lambda _img: [FaceBox(0.32, 0.20, 0.24, 0.30, 0.96)])
        af_eng.set_enabled(True)
        af_eng.set_mode("single")

        vcam = OBSVirtualCamOutput()
        vcam.start(1280, 720, 30, require_driver=False, threaded=False)

        router = AudioOutputRouter(sample_rate=16000, enhancement_config=AudioEnhancementConfig())
        audio_chunk = (0.25 * np.sin(2.0 * np.pi * 260.0 * np.arange(1280) / 16000.0) * 32767.0).astype(np.int16)

        frame_720p = np.full((720, 1280, 3), 125, dtype=np.uint8)
        sampler = ProcessResourceSampler()
        sampler.sample()  # prime CPU delta

        samples: list[dict] = []
        t_start = time.perf_counter()
        last_sample_t = t_start
        frames_since_sample = 0
        total_frames = 0
        target_end = t_start + (minutes * 60.0) if accelerated_frames <= 0 else float("inf")

        def _record_sample(now: float) -> None:
            nonlocal last_sample_t, frames_since_sample
            elapsed_s = max(0.001, now - t_start)
            interval_s = max(0.001, now - last_sample_t)
            fps = frames_since_sample / interval_s
            m = sampler.sample()
            handles, gdi, usr = _get_win32_handle_and_gui_counts()
            row = {
                "elapsed_min": round(elapsed_s / 60.0, 3),
                "total_frames": total_frames,
                "fps": round(fps, 1),
                "rss_mb": round(m.rss_mb, 2),
                "cpu_pct": round(m.cpu_percent, 1),
                "threads": m.thread_count,
                "handles": handles,
                "gdi_objs": gdi,
                "user_objs": usr,
            }
            samples.append(row)
            print(
                f"[{row['elapsed_min']:6.2f}m] frames={row['total_frames']:7d} | "
                f"FPS={row['fps']:5.1f} | RSS={row['rss_mb']:6.1f} MB | CPU={row['cpu_pct']:5.1f}% | "
                f"thr={row['threads']:2d} | handles={row['handles']:4d} | GDI={row['gdi_objs']:3d} | USER={row['user_objs']:3d}",
                flush=True,
            )
            last_sample_t = now
            frames_since_sample = 0

        try:
            # Initial baseline sample after warm-up (30 frames)
            for w in range(30):
                clock.advance(1.0 / 30.0)
                r = ge.process_landmarks(make_hand(0.45 + 0.005 * (w % 10), 0.50, index_up=True))
                ctrl.execute_fast_hand_action(r)
                af_out, _ = af_eng.apply(frame_720p)
                bg_out, _ = bg_eng.apply(af_out)
                vcam.send(bg_out)
                router.route_chunk(audio_chunk)
            gc.collect()
            t_start = time.perf_counter()
            last_sample_t = t_start
            target_end = t_start + (minutes * 60.0) if accelerated_frames <= 0 else float("inf")
            _record_sample(t_start)

            while True:
                now = time.perf_counter()
                if accelerated_frames > 0:
                    if total_frames >= accelerated_frames:
                        break
                else:
                    if now >= target_end:
                        break

                clock.advance(1.0 / 30.0)
                hx = 0.42 + 0.16 * (0.5 + 0.5 * np.sin(total_frames * 0.05))
                hy = 0.48 + 0.08 * np.cos(total_frames * 0.04)
                r = ge.process_landmarks(make_hand(hx, hy, index_up=True))
                ctrl.execute_fast_hand_action(r)

                # In accelerated mode run lightweight background + virtual cam cadence matching 30 FPS load
                if accelerated_frames > 0:
                    # Run full 720p BG+AF+VCam every 10th iteration to complete 108,000 hand+audio frames in ~2-3 min
                    if total_frames % 10 == 0:
                        af_out, _ = af_eng.apply(frame_720p)
                        bg_out, _ = bg_eng.apply(af_out)
                        vcam.send(bg_out)
                else:
                    af_out, _ = af_eng.apply(frame_720p)
                    bg_out, _ = bg_eng.apply(af_out)
                    vcam.send(bg_out)

                router.route_chunk(audio_chunk)
                if total_frames % 30 == 0:
                    app.processEvents()

                total_frames += 1
                frames_since_sample += 1

                now2 = time.perf_counter()
                if (now2 - last_sample_t) >= sample_every:
                    _record_sample(now2)

            _record_sample(time.perf_counter())
        finally:
            vcam.stop()
            router.close()
            bg_eng.close()
            af_eng.close()
            ge.close()
            ctrl.shutdown()

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(samples[0].keys()))
            writer.writeheader()
            writer.writerows(samples)

    # Trend analysis (skip sample 0 warm-up point if >= 3 samples)
    body = samples[1:] if len(samples) >= 3 else samples
    xs = [s["elapsed_min"] for s in body]
    rss_slope = _linear_slope(xs, [s["rss_mb"] for s in body])
    hdl_slope = _linear_slope(xs, [float(s["handles"]) for s in body])
    thr_delta = body[-1]["threads"] - body[0]["threads"]
    rss_delta = body[-1]["rss_mb"] - body[0]["rss_mb"]
    hdl_delta = body[-1]["handles"] - body[0]["handles"]
    avg_fps = sum(s["fps"] for s in body) / max(1, len(body))

    print("\n=== ENDURANCE SUMMARY ===")
    print(f"Duration: {samples[-1]['elapsed_min']:.2f} min | Total cycles: {total_frames} | Avg FPS: {avg_fps:.1f}")
    print(f"RSS Memory: start={body[0]['rss_mb']:.1f} MB -> end={body[-1]['rss_mb']:.1f} MB (delta={rss_delta:+.2f} MB, slope={rss_slope:+.3f} MB/min)")
    print(f"Threads:    start={body[0]['threads']} -> end={body[-1]['threads']} (delta={thr_delta:+d})")
    print(f"Handles:    start={body[0]['handles']} -> end={body[-1]['handles']} (delta={hdl_delta:+d}, slope={hdl_slope:+.2f}/min)")

    steady_leak = (rss_delta > 40.0 and rss_slope > 1.5) or (hdl_delta > 80 and hdl_slope > 2.0) or (thr_delta > 2)
    print(f"Steady resource increase detected: {steady_leak}")
    return 1 if steady_leak else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="GestureVoice Long-Run Endurance Soak Test")
    parser.add_argument("--minutes", type=float, default=60.0, help="Wall-clock soak duration in minutes")
    parser.add_argument("--sample-every", type=float, default=30.0, help="Sampling interval in seconds")
    parser.add_argument("--accelerated-frames", type=int, default=0, help="Run N cycles at max speed (e.g. 108000 = 60m @ 30fps)")
    parser.add_argument("--csv", type=str, default="", help="Optional CSV output file")
    args = parser.parse_args()
    return run_soak(
        minutes=args.minutes,
        sample_every=args.sample_every,
        accelerated_frames=args.accelerated_frames,
        csv_path=Path(args.csv) if args.csv else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
