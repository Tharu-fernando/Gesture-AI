"""TDD regression tests for GestureVoice Health, Safety, Shutdown, Recovery & Privacy.

Uses mocked mouse/keyboard/camera/microphone/subprocesses — NEVER moves the real mouse
or opens real hardware/network during tests.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from gesturevoice.services.app_runtime import _PrivacyRedactFilter, setup_rotating_logging
from gesturevoice.services.camera_worker import CameraWorker
from gesturevoice.services.gesture_engine import HandTrackingResult
from gesturevoice.services.speech_output import SpeechOutput
from gesturevoice.services.system_executor import SystemExecutor, _CursorGlide
from gesturevoice.services.voice_worker import VoiceWorker
from gesturevoice.state import AppController

_APP = QApplication.instance() or QApplication([])


class _MockInputBackend:
    """Safe mocked mouse + keyboard backend for tests (never touches real Windows input)."""

    def __init__(self) -> None:
        self.x = 500
        self.y = 400
        self.left_is_down = False
        self.clicks = 0
        self.released_modifiers: list[str] = []

    def virtual_screen_rect(self) -> tuple[int, int, int, int]:
        return (0, 0, 1920, 1080)

    def get_cursor_pos(self) -> tuple[int, int]:
        return (self.x, self.y)

    def set_cursor_pos(self, x: int, y: int, drag: bool = False) -> None:
        self.x, self.y = int(x), int(y)

    def left_click(self) -> None:
        self.clicks += 1

    def double_click(self) -> None:
        self.clicks += 2

    def right_click(self) -> None:
        self.clicks += 1

    def left_down(self) -> None:
        self.left_is_down = True

    def left_up(self) -> None:
        self.left_is_down = False

    def scroll(self, units: int) -> None:
        pass

    def hscroll(self, units: int) -> None:
        pass

    def release_modifier_keys(self) -> list[str]:
        keys = ["ctrl", "alt", "shift", "win"]
        self.released_modifiers.extend(keys)
        return keys


class TestCriticalAndHighHealthFixes(unittest.TestCase):
    """Tests written BEFORE fixes to prove each confirmed problem and verify its fix."""

    def test_01_critical_stop_halts_gestures_AND_voice_and_releases_all_inputs(self) -> None:
        """Critical #1: Stop pauses BOTH gestures & voice, releases mouse + modifier keys, and cancels timers."""
        mock_io = _MockInputBackend()
        ctrl = AppController()
        ctrl.executor = SystemExecutor(mouse_backend=mock_io)
        ctrl.speech.speak = lambda _t: True
        try:
            ctrl.set_os_control_enabled(True)
            ctrl.set_gesture_enabled(True)
            ctrl.set_gesture_paused(False, source="Test")
            ctrl.set_voice_enabled(True)

            # Simulate active drag
            ctrl.executor.mouse_down_left()
            self.assertTrue(ctrl.executor.dragging)
            self.assertTrue(mock_io.left_is_down)

            # Trigger Emergency Stop
            ctrl.stop_all_operations()

            self.assertTrue(ctrl.gesture_paused, "Stop must pause gestures")
            self.assertFalse(ctrl.voice_enabled, "Stop must pause/mute voice until user resumes")
            self.assertFalse(ctrl.executor.dragging, "Stop must release held mouse button")
            self.assertFalse(mock_io.left_is_down, "Mock mouse left button must be up after Stop")
            self.assertTrue(
                {"ctrl", "alt", "shift", "win"}.issubset(set(mock_io.released_modifiers)),
                f"Stop must release modifier keys, got: {mock_io.released_modifiers}",
            )

            # Voice commands must stay blocked until user explicitly resumes voice
            called = []
            ctrl.executor.take_screenshot = lambda: (called.append("shot"), "mock shot")[1]
            ctrl.trigger_voice_command("Take a screenshot", 0.96, source_backend="Offline (Vosk)")
            self.assertEqual(called, [], "Voice command fired while stopped!")

            # Resume voice -> works again
            ctrl.set_voice_enabled(True)
            ctrl.trigger_voice_command("Take a screenshot", 0.96, source_backend="Offline (Vosk)")
            self.assertEqual(called, ["shot"])
        finally:
            ctrl.shutdown()

    def test_02_critical_speech_helper_timeout_kills_hung_process_and_recovers(self) -> None:
        """Critical #2: Hung PowerShell TTS helper times out cleanly, closes pipes, kills process, and restarts safely."""
        unblock = threading.Event()

        class _FakePipe:
            def __init__(self, blocking_read: bool = False, line: str = "READY\n") -> None:
                self.closed = False
                self._blocking = blocking_read
                self._line = line

            def readline(self) -> str:
                if self._blocking:
                    unblock.wait(timeout=5.0)
                    return ""
                return self._line

            def write(self, _s: str) -> int:
                return len(_s)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                self.closed = True
                unblock.set()

        class _FakeProc:
            def __init__(self, hung: bool) -> None:
                self.stdin = _FakePipe()
                self.stdout = _FakePipe(blocking_read=hung, line="READY\n")
                self.killed = False
                self._rc: int | None = None

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                if self._rc is None:
                    self._rc = 0
                return self._rc

            def kill(self) -> None:
                self.killed = True
                self._rc = -9
                unblock.set()

        hung_proc = _FakeProc(hung=True)
        good_proc = _FakeProc(hung=False)
        procs = [hung_proc, good_proc]

        tts = SpeechOutput(startup_timeout_s=0.25)
        try:
            with mock.patch("gesturevoice.services.speech_output.subprocess.Popen", side_effect=procs):
                t0 = time.perf_counter()
                ok1 = tts._ensure_started()
                dt = time.perf_counter() - t0
                self.assertFalse(ok1, "Hung helper must fail cleanly instead of returning True")
                self.assertLess(dt, 1.0, f"Hung helper blocked too long: {dt:.2f}s")
                self.assertTrue(hung_proc.killed, "Hung helper process must be killed")
                self.assertTrue(hung_proc.stdin.closed and hung_proc.stdout.closed, "Pipes must be closed")

                # Next attempt recovers cleanly with a healthy helper
                ok2 = tts._ensure_started()
                self.assertTrue(ok2, "TTS helper must recover on restart")
                tts.close()
                self.assertTrue(good_proc.stdin.closed and good_proc.stdout.closed, "Close must close pipes")
        finally:
            unblock.set()
            tts.close()

    def test_03_high_cursor_glide_stops_cleanly_on_shutdown(self) -> None:
        """High #3: _CursorGlide thread terminates cleanly when SystemExecutor.close() is called."""
        glide = _CursorGlide()
        try:
            self.assertTrue(glide._thread.is_alive())
            t0 = time.perf_counter()
            glide.close()
            dt = time.perf_counter() - t0
            self.assertFalse(glide._thread.is_alive(), "_CursorGlide thread leaked after close()")
            self.assertLess(dt, 0.5, f"_CursorGlide close too slow: {dt:.2f}s")
        finally:
            if hasattr(glide, "close"):
                glide.close()

    def test_04_high_duplicate_voice_command_runs_only_once(self) -> None:
        """High #5: Identical mic voice command emitted twice within 1.2s executes ONCE; Stop always runs."""
        mock_io = _MockInputBackend()
        ctrl = AppController()
        ctrl.executor = SystemExecutor(mouse_backend=mock_io)
        ctrl.speech.speak = lambda _t: True
        shots: list[str] = []
        ctrl.executor.take_screenshot = lambda: (shots.append("shot"), "Saved screenshot")[1]
        try:
            ctrl.set_os_control_enabled(True)
            ctrl.set_voice_enabled(True)
            ctrl.trigger_voice_command("Take a screenshot", 0.95, source_backend="Offline (Vosk)")
            ctrl.trigger_voice_command("Take a screenshot", 0.95, source_backend="Offline (Vosk)")
            self.assertEqual(len(shots), 1, f"Duplicate voice command ran {len(shots)} times!")
        finally:
            ctrl.shutdown()

    def test_05_high_fusion_priority_and_fault_isolation(self) -> None:
        """High #6: Voice Priority blocks UI-path gestures too; Gesture Priority auto-clears when idle; faults stay isolated."""
        mock_io = _MockInputBackend()
        ctrl = AppController()
        ctrl.executor = SystemExecutor(mouse_backend=mock_io)
        ctrl.speech.speak = lambda _t: True
        try:
            ctrl.set_os_control_enabled(True)
            ctrl.set_gesture_enabled(True)
            ctrl.set_gesture_paused(False, source="Test")

            # A. Voice Priority must block UI-path hand click while speaking
            ctrl.settings.fusion_mode = "Voice Priority"
            ctrl.set_speech_active(True)
            click_res = HandTrackingResult(
                hand_present=True,
                gesture_id="g_pinch_click",
                gesture_label="Pinch Click",
                confidence=0.95,
                discrete_trigger=True,
            )
            ctrl.handle_hand_tracking(click_res)
            self.assertEqual(mock_io.clicks, 0, "Voice Priority failed to block UI-path click during speech!")
            ctrl.set_speech_active(False)

            # B. Gesture Priority must NOT stay permanently stuck busy after hand stops moving
            ctrl.settings.fusion_mode = "Gesture Priority"
            move_res = HandTrackingResult(
                hand_present=True,
                gesture_id="g_index_move",
                gesture_label="Index Finger",
                confidence=0.95,
                cursor_delta_px=(10.0, 0.0),
            )
            ctrl.handle_hand_tracking(move_res)
            # Simulate 0.6s passing with no active gesture -> voice must work!
            if hasattr(ctrl, "_gesture_busy_until"):
                ctrl._gesture_busy_until = time.perf_counter() - 0.1
            shots: list[str] = []
            ctrl.executor.take_screenshot = lambda: (shots.append("shot"), "Saved")[1]
            ctrl.trigger_voice_command("Take a screenshot", 0.95, source_backend="Offline (Vosk)")
            self.assertEqual(len(shots), 1, "Gesture Priority permanently blocked voice after gesture went idle!")

            # C. Fault isolation: a broken voice command does NOT disable hand gestures
            ctrl.settings.fusion_mode = "Simultaneous (Camera + Voice)"
            ctrl.executor.open_chrome = mock.Mock(side_effect=RuntimeError("Simulated voice crash"))
            ctrl.trigger_voice_command("Open Chrome", 0.95, source_backend="Offline (Vosk)")
            ctrl.handle_hand_tracking(click_res)
            self.assertEqual(mock_io.clicks, 1, "Voice error disrupted hand gesture execution!")
        finally:
            ctrl.shutdown()

    def test_06_high_sleep_wake_clock_jump_triggers_recovery(self) -> None:
        """High #7: CameraWorker & VoiceWorker detect sleep/wake wall-clock jumps cleanly."""
        self.assertTrue(
            CameraWorker._detect_sleep_wake_jump(100.0, 108.5),
            "CameraWorker must detect >5s sleep/wake jump",
        )
        self.assertFalse(CameraWorker._detect_sleep_wake_jump(100.0, 100.05))
        self.assertTrue(
            VoiceWorker._detect_sleep_wake_jump(100.0, 108.5),
            "VoiceWorker must detect >5s sleep/wake jump",
        )
        self.assertFalse(VoiceWorker._detect_sleep_wake_jump(100.0, 100.25))

    def test_07_medium_privacy_log_redaction_never_leaks_speech_typed_or_keys(self) -> None:
        """Medium #9: Rotating log filter scrubs API keys, speech transcripts, typed text, and user paths."""
        flt = _PrivacyRedactFilter()
        rec = logging.LogRecord(
            name="test",
            level=logging.WARNING,
            pathname="x.py",
            lineno=1,
            msg='Error with sk-ant-secret1234567890 transcript="open secret bank" typed="my password" in C:\\Users\\Alice\\Desktop',
            args=(),
            exc_info=None,
        )
        flt.filter(rec)
        final_msg = rec.getMessage()
        self.assertNotIn("sk-ant-secret1234567890", final_msg)
        self.assertNotIn("open secret bank", final_msg)
        self.assertNotIn("my password", final_msg)
        self.assertNotIn("Alice", final_msg)

    def test_08_system_health_screen_real_metrics_safe_check_and_pii_free_export(self) -> None:
        """Step 3: System Health view shows real measured values, Run Check never moves mouse, Export has no PII."""
        from gesturevoice.services.health_monitor import (
            ProcessResourceSampler,
            RecentProblemStore,
            format_sanitized_export_report,
            run_safe_self_check,
        )
        from gesturevoice.ui.views.health_view import SystemHealthView

        mock_io = _MockInputBackend()
        ctrl = AppController()
        ctrl.executor = SystemExecutor(mouse_backend=mock_io)
        store = RecentProblemStore(maxlen=10)
        try:
            # Record a real warning containing sensitive data to prove sanitization in both UI & export
            rec = logging.LogRecord(
                name="gesturevoice.services.camera_worker",
                level=logging.WARNING,
                pathname="camera_worker.py",
                lineno=1,
                msg=r'Camera #0 error sk-ant-topsecret123456 transcript="private words" C:\Users\BobPrivate\vid.mp4',
                args=(),
                exc_info=None,
            )
            store.emit(rec)

            sampler = ProcessResourceSampler()
            snap = run_safe_self_check(
                ctrl,
                sampler,
                probe_camera_fn=lambda _i: True,
                probe_mic_fn=lambda: True,
                problem_store=store,
            )
            # All 5 required components present with exact expected startup states (not vacuous all-5 check)
            comp_names = [c.name for c in snap.components]
            self.assertEqual(comp_names, ["Camera", "Microphone", "Hand Tracking", "Voice", "Virtual Camera"])
            by_name = {c.name: c.level for c in snap.components}
            self.assertEqual(
                by_name,
                {
                    "Camera": "Starting",
                    "Microphone": "Starting",
                    "Hand Tracking": "Starting",
                    "Voice": "Starting",
                    "Virtual Camera": "Off",
                },
            )

            # Once camera, mic, and MediaPipe report live, levels must transition strictly to OK
            ctrl.update_camera_status("Camera #0 Live (MSMF • MediaPipe 21-pt AI)", True)
            ctrl.update_hand_tracker_status("MediaPipe 21-pt AI", False, "")
            ctrl.update_voice_status("Hold Ctrl+Alt+Space to speak", True)
            snap_live = run_safe_self_check(
                ctrl,
                sampler,
                probe_camera_fn=lambda _i: True,
                probe_mic_fn=lambda: True,
                problem_store=store,
            )
            by_name_live = {c.name: c.level for c in snap_live.components}
            self.assertEqual(
                by_name_live,
                {
                    "Camera": "OK",
                    "Microphone": "OK",
                    "Hand Tracking": "OK",
                    "Voice": "OK",
                    "Virtual Camera": "Off",
                },
            )

            # Real measured RAM & threads (never hardcoded zero/fake)
            self.assertGreater(snap.metrics.rss_mb, 10.0)
            self.assertGreaterEqual(snap.metrics.thread_count, 1)

            # Safe check NEVER moved the mouse or clicked!
            self.assertEqual((mock_io.x, mock_io.y), (500, 400))
            self.assertEqual(mock_io.clicks, 0)

            # Export report contains real metrics and ZERO personal data / secrets / transcripts
            report = format_sanitized_export_report(snap)
            self.assertIn("GestureVoice System Health Report", report)
            self.assertIn("How to fix:", report)
            self.assertNotIn("sk-ant-topsecret123456", report)
            self.assertNotIn("private words", report)
            self.assertNotIn("BobPrivate", report)

            # UI widget instantiates & runs health check cleanly
            view = SystemHealthView(ctrl)
            view._problem_store = store
            snap_ui = view.run_health_check()
            self.assertEqual(len(snap_ui.components), 5)
            self.assertIn("MB", view._metric_labels["ram"].text())
            view.close()
        finally:
            ctrl.shutdown()

    def test_09_app_close_completes_under_3_seconds_with_no_leaked_cursor_thread(self) -> None:
        """High #4: AppController + workers shut down well under 3 seconds and stop their CursorGlide thread."""
        ctrl = AppController()
        glide = ctrl.executor._glide
        if glide is not None:
            self.assertTrue(glide._thread.is_alive())
        t0 = time.perf_counter()
        ctrl.shutdown()
        dt = time.perf_counter() - t0
        self.assertLess(dt, 3.0, f"Shutdown took {dt:.2f}s (> 3.0s limit)")
        if glide is not None:
            self.assertFalse(glide._thread.is_alive(), "CursorGlide thread leaked after AppController.shutdown()")


if __name__ == "__main__":
    unittest.main(verbosity=2)
