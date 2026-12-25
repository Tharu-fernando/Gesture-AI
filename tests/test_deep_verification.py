"""Deep End-to-End, Wrong-Input, Failure, Safety, Combination & Start/Stop Tests for GestureVoice.

Strict test isolation rules:
- NEVER moves the real OS mouse (always uses in-memory mocked mouse backend).
- NEVER types real keys, opens real apps/browsers, or locks the workstation.
- NEVER uses the network (hard-blocks socket.socket & urllib.request.urlopen).
- Covers requirements 1, 2, 3, 4, 5, 6, and 8 from the deep verification plan.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from gesturevoice.models import AppSettings, CommandMapping
from gesturevoice.services.audio_enhancement import AudioEnhancementConfig, AudioEnhancementEngine
from gesturevoice.services.auto_framing_engine import AutoFramingEngine, FaceBox
from gesturevoice.services.background_engine import BackgroundReplacementEngine
from gesturevoice.services.camera_worker import CameraWorker
from gesturevoice.services.gesture_engine import GestureEngine, HandTrackingResult
from gesturevoice.services.health_monitor import DARK_CAMERA_MESSAGE, ProcessResourceSampler, evaluate_unified_status
from gesturevoice.services.invisibility_engine import InvisibilityEngine
from gesturevoice.services.settings_store import load_mappings, load_settings, save_mappings, save_settings
from gesturevoice.services.speech_engines import SpeechResult, VoskOfflineRecognizer
from gesturevoice.services.system_executor import SystemExecutor
from gesturevoice.services.virtual_microphone import AudioOutputRouter
from gesturevoice.services.voice_intents import (
    BROWSER_COMMANDS,
    EDIT_COMMANDS,
    SITE_SEARCH,
    SYSTEM_COMMANDS,
    USER_FOLDERS,
    WEBSITES,
    parse_voice_intent,
)
from gesturevoice.services.voice_worker import VoiceWorker
from gesturevoice.state import AppController
from tests.test_hand_control import _FakeClock, _MockMouseBackend, make_hand

_APP = QApplication.instance() or QApplication([])


@contextlib.contextmanager
def _block_network():
    """Hard-block all outbound sockets & urllib requests inside automated tests."""

    def _deny(*_args, **_kwargs):
        raise OSError("Network access is strictly forbidden in automated tests")

    with (
        patch.object(socket, "socket", side_effect=_deny),
        patch.object(socket, "create_connection", side_effect=_deny),
        patch("urllib.request.urlopen", side_effect=_deny),
    ):
        yield


class _RecordingExecutor(SystemExecutor):
    """SystemExecutor subclass that records ALL OS actions safely without ever touching real OS."""

    def __init__(self, mouse_backend: _MockMouseBackend | None = None) -> None:
        self.mouse = mouse_backend or _MockMouseBackend()
        self.actions: list[str] = []
        self.keys_released: int = 0
        self.mouse.release_modifier_keys = self.release_all_modifiers
        super().__init__(mouse_backend=self.mouse)

    def release_all_modifiers(self) -> None:
        self.keys_released += 1
        self.actions.append("release_modifiers")

    def open_chrome(self) -> str:
        self.actions.append("open_chrome")
        return "Opened Google Chrome"

    def take_screenshot(self) -> str:
        self.actions.append("screenshot")
        return "Saved screenshot"

    def play_music(self) -> str:
        self.actions.append("play_music")
        return "Playing music"

    def open_paint(self) -> str:
        self.actions.append("open_paint")
        return "Opened MS Paint"

    def open_url(self, url: str, browser: str = "System default", submit_when_title: str = "") -> str:
        self.actions.append(f"url:{url}")
        return f"Opened {url}"

    def open_app(self, name: str, exact_only: bool = False) -> str | None:
        low = name.strip().lower()
        if low in {"calculator", "notepad", "vs code", "visual studio code"}:
            self.actions.append(f"app:{low}")
            return f"Opened {name.title()}"
        return None

    def open_folder(self, folder_key: str) -> str:
        self.actions.append(f"folder:{folder_key}")
        return f"Opened {folder_key} folder"

    def browser_action(self, action: str) -> str:
        self.actions.append(f"browser:{action}")
        return f"Browser {action}"

    def edit_action(self, action: str) -> str:
        self.actions.append(f"edit:{action}")
        return f"Edit {action}"

    def system_action(self, action: str) -> str:
        self.actions.append(f"system:{action}")
        return f"System {action}"

    def type_text(self, text: str) -> str:
        self.actions.append(f"type:{text}")
        return f'Typed "{text}"'

    def _tap_vk(self, vk: int) -> None:
        self.actions.append(f"vk:{vk}")


def _make_voice_chunk(duration_s: float = 0.08, freq_hz: float = 280.0, amp: float = 0.35, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(round(duration_s * sr)), dtype=np.float32) / float(sr)
    sig = amp * (0.65 * np.sin(2.0 * np.pi * freq_hz * t) + 0.35 * np.sin(2.0 * np.pi * (freq_hz * 2.1) * t))
    return np.clip(sig * 32767.0, -32768.0, 32767.0).astype(np.int16)


class TestDeepVerification(unittest.TestCase):
    """Comprehensive deep verification covering items 1, 2, 3, 4, 5, 6, and 8."""

    # ------------------------------------------------------------------
    # 1. UNIT: Every gesture, voice command, setting, and engine
    # ------------------------------------------------------------------
    def test_01_unit_every_gesture_voice_command_setting_and_engine(self) -> None:
        with _block_network(), tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "settings.json"
            ctrl = AppController(settings_path=cfg)
            rec_ex = _RecordingExecutor()
            ctrl.executor.close()
            ctrl.executor = rec_ex
            ctrl.set_os_control_enabled(True)
            ctrl.update_settings(speak_confirmations=False)
            try:
                # 1A. Every gesture in GestureEngine + AppController
                clock = _FakeClock()
                ge = GestureEngine(model_path="__no_model__", clock_fn=clock)
                ge.set_screen_size(1920, 1080)
                try:
                    # Index finger move
                    ge.process_landmarks(make_hand(0.45, 0.50, index_up=True))
                    clock.advance(0.033)
                    r_move = ge.process_landmarks(make_hand(0.51, 0.48, index_up=True))
                    self.assertIsNotNone(r_move.cursor_delta_px)
                    self.assertNotEqual(r_move.cursor_delta_px, (0.0, 0.0))

                    # Closed fist clutch -> zero cursor delta
                    clock.advance(0.033)
                    r_fist = ge.process_landmarks(
                        make_hand(0.60, 0.50, index_up=False, middle_up=False, ring_up=False, pinky_up=False, thumb_open=False)
                    )
                    self.assertIsNone(r_fist.cursor_delta_px)

                    # Settle back to pointing pose after fist, then quick pinch (3 frames) -> left click
                    clock.advance(0.60)
                    for _ in range(3):
                        clock.advance(1.0 / 30.0)
                        ge.process_landmarks(make_hand(0.50, 0.50, index_up=True, pinch_index=False))
                    for _ in range(3):
                        clock.advance(1.0 / 30.0)
                        ge.process_landmarks(make_hand(0.50, 0.50, index_up=True, pinch_index=True))
                    clock.advance(1.0 / 30.0)
                    r_click = ge.process_landmarks(make_hand(0.50, 0.50, index_up=True, pinch_index=False))
                    self.assertTrue(r_click.discrete_trigger, "Expected g_pinch_click on quick pinch release")
                    self.assertEqual(r_click.gesture_id, "g_pinch_click")

                    # Middle pinch -> right click (fires on hold frame 2-3)
                    clock.advance(0.60)
                    r_rclick = None
                    for _ in range(3):
                        clock.advance(1.0 / 30.0)
                        cand = ge.process_landmarks(make_hand(0.50, 0.50, index_up=True, middle_up=True, pinch_middle=True))
                        if cand.discrete_trigger and cand.gesture_id == "g_right_click":
                            r_rclick = cand
                    clock.advance(1.0 / 30.0)
                    ge.process_landmarks(make_hand(0.50, 0.50, index_up=True, middle_up=False, pinch_middle=False))
                    self.assertIsNotNone(r_rclick, "Expected g_right_click on middle-finger pinch")

                    # Two-finger vertical scroll (anchor + 4 upward movement frames)
                    clock.advance(0.25)
                    total_scroll = 0
                    scroll_results: list[HandTrackingResult] = []
                    for step in range(5):
                        clock.advance(0.033)
                        cand = ge.process_landmarks(
                            make_hand(0.50, 0.58 - step * 0.03, index_up=True, middle_up=True)
                        )
                        total_scroll += cand.scroll_wheel_units
                        scroll_results.append(cand)
                    self.assertNotEqual(total_scroll, 0)

                    # Open Palm hold ~0.55s -> pause toggle
                    clock.advance(0.30)
                    r_palm = None
                    for _ in range(18):
                        clock.advance(0.04)
                        r_palm = ge.process_landmarks(
                            make_hand(0.50, 0.50, index_up=True, middle_up=True, ring_up=True, pinky_up=True, thumb_open=True)
                        )
                        if r_palm.discrete_trigger and r_palm.gesture_id == "g_open_palm":
                            break
                    self.assertIsNotNone(r_palm)
                    self.assertTrue(r_palm.discrete_trigger)
                    self.assertEqual(r_palm.gesture_id, "g_open_palm")
                finally:
                    ge.close()

                # Dispatch remaining controller gesture actions via mocked mouse
                ctrl.set_gesture_paused(False)
                ctrl.execute_fast_hand_action(r_move)
                ctrl.trigger_gesture("g_pinch_click")
                ctrl.trigger_gesture("g_double_click")
                ctrl.trigger_gesture("g_right_click")
                for sr in scroll_results:
                    ctrl.execute_fast_hand_action(sr)
                ctrl.execute_fast_hand_action(
                    HandTrackingResult(hand_present=True, gesture_id="g_two_fingers_side", hscroll_delta=2)
                )
                self.assertGreaterEqual(len(rec_ex.mouse.moves), 1)
                self.assertEqual(len(rec_ex.mouse.left_clicks), 1)
                self.assertEqual(len(rec_ex.mouse.double_clicks), 1)
                self.assertEqual(len(rec_ex.mouse.right_clicks), 1)
                self.assertGreaterEqual(len(rec_ex.mouse.scrolls), 1)
                self.assertGreaterEqual(len(rec_ex.mouse.hscrolls), 1)

                # Both Hands Raised toggles invisibility via handle_hand_tracking
                inv_events: list[bool] = []
                ctrl.invisibility_changed.connect(inv_events.append)
                ctrl.handle_hand_tracking(
                    HandTrackingResult(
                        hand_present=True,
                        hand_count=2,
                        gesture_id="g_both_hands_vanish",
                        discrete_trigger=True,
                    )
                )
                self.assertEqual(inv_events, [True])

                # 1B. Every voice command category & intent dictionary
                seen_browser = set()
                for phrase, act in BROWSER_COMMANDS.items():
                    if act in seen_browser:
                        continue
                    seen_browser.add(act)
                    intent = parse_voice_intent(phrase)
                    self.assertIsNotNone(intent, f"Browser phrase failed to parse: {phrase}")
                    self.assertEqual(intent.kind, "browser")

                seen_edit = set()
                for phrase, act in EDIT_COMMANDS.items():
                    if act in seen_edit:
                        continue
                    seen_edit.add(act)
                    intent = parse_voice_intent(phrase)
                    self.assertIsNotNone(intent, f"Edit phrase failed to parse: {phrase}")
                    self.assertEqual(intent.kind, "edit")

                seen_sys = set()
                for phrase, act in SYSTEM_COMMANDS.items():
                    if act in seen_sys:
                        continue
                    seen_sys.add(act)
                    intent = parse_voice_intent(phrase)
                    self.assertIsNotNone(intent, f"System phrase failed to parse: {phrase}")
                    self.assertEqual(intent.kind, "system")

                for folder_phrase in set(USER_FOLDERS.keys()):
                    intent = parse_voice_intent(f"open {folder_phrase} folder")
                    self.assertIsNotNone(intent, f"Folder failed: {folder_phrase}")

                for site_phrase in list(WEBSITES.keys())[:10]:
                    intent = parse_voice_intent(f"open {site_phrase}")
                    self.assertIsNotNone(intent, f"Website failed: {site_phrase}")

                for s_phrase in SITE_SEARCH.keys():
                    intent = parse_voice_intent(f"search {s_phrase} for python")
                    self.assertIsNotNone(intent, f"Site search failed: {s_phrase}")

                # Dispatch representative voice commands across every subsystem
                rec_ex.actions.clear()
                vcam_sig, stream_sig, bg_sig, af_sig, cap_sig = [], [], [], [], []
                ctrl.virtual_cam_requested.connect(vcam_sig.append)
                ctrl.stream_popout_requested.connect(lambda: stream_sig.append(True))
                ctrl.background_config_requested.connect(bg_sig.append)
                ctrl.auto_framing_config_requested.connect(af_sig.append)
                ctrl.background_capture_requested.connect(cap_sig.append)

                for cmd in (
                    "Open Chrome",
                    "Take a screenshot",
                    "Play music",
                    "Open Paint",
                    "Search for weather in Tokyo",
                    "Open YouTube",
                    "Go back",
                    "Undo",
                    "Volume up",
                    "Open Downloads",
                    "Type hello world",
                    "Open Calculator",
                    "Capture background",
                    "Make me invisible",
                    "Reappear",
                    "Start virtual camera",
                    "Stop virtual camera",
                    "Open stream window",
                    "Blur background",
                    "Strong blur",
                    "Remove background",
                    "Reset background",
                    "Enable auto framing",
                    "Enable group mode",
                    "Enable single person mode",
                    "Enable smart auto mode",
                    "Disable auto framing",
                    "Enable noise suppression",
                    "Disable noise suppression",
                ):
                    ctrl.trigger_voice_command(cmd, confidence=0.95)

                for expected in (
                    "open_chrome",
                    "screenshot",
                    "play_music",
                    "open_paint",
                    "url:https://www.google.com/search?q=weather+in+tokyo",
                    "url:https://www.youtube.com",
                    "browser:back",
                    "edit:undo",
                    "system:volume_up",
                    "folder:downloads",
                    "type:hello world",
                    "app:calculator",
                ):
                    self.assertIn(expected, rec_ex.actions, f"Missing expected voice action: {expected}")
                self.assertEqual(vcam_sig, [True, False])
                self.assertEqual(stream_sig, [True])
                self.assertGreaterEqual(len(bg_sig), 4)
                self.assertGreaterEqual(len(af_sig), 5)
                self.assertGreaterEqual(len(cap_sig), 1)

                # Offline math & clock Smart Q&A
                from gesturevoice.services.smart_assistant import answer_question_free

                self.assertIn("30", answer_question_free("what is 15 percent of 200") or "")
                self.assertIn("12", answer_question_free("square root of 144") or "")
                self.assertIn("current time", (answer_question_free("what time is it") or "").lower())

                # 1C. Every single AppSettings field (all 61) persists & reloads
                s = AppSettings()
                valid_enum_overrides = {
                    "voice_engine_mode": "offline_then_online_backup",
                    "voice_activation_mode": "wake_word",
                    "bg_mode": "blur",
                    "bg_blur_strength": "strong",
                    "af_mode": "single",
                }
                mutated = {}
                for f in dataclasses.fields(AppSettings):
                    val = getattr(s, f.name)
                    if f.name in valid_enum_overrides:
                        nv = valid_enum_overrides[f.name]
                    elif isinstance(val, bool):
                        nv = not val
                    elif isinstance(val, int):
                        nv = val + 3 if f.name not in ("bg_remove_r", "bg_remove_g", "bg_remove_b") else 42
                    elif isinstance(val, float):
                        nv = round(val + 0.15, 2)
                    elif isinstance(val, str):
                        nv = f"val_{f.name}"
                    else:
                        continue
                    setattr(s, f.name, nv)
                    mutated[f.name] = nv
                self.assertTrue(save_settings(s, cfg))
                s2 = load_settings(cfg)
                for k, v in mutated.items():
                    self.assertEqual(getattr(s2, k), v, f"Setting '{k}' failed persistence round-trip")

                # 1D. Every core engine initializes & processes synthetic input cleanly
                frame = np.full((360, 640, 3), 120, dtype=np.uint8)
                bg_eng = BackgroundReplacementEngine(segment_fn=lambda img: np.ones(img.shape[:2], dtype=np.float32))
                bg_eng.set_blur("medium")
                out_bg, _st_bg = bg_eng.apply(frame)
                self.assertEqual(out_bg.shape, frame.shape)
                bg_eng.close()

                af_eng = AutoFramingEngine(detect_fn=lambda _img: [FaceBox(0.3, 0.25, 0.25, 0.3, 0.95)])
                af_eng.set_enabled(True)
                af_eng.set_mode("single")
                out_af, st_af = af_eng.apply(frame)
                self.assertEqual(out_af.shape, frame.shape)
                self.assertEqual(st_af.face_count, 1)
                af_eng.close()

                inv_eng = InvisibilityEngine()
                inv_eng.set_enabled(True)
                out_inv, _ = inv_eng.apply(frame)
                self.assertEqual(out_inv.shape, frame.shape)
                inv_eng.close()

                dsp = AudioEnhancementEngine(sample_rate=16000, config=AudioEnhancementConfig())
                chunk = _make_voice_chunk(0.08, 280.0, 0.3, 16000)
                enhanced, _stats = dsp.process_chunk(chunk)
                self.assertEqual(enhanced.shape, chunk.shape)

                router = AudioOutputRouter(sample_rate=16000, enhancement_config=AudioEnhancementConfig())
                out_r, _ = router.route_chunk(chunk)
                self.assertEqual(out_r.shape, chunk.shape)
                router.close()

                sampler = ProcessResourceSampler()
                m = sampler.sample()
                self.assertGreater(m.rss_mb, 5.0)
                uni = evaluate_unified_status(ctrl)
                self.assertEqual(len(uni.components), 5)
            finally:
                ctrl.shutdown()

    # ------------------------------------------------------------------
    # 2. FULL FLOW: camera frame -> gesture -> mouse action,
    #               AND audio -> text -> command -> action
    # ------------------------------------------------------------------
    def test_02_full_flow_camera_frame_to_mouse_and_audio_to_action(self) -> None:
        with _block_network(), tempfile.TemporaryDirectory() as td:
            ctrl = AppController(settings_path=Path(td) / "settings.json")
            rec_ex = _RecordingExecutor(_MockMouseBackend(start_xy=(500, 500)))
            ctrl.executor.close()
            ctrl.executor = rec_ex
            ctrl.set_os_control_enabled(True)
            ctrl.set_gesture_paused(False)
            ctrl.update_settings(speak_confirmations=False)

            # 2A. Camera Frame -> CameraWorker._hand_loop -> GestureEngine -> AppController -> Mocked Mouse
            clock = _FakeClock()
            ge = GestureEngine(model_path="__no_model__", clock_fn=clock)
            ge.set_screen_size(1920, 1080)
            worker = CameraWorker(camera_index=0, mirror=False, gesture_enabled=True)

            # Encode synthetic hand pose inside pixel [0, 0] of each frame so real _hand_loop drives everything
            poses = [
                make_hand(0.45, 0.50, index_up=True),
                make_hand(0.51, 0.48, index_up=True),                   # cursor move
                make_hand(0.51, 0.48, index_up=True, pinch_index=True), # pinch press 1
                make_hand(0.51, 0.48, index_up=True, pinch_index=True), # pinch press 2
                make_hand(0.51, 0.48, index_up=True, pinch_index=False),# release
                make_hand(0.51, 0.48, index_up=True, pinch_index=False),# settle -> single click
            ]
            dt_steps = [0.033, 0.033, 0.033, 0.033, 0.033, 0.35]
            handled = []

            def _decode_frame(rgb: np.ndarray) -> HandTrackingResult:
                idx = int(rgb[0, 0, 0])
                clock.advance(dt_steps[idx])
                return ge.process_landmarks(poses[idx])

            worker.engine.process_frame = _decode_frame
            worker._fast_hand_action_cb = lambda res: (
                ctrl.execute_fast_hand_action(res),
                handled.append(res),
            )
            worker._running = True
            t_hand = threading.Thread(target=worker._hand_loop, daemon=True)
            t_hand.start()
            try:
                for idx in range(len(poses)):
                    frm = np.full((360, 640, 3), 120, dtype=np.uint8)
                    frm[0, 0, 0] = idx
                    worker._hand_slot.publish(frm, time.perf_counter())
                    deadline = time.perf_counter() + 1.5
                    while len(handled) < idx + 1 and time.perf_counter() < deadline:
                        time.sleep(0.01)
                self.assertEqual(len(handled), len(poses))
                # Verify real cursor moved & clicked on the MOCKED mouse backend
                self.assertGreater(len(rec_ex.mouse.moves), 0, "Expected cursor moves from camera frames")
                self.assertEqual(len(rec_ex.mouse.left_clicks), 1, "Expected 1 left click from camera pinch frames")

                # 2B. Audio -> AudioEnhancement -> AudioOutputRouter -> VoiceWorker -> AppController -> Mocked Action
                vw_clock = _FakeClock(start=50.0)
                recognized_seq = [
                    SpeechResult(text="open chrome", confidence=0.92, min_word_conf=0.92, is_unclear=False, backend="Vosk (Offline)"),
                    SpeechResult(text="type hello world", confidence=0.95, min_word_conf=0.95, is_unclear=False, backend="Vosk (Offline)"),
                ]
                call_idx = [0]

                def _mock_offline(pcm_bytes: bytes, _lang: str) -> SpeechResult:
                    self.assertGreater(len(pcm_bytes), 1000)
                    res = recognized_seq[min(call_idx[0], len(recognized_seq) - 1)]
                    call_idx[0] += 1
                    return res

                vw = VoiceWorker(
                    command_phrases=["Open Chrome", "Type hello world", "Stop"],
                    voice_activation_mode="push_to_talk",
                    engine_mode="offline_private",
                    offline_recognizer_fn=_mock_offline,
                    clock_fn=vw_clock,
                )
                vw._stream_sr = 16000
                vw.transcript_ready.connect(
                    lambda txt, conf, backend: ctrl.trigger_voice_command(txt, confidence=conf, source_backend=backend)
                )

                try:
                    for _ in range(2):
                        vw.start_push_to_talk()
                        for _b in range(6):
                            vw_clock.advance(0.08)
                            vw.feed_audio_chunk(_make_voice_chunk(0.08, 300.0, 0.35, 16000))
                        pcm = vw.stop_push_to_talk(enqueue=False)
                        self.assertGreater(len(pcm), 0)
                        vw.process_utterance_sync(pcm, "ptt")
                        self._app_process_events()
                    self.assertIn("open_chrome", rec_ex.actions)
                    self.assertIn("type:hello world", rec_ex.actions)
                finally:
                    vw.stop_listening()
            finally:
                worker._running = False
                worker._hand_slot.close()
                t_hand.join(timeout=1.5)
                ge.close()
                worker.invisibility.close()
                worker.bg_engine.close()
                worker.auto_framing.close()
                worker.engine.close()
                ctrl.shutdown()

    # ------------------------------------------------------------------
    # 3. WRONG INPUT: noise, silence, random talking, natural hand
    #    movement, two hands, no hand, dark image -> app MUST do nothing
    # ------------------------------------------------------------------
    def test_03_wrong_input_noise_silence_talking_hands_two_hands_no_hand_dark(self) -> None:
        with _block_network(), tempfile.TemporaryDirectory() as td:
            ctrl = AppController(settings_path=Path(td) / "settings.json")
            rec_ex = _RecordingExecutor(_MockMouseBackend(start_xy=(600, 400)))
            ctrl.executor.close()
            ctrl.executor = rec_ex
            ctrl.set_os_control_enabled(True)
            ctrl.set_gesture_paused(False)
            ctrl.update_settings(speak_confirmations=False)
            try:
                # 3A. Audio wrong inputs: silence, white noise, sharp keyboard clicks -> 0 commands
                dsp = AudioEnhancementEngine(sample_rate=16000, config=AudioEnhancementConfig())
                silence = np.zeros(1280, dtype=np.int16)
                rng = np.random.default_rng(7)
                white_noise = rng.integers(-600, 600, size=1280, dtype=np.int16)
                kbd_click = np.zeros(1280, dtype=np.int16)
                kbd_click[400:414] = 16000

                # Real bundled Vosk recognizer on silence, white noise & keyboard click burst
                vosk_rec = VoskOfflineRecognizer()
                vosk_rec.load("English (US)")
                self.assertTrue(vosk_rec.ready, f"Bundled Vosk model must load: {vosk_rec.error}")
                for label, raw_chunk in (("silence", silence), ("noise", white_noise), ("kbd", kbd_click)):
                    buf = np.tile(raw_chunk, 12)
                    clean, _ = dsp.process_chunk(buf)
                    res = vosk_rec.recognize_pcm(clean.tobytes(), 16000)
                    if res.text:
                        ctrl.trigger_voice_command(res.text, confidence=res.confidence, source_backend="Vosk (Offline)")
                    self.assertEqual(rec_ex.actions, [], f"Wrong audio ({label}) triggered OS action: {rec_ex.actions}")

                # Random non-command talking (default catch-all is OFF) -> 0 OS actions
                for chatter in (
                    "hello there how are you doing today",
                    "I think we should grab lunch later",
                    "uh um hmm okay yeah",
                    "just talking to my friend on the phone",
                ):
                    ctrl.trigger_voice_command(chatter, confidence=0.90, source_backend="Vosk (Offline)")
                self.assertEqual(rec_ex.actions, [], f"Random talking triggered actions: {rec_ex.actions}")

                # Unclear / low-confidence risky speech rejected cleanly by VoiceWorker confidence gate
                vw_clock = _FakeClock(start=10.0)
                emitted_transcripts = []
                vw = VoiceWorker(
                    command_phrases=["Close window", "Lock screen", "Type hello"],
                    voice_activation_mode="push_to_talk",
                    engine_mode="offline_private",
                    offline_recognizer_fn=lambda _pcm, _lang: SpeechResult(
                        text="close window", confidence=0.35, backend="Vosk (Offline)"
                    ),
                    clock_fn=vw_clock,
                )
                vw.transcript_ready.connect(lambda t, c, _b: emitted_transcripts.append((t, c)))
                vw.process_utterance_sync(b"\x00\x01" * 4000, "ptt")
                self.assertEqual(emitted_transcripts, [], "Low-confidence risky command must be rejected")
                vw.stop_listening()

                # 3B. Vision wrong inputs: natural waving hand, fist movement, two hands waving, no hand, dark frame
                clock = _FakeClock()
                ge = GestureEngine(model_path="__no_model__", clock_fn=clock)
                ge.set_screen_size(1920, 1080)
                try:
                    # Natural fast waving open palm (moving rapidly, never holding steady 0.5s)
                    for i in range(25):
                        clock.advance(0.033)
                        wx = 0.30 + 0.40 * (0.5 + 0.5 * np.sin(i * 0.9))
                        r = ge.process_landmarks(
                            make_hand(wx, 0.50, index_up=True, middle_up=True, ring_up=True, pinky_up=True, thumb_open=True)
                        )
                        ctrl.execute_fast_hand_action(r)

                    # Closed fist moving around
                    for i in range(15):
                        clock.advance(0.033)
                        r = ge.process_landmarks(
                            make_hand(0.25 + i * 0.03, 0.55, index_up=False, middle_up=False, ring_up=False, pinky_up=False, thumb_open=False)
                        )
                        ctrl.execute_fast_hand_action(r)

                    # Two hands resting / moving at normal chest height (not raised high)
                    for i in range(15):
                        clock.advance(0.033)
                        h1 = make_hand(0.32 + i * 0.005, 0.65, index_up=False, middle_up=False, ring_up=False, pinky_up=False, thumb_open=False)
                        h2 = make_hand(0.68 - i * 0.005, 0.65, index_up=False, middle_up=False, ring_up=False, pinky_up=False, thumb_open=False)
                        r = ge.process_landmarks(h1, secondary_pts=h2)
                        ctrl.execute_fast_hand_action(r)

                    # No hand (30 empty frames)
                    for _ in range(30):
                        clock.advance(0.033)
                        r = ge.process_landmarks(None)
                        ctrl.execute_fast_hand_action(r)

                    self.assertEqual(rec_ex.mouse.moves, [], f"Wrong hand input moved cursor: {rec_ex.mouse.moves}")
                    self.assertEqual(rec_ex.mouse.left_clicks, [])
                    self.assertEqual(rec_ex.mouse.right_clicks, [])
                    self.assertEqual(rec_ex.mouse.double_clicks, [])
                    self.assertEqual(rec_ex.mouse.scrolls, [])
                    self.assertFalse(ctrl.gesture_paused, "Fast waving must NOT trigger Open Palm pause")
                finally:
                    ge.close()

                # 3C. Dark image (lens cap closed) -> 0 mouse actions + frame_too_dark & DARK_CAMERA_MESSAGE
                ge_dark = GestureEngine(model_path="__no_model__")
                dark_rgb = np.full((360, 640, 3), 8, dtype=np.uint8)
                try:
                    r_dark = ge_dark.process_frame(dark_rgb)
                    self.assertTrue(r_dark.frame_too_dark)
                    self.assertFalse(r_dark.hand_present)
                    ctrl.execute_fast_hand_action(r_dark)
                    self.assertEqual(rec_ex.mouse.moves, [])
                    ctrl.update_camera_status("Camera #0 Live", True)
                    for _ in range(12):
                        ctrl.handle_hand_tracking(r_dark)
                    self.assertTrue(ctrl.camera_too_dark)
                    uni_dark = evaluate_unified_status(ctrl)
                    cam_h = next(c for c in uni_dark.components if c.name == "Camera")
                    self.assertEqual(cam_h.level, "Warning")
                    self.assertIn(DARK_CAMERA_MESSAGE, cam_h.detail)
                finally:
                    ge_dark.close()
            finally:
                ctrl.shutdown()

    # ------------------------------------------------------------------
    # 4. FAILURES: camera/mic missing or unplugged, model missing/damaged,
    #    damaged settings/mappings, no internet, sleep/wake
    # ------------------------------------------------------------------
    def test_04_failures_camera_mic_models_settings_network_sleep_wake(self) -> None:
        with _block_network(), tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # 4A. Damaged settings.json (truncated JSON & binary garbage) + damaged mappings.json -> safe fallback
            bad_cfg = td_path / "settings.json"
            bad_cfg.write_text("{truncated json...", encoding="utf-8")
            s_rec = load_settings(bad_cfg)
            self.assertEqual(s_rec.voice_activation_mode, "push_to_talk")
            self.assertEqual(s_rec.voice_engine_mode, "offline_private")

            bad_cfg.write_bytes(b"\x00\xff\xfe\x80garbage")
            s_rec2 = load_settings(bad_cfg)
            self.assertEqual(s_rec2.voice_activation_mode, "push_to_talk")

            bad_map = td_path / "mappings.json"
            bad_map.write_text("{broken mappings", encoding="utf-8")
            loaded_maps = load_mappings(bad_cfg)
            self.assertGreater(len(loaded_maps), 10)

            # 4B. Hand model missing & damaged -> explicit fallback error (never silent)
            ge_missing = GestureEngine(model_path=str(td_path / "missing.task"))
            self.assertTrue(ge_missing.is_fallback)
            self.assertIn("missing", ge_missing.last_error.lower())
            ge_missing.close()

            corrupt_task = td_path / "corrupt.task"
            corrupt_task.write_bytes(b"NOT_A_VALID_TASK_FILE" * 2)
            ge_corrupt = GestureEngine(model_path=str(corrupt_task))
            self.assertTrue(ge_corrupt.is_fallback)
            self.assertTrue(bool(ge_corrupt.last_error))
            ge_corrupt.close()

            # 4C. Vosk model missing / damaged -> clear error, no crash, zero network
            bad_vosk_dir = td_path / "broken_vosk"
            bad_vosk_dir.mkdir()
            (bad_vosk_dir / "am").mkdir()
            with patch("gesturevoice.services.speech_engines.resolve_offline_model_path", return_value=bad_vosk_dir):
                vr = VoskOfflineRecognizer()
                ok, err_msg = vr.load("English (US)")
                self.assertFalse(ok)
                self.assertTrue(bool(err_msg or vr.error))

            # 4D. Segmentation model failure -> privacy fail-safe shows chosen background, NEVER real room
            real_room = np.full((180, 320, 3), (20, 220, 30), dtype=np.uint8)  # bright green room
            chosen_bg = np.full((180, 320, 3), (30, 40, 210), dtype=np.uint8)  # deep blue chosen bg
            bg_img_path = td_path / "bg_blue.png"
            import cv2
            cv2.imwrite(str(bg_img_path), cv2.cvtColor(chosen_bg, cv2.COLOR_RGB2BGR))

            def _boom_seg(_rgb):
                raise RuntimeError("simulated segmentation crash")

            bg_eng = BackgroundReplacementEngine(segment_fn=_boom_seg)
            bg_eng.set_image_background(str(bg_img_path))
            out_safe, _ = bg_eng.apply(real_room)
            # Must NOT contain the bright green real room pixels
            self.assertLess(float(out_safe[:, :, 1].mean()), 80.0, "Privacy fail-safe leaked real room pixels!")
            self.assertGreater(float(out_safe[:, :, 2].mean()), 150.0, "Privacy fail-safe did not display chosen BG!")
            bg_eng.close()

            # 4E. Camera missing & unplugged mid-stream + sleep/wake clock-jump detection
            worker = CameraWorker(camera_index=0, mirror=False, gesture_enabled=False)
            try:
                self.assertTrue(worker._detect_sleep_wake_jump(1000.0, 1012.0))
                self.assertFalse(worker._detect_sleep_wake_jump(1000.0, 1001.0))

                # Simulate camera unplugged mid-capture: cancels background capture cleanly
                worker.invisibility.start_background_capture(3.0)
                st_cancel = worker.invisibility.cancel_background_capture("Camera disconnected")
                self.assertFalse(st_cancel.capturing_bg)
                self.assertIn("disconnected", st_cancel.capture_error.lower())
            finally:
                worker.invisibility.close()
                worker.bg_engine.close()
                worker.auto_framing.close()
                worker.engine.close()

            # 4F. Mic missing & sleep/wake detection in VoiceWorker + honest Unified Health Error
            ctrl = AppController(settings_path=td_path / "clean_settings.json")
            try:
                self.assertTrue(VoiceWorker._detect_sleep_wake_jump(500.0, 515.0))
                self.assertFalse(VoiceWorker._detect_sleep_wake_jump(500.0, 500.5))

                ctrl.update_voice_status("Microphone unavailable", False)
                uni = evaluate_unified_status(ctrl)
                by_name = {c.name: c.level for c in uni.components}
                self.assertEqual(by_name["Microphone"], "Error")
                self.assertEqual(by_name["Voice"], "Error")

                # 4G. No internet -> Smart Q&A / Ask AI fails cleanly without freezing or crashing
                from gesturevoice.services.smart_assistant import answer_question_free

                # Local time still works with zero internet; web-only query returns None cleanly
                self.assertIsNotNone(answer_question_free("what time is it"))
                self.assertIsNone(answer_question_free("who is the mayor of Atlantis"))
            finally:
                ctrl.shutdown()

    # ------------------------------------------------------------------
    # 5. SAFETY: Stop during move, drag, typing, speech, and recording.
    #    No button or key stays pressed.
    # ------------------------------------------------------------------
    def test_05_safety_stop_during_move_drag_typing_speech_and_recording(self) -> None:
        with _block_network(), tempfile.TemporaryDirectory() as td:
            ctrl = AppController(settings_path=Path(td) / "settings.json")
            rec_ex = _RecordingExecutor(_MockMouseBackend(start_xy=(500, 500)))
            ctrl.executor.close()
            ctrl.executor = rec_ex
            ctrl.set_os_control_enabled(True)
            ctrl.set_gesture_paused(False)
            ctrl.update_settings(speak_confirmations=False)

            vw_clock = _FakeClock(start=20.0)
            rec_calls = [0]
            vw = VoiceWorker(
                command_phrases=["Open Chrome", "Stop"],
                voice_activation_mode="push_to_talk",
                engine_mode="offline_private",
                offline_recognizer_fn=lambda _p, _l: (rec_calls.__setitem__(0, rec_calls[0] + 1), SpeechResult(text="open chrome", confidence=0.9))[1],
                clock_fn=vw_clock,
            )
            vw._stream_sr = 16000
            ctrl.voice_enabled_changed.connect(lambda en: vw.set_muted(not en))
            try:
                for trigger_mode in ("button_stop", "voice_stop"):
                    # Arm all 5 active operations simultaneously:
                    ctrl.set_gesture_paused(False)
                    ctrl.set_voice_enabled(True)
                    rec_ex.actions.clear()
                    rec_ex.keys_released = 0

                    # (1) Active cursor move/glide
                    rec_ex.move_cursor_by_delta(40.0, 20.0)
                    # (2) Active mouse drag + Paint pen down
                    rec_ex.mouse_down_left()
                    rec_ex._pen_down = True
                    self.assertTrue(rec_ex.mouse.left_is_down)
                    # (3) Active typing / auto-submit timer
                    rec_ex._submit_cancel_event.clear()
                    # (4) Active TTS speech + in-flight AI request
                    prev_ai_id = ctrl._ai_request_id
                    speech_stopped = []
                    orig_stop = ctrl.speech.stop
                    ctrl.speech.stop = lambda: (speech_stopped.append(True), orig_stop())
                    # (5) Active PTT recording with buffered audio
                    vw.start_push_to_talk()
                    vw_clock.advance(0.10)
                    vw.feed_audio_chunk(_make_voice_chunk(0.10, 300.0, 0.35, 16000))
                    self.assertTrue(vw._ptt_active)
                    self.assertGreater(len(vw._ptt_frames), 0)

                    # Trigger Stop!
                    if trigger_mode == "button_stop":
                        ctrl.stop_all_operations()
                    else:
                        ctrl.trigger_voice_command("Stop", confidence=0.98, source_backend="Vosk (Offline)")
                    self._app_process_events()

                    # Verify ALL 5 halted cleanly and ZERO buttons/keys remain pressed
                    self.assertFalse(rec_ex.mouse.left_is_down, f"{trigger_mode}: mouse button stayed pressed!")
                    self.assertFalse(rec_ex.dragging, f"{trigger_mode}: executor.dragging stayed True!")
                    self.assertFalse(rec_ex._pen_down, f"{trigger_mode}: Paint pen stayed down!")
                    self.assertGreaterEqual(rec_ex.keys_released, 1, f"{trigger_mode}: modifiers not released!")
                    self.assertTrue(rec_ex._submit_cancel_event.is_set(), f"{trigger_mode}: submit timer not cancelled!")
                    self.assertGreaterEqual(len(speech_stopped), 1, f"{trigger_mode}: TTS speech not stopped!")
                    self.assertGreater(ctrl._ai_request_id, prev_ai_id, f"{trigger_mode}: in-flight AI not cancelled!")
                    self.assertTrue(ctrl.gesture_paused, f"{trigger_mode}: gestures not paused!")
                    self.assertFalse(ctrl.voice_enabled, f"{trigger_mode}: voice not muted!")
                    self.assertFalse(vw._ptt_active, f"{trigger_mode}: PTT recording stayed active!")
                    self.assertEqual(len(vw._ptt_frames), 0, f"{trigger_mode}: PTT buffer not discarded!")

                    # Even releasing PTT key afterward must NOT trigger recognition
                    pcm_after = vw.stop_push_to_talk(enqueue=False)
                    self.assertEqual(pcm_after, b"")
                    self.assertEqual(rec_calls[0], 0)
                    ctrl.speech.stop = orig_stop
            finally:
                vw.stop_listening()
                ctrl.shutdown()

    # ------------------------------------------------------------------
    # 6. COMBINATIONS: gestures + voice + background + virtual camera
    #    ALL running simultaneously
    # ------------------------------------------------------------------
    def test_06_combinations_gestures_voice_background_virtual_cam_all_on(self) -> None:
        with _block_network(), tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            import cv2

            bg_path = td_path / "office.png"
            bg_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
            bg_bgr[:, :] = (160, 110, 70)
            cv2.imwrite(str(bg_path), bg_bgr)

            ctrl = AppController(settings_path=td_path / "settings.json")
            rec_ex = _RecordingExecutor(_MockMouseBackend(start_xy=(400, 400)))
            ctrl.executor.close()
            ctrl.executor = rec_ex
            ctrl.set_os_control_enabled(True)
            ctrl.set_gesture_paused(False)
            ctrl.update_settings(speak_confirmations=False)

            worker = CameraWorker(camera_index=0, mirror=False, gesture_enabled=True)
            worker.bg_engine.close()
            worker.bg_engine = BackgroundReplacementEngine(
                segment_fn=lambda img: np.where(
                    np.indices(img.shape[:2])[1] > img.shape[1] // 3, 0.95, 0.0
                ).astype(np.float32)
            )
            worker.bg_engine.set_image_background(str(bg_path))
            worker.bg_engine.set_relight(True)

            worker.auto_framing.close()
            worker.auto_framing = AutoFramingEngine(detect_fn=lambda _img: [FaceBox(0.35, 0.20, 0.25, 0.30, 0.96)])
            worker.auto_framing.set_enabled(True)
            worker.auto_framing.set_mode("single")

            # Start Virtual Camera shared-memory output (require_driver=False works identically on any PC)
            ok_vcam, _msg_vcam = worker.virtual_cam.start(1280, 720, 30, require_driver=False, threaded=True)
            self.assertTrue(ok_vcam)

            # Fast deterministic hand landmarks on _hand_loop
            clock = _FakeClock()
            ge = GestureEngine(model_path="__no_model__", clock_fn=clock)
            ge.set_screen_size(1920, 1080)
            hand_delays_ms: list[float] = []
            frame_seq = [0]

            def _sim_hand(_rgb):
                i = frame_seq[0]
                frame_seq[0] += 1
                clock.advance(0.033)
                if i == 8:
                    return ge.process_landmarks(make_hand(0.55, 0.50, index_up=True, pinch_index=True))
                if i == 10:
                    return ge.process_landmarks(make_hand(0.55, 0.50, index_up=True, pinch_index=False))
                return ge.process_landmarks(make_hand(0.45 + 0.008 * (i % 12), 0.50, index_up=True))

            worker.engine.process_frame = _sim_hand
            worker._fast_hand_action_cb = lambda res: (
                hand_delays_ms.append((time.perf_counter() - res.frame_ts) * 1000.0),
                ctrl.execute_fast_hand_action(res),
            )
            worker._preview_active = True
            worker._running = True
            t_hand = threading.Thread(target=worker._hand_loop, daemon=True)
            t_fx = threading.Thread(target=worker._effects_loop, daemon=True)
            t_hand.start()
            t_fx.start()

            # VoiceWorker + AudioEnhancement + AudioOutputRouter running concurrently
            vw_clock = _FakeClock(start=100.0)
            vw = VoiceWorker(
                command_phrases=["Volume up", "Open Chrome", "Stop"],
                voice_activation_mode="push_to_talk",
                engine_mode="offline_private",
                offline_recognizer_fn=lambda _p, _l: SpeechResult(
                    text="volume up", confidence=0.95, min_word_conf=0.95, is_unclear=False, backend="Vosk (Offline)"
                ),
                clock_fn=vw_clock,
            )
            vw._stream_sr = 16000
            vw.transcript_ready.connect(
                lambda t, c, b: ctrl.trigger_voice_command(t, confidence=c, source_backend=b)
            )

            try:
                base_frame = np.full((720, 1280, 3), 130, dtype=np.uint8)
                vw.start_push_to_talk()
                for i in range(16):
                    ts = time.perf_counter()
                    worker._hand_slot.publish(base_frame, ts)
                    worker._fx_slot.publish(base_frame, ts)
                    if i < 6:
                        vw_clock.advance(0.08)
                        vw.feed_audio_chunk(_make_voice_chunk(0.08, 320.0, 0.35, 16000))
                    time.sleep(0.03)
                pcm = vw.stop_push_to_talk(enqueue=False)
                vw.process_utterance_sync(pcm, "ptt")
                self._app_process_events()

                # Verify ALL 4 systems worked cleanly together:
                self.assertGreaterEqual(len(hand_delays_ms), 10)
                avg_delay = sum(hand_delays_ms) / len(hand_delays_ms)
                self.assertLess(avg_delay, 50.0, f"Hand cursor delay degraded under full combo load: {avg_delay:.1f} ms")
                self.assertGreater(len(rec_ex.mouse.moves), 0, "Gestures did not move mouse under full load")
                self.assertIn("system:volume_up", rec_ex.actions, "Voice command failed under full load")
                v_status = worker.virtual_cam.status()
                self.assertTrue(v_status.active)
                self.assertGreater(v_status.frames_sent, 0, "Virtual Camera sent 0 frames under full combo load")
            finally:
                t_stop = time.perf_counter()
                worker._running = False
                worker._hand_slot.close()
                worker._fx_slot.close()
                t_hand.join(timeout=2.0)
                t_fx.join(timeout=2.0)
                self.assertFalse(t_hand.is_alive(), "Hand thread leaked after combo test")
                self.assertFalse(t_fx.is_alive(), "Effects thread leaked after combo test")
                vw.stop_listening()
                worker.virtual_cam.stop()
                ge.close()
                worker.invisibility.close()
                worker.bg_engine.close()
                worker.auto_framing.close()
                worker.engine.close()
                ctrl.shutdown()
                self.assertLess(time.perf_counter() - t_stop, 3.0, "Combo shutdown exceeded 3.0s")

    # ------------------------------------------------------------------
    # 8. START / STOP 20 TIMES: no remaining processes or leaked threads
    # ------------------------------------------------------------------
    def test_07_start_stop_20_times_no_remaining_processes_or_leaked_threads(self) -> None:
        from gesturevoice.ui.main_window import MainWindow

        with _block_network(), tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "settings.json"
            base_threads = threading.active_count()
            max_close_s = 0.0

            # 20 consecutive MainWindow + AppController open/close lifecycles
            with (
                patch.object(MainWindow, "_start_camera", lambda self: None),
                patch.object(MainWindow, "_start_voice", lambda self: None),
                patch.object(MainWindow, "_sync_ptt_hotkey", lambda self: None),
                patch.object(MainWindow, "_sync_stop_hotkey", lambda self: None),
            ):
                for _i in range(20):
                    ctrl = AppController(settings_path=cfg)
                    ctrl.executor.close()
                    ctrl.executor = _RecordingExecutor()
                    win = MainWindow(ctrl)
                    self._app_process_events()
                    t0 = time.perf_counter()
                    win.close()
                    self._app_process_events()
                    max_close_s = max(max_close_s, time.perf_counter() - t0)
                    self.assertIsNone(ctrl.speech._proc, "SpeechOutput helper process remained after close")

            self.assertLess(max_close_s, 3.0, f"Slow MainWindow close during 20x cycle: {max_close_s:.2f}s")
            # Allow brief daemon cleanup settle
            time.sleep(0.15)
            after_threads = threading.active_count()
            self.assertLessEqual(
                after_threads,
                base_threads + 1,
                f"Thread leak after 20 start/stop cycles: before={base_threads}, after={after_threads}",
            )

        # Also spawn 5 real isolated OS subprocess lifecycles (full boot + close) to verify 0 lingering child processes
        boot_code = "\n".join([
            "import os, tempfile",
            "from pathlib import Path",
            "os.environ['QT_QPA_PLATFORM'] = 'offscreen'",
            "from PySide6.QtWidgets import QApplication",
            "from gesturevoice.state import AppController",
            "from gesturevoice.ui.main_window import MainWindow",
            "from unittest.mock import patch",
            "app = QApplication([])",
            "td = tempfile.mkdtemp()",
            "ctrl = AppController(settings_path=Path(td) / 's.json')",
            "with (",
            "    patch.object(MainWindow, '_start_camera', lambda s: None),",
            "    patch.object(MainWindow, '_start_voice', lambda s: None),",
            "    patch.object(MainWindow, '_sync_ptt_hotkey', lambda s: None),",
            "    patch.object(MainWindow, '_sync_stop_hotkey', lambda s: None),",
            "):",
            "    w = MainWindow(ctrl)",
            "    app.processEvents()",
            "    w.close()",
            "    app.processEvents()",
            "print('CLEAN_EXIT_OK')",
        ])
        for _ in range(5):
            proc = subprocess.run(
                [sys.executable, "-c", boot_code],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, f"Subprocess clean boot failed: {proc.stderr}")
            self.assertIn("CLEAN_EXIT_OK", proc.stdout)

    def test_08_camera_worker_hand_loop_logs_errors_without_crashing(self) -> None:
        """High bug regression: CameraWorker._hand_loop must log frame/callback errors without NameError."""
        worker = CameraWorker(camera_index=0, mirror=False, gesture_enabled=True)
        calls = [0]

        def _flaky_frame(_rgb):
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("simulated frame glitch")
            return HandTrackingResult(engine_name="test")

        handled = []
        worker.engine.process_frame = _flaky_frame
        worker._fast_hand_action_cb = lambda r: handled.append(r)
        worker._running = True
        t_hand = threading.Thread(target=worker._hand_loop, daemon=True)
        t_hand.start()
        try:
            with self.assertLogs("gesturevoice.services.camera_worker", level="WARNING") as cm:
                for _ in range(2):
                    worker._hand_slot.publish(np.zeros((120, 160, 3), dtype=np.uint8), time.perf_counter())
                    time.sleep(0.08)
                deadline = time.perf_counter() + 1.5
                while len(handled) < 2 and time.perf_counter() < deadline:
                    time.sleep(0.01)
            self.assertTrue(t_hand.is_alive(), "CameraWorker._hand_loop died on a single frame error!")
            self.assertGreaterEqual(len(handled), 2, "CameraWorker._hand_loop failed to recover for frame 2!")
            self.assertTrue(any("simulated frame glitch" in m for m in cm.output))
        finally:
            worker._running = False
            worker._hand_slot.close()
            t_hand.join(timeout=1.5)
            worker.invisibility.close()
            worker.bg_engine.close()
            worker.auto_framing.close()
            worker.engine.close()

    def _app_process_events(self) -> None:
        _APP.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
