# GestureVoice — System Health, Safety & PC Impact Audit Report

Date: 2026-12-24  
Environment: Windows 11 x64 (`Windows-11-10.0.26300-SP0`), 8 logical CPUs, Python `3.12.10` (`.venv`), PySide6, OpenCV, MediaPipe, Vosk.

---

## 1. Status Matrix (Step 1 Read-Only Audit)

| Area | Item | Status | Evidence (Code / Tests / Measurements) |
|---|---|---|---|
| **A. Gestures** | Move, click, double-click, right-click, drag, scroll, pause, resume | **WORKING** (mocked tests) / **NOT TESTED** (live human hand) | `gesturevoice/services/gesture_engine.py:875-1150`, `gesturevoice/services/system_executor.py:460-630`; verified in `tests/test_hand_control.py` & `tests/test_mini_hud_safety.py`. |
| **B. Voice** | Listening mode (PTT default, Wake Word, Always Listening), offline Vosk, unclear rejection, mute | **WORKING** (mocked tests) / **NOT TESTED** (live user mic) | `gesturevoice/services/voice_worker.py:424-910`, `gesturevoice/services/speech_engines.py:272-415`; verified in `tests/test_voice_activation.py` & `tests/test_offline_speech.py`. |
| **B. Voice** | Spoken replies (`SpeechOutput` Windows SAPI helper) | **BROKEN** (hang/leak risk) | `gesturevoice/services/speech_output.py:75` blocks on `stdout.readline()` with no timeout; `close()` (`lines 121-134`) does not close `stdin`/`stdout` (triggers `ResourceWarning`), and `_send()` drops `_proc = None` without killing a hung PowerShell process. |
| **C. Together** | Natural hand movement / talking triggering by accident | **WORKING** (mostly) / **PARTIAL** | PTT default prevents ambient speech triggers; open-palm anti-wave + deadzone prevent casual waving. Unclear speech rejected offline. |
| **C. Together** | Can one command run twice? | **BROKEN** | `gesturevoice/state.py:1392-1575`: only `_handle_unmapped` has a 3.5s debounce (`_last_catch_all`). Mapped & intent voice commands (`Take a screenshot`, `Close window`, `Undo`, `Open Chrome`) have **no duplicate-command guard** against rapid double emission. |
| **C. Together** | Do gestures & voice block or delay each other? | **WORKING** | Hand tracking runs on dedicated `FastHandTracker` thread; voice capture & Vosk STT run on `VoiceWorker` + `GestureVoice-VoiceRec` threads; effects run on `CameraEffects` thread. |
| **C. Together** | Gesture / Voice Priority fusion setting | **BROKEN** | `gesturevoice/state.py:893` checks `Voice Priority` only in `execute_fast_hand_action()`, NOT in `handle_hand_tracking()` (`lines 1039-1267`). `_gesture_busy` (`lines 1138, 1230`) is never cleared on idle while a hand stays visible, allowing `Gesture Priority` to block voice indefinitely. |
| **D. Safety** | Stop halts gestures, voice, and running actions from any app | **BROKEN** | `gesturevoice/state.py:2145-2167`: `stop_all_operations()` releases mouse buttons and pauses gestures, **but does NOT mute/pause voice** (`_voice_enabled` stays `True`), does NOT release held modifier keys (`Ctrl/Alt/Shift/Win`), and does NOT cancel pending `_submit_when_ready` Enter-key timer threads (`system_executor.py:748-770`). |
| **D. Safety** | Can a mouse button or key stay pressed? | **PARTIAL / BROKEN** (keys) | Mouse left button & Paint pen are released on hand loss, pause, camera disconnect, stop, and exit (`state.py:370, 870-887, 2111`). **Keyboard modifier keys** (`Ctrl`, `Alt`, `Shift`, `Win`) have no safety release if a shortcut/typing call is interrupted. |
| **D. Safety** | Can any button click itself repeatedly? | **WORKING** | `Demo Click` was removed from `FloatingHUD` (`tests/test_mini_hud_safety.py`). |
| **E. PC Impact** | CPU, memory, threads, handles (closed vs idle vs active) | **TESTED** (measured below) | Measured via Win32 `GetProcessMemoryInfo`, `GetProcessHandleCount`, `GetProcessTimes`. Idle RSS 75.9 MB / 0.0% CPU; All Effects ON RSS 237.1 MB / 15.3% CPU (8 logical cores); 150-frame soak RSS delta `+1.17 MB`, handle delta `0`. |
| **E. PC Impact** | 30-minute real wall-clock memory growth | **NOT TESTED** (real 30 min) | Only a 150-frame accelerated soak was measured (`+1.17 MB`, `0` handle growth). |
| **E. PC Impact** | Camera/mic conflicts with Zoom, Teams, Chrome | **READ / KNOWN LIMIT** | Windows webcams are single-consumer at the UVC driver level; external apps must select `OBS Virtual Camera` while GestureVoice owns physical Camera `#0`. WASAPI shared-mode mic capture allows co-existence with Zoom/Teams/Chrome, though Virtual Mic requires VB-CABLE. Live Zoom/Teams calls **NOT TESTED**. |
| **E. PC Impact** | Keyboard focus stolen from other apps | **WORKING** | `FloatingHUD` uses `Qt.WindowType.WindowDoesNotAcceptFocus` (`WA_ShowWithoutActivating`) and `tests/test_mini_hud_safety.py` verifies non-activation. |
| **E. PC Impact** | Global hotkeys clashing with other apps | **WORKING** | Defaults `Ctrl+Alt+Space` (PTT) and `Ctrl+Alt+X` (Stop) use Win32 `RegisterHotKey` (no keylogging) and surface clear conflict errors if another app owns them (`ptt_hotkey.py:212-220, 337-345`). |
| **F. Closing & Recovery** | Every process, thread, camera, mic stops after exit (< 3s) | **BROKEN** | Measured in Step 1: `CursorGlide` thread stays alive after `ctrl.shutdown()` (`system_executor.py:335`, `while True: time.sleep(1/144)`). Also `main_window.py:833-852` stops 5 workers/hotkeys **serially** (worst-case wait `> 10s`). |
| **F. Closing & Recovery** | Sleep/wake & camera/mic unplug recovery | **PARTIAL / BROKEN** | `CameraWorker` (`lines 598-617`) reconnects after 20 failed reads; `VoiceWorker` (`lines 1038-1043`) reconnects after 5s stall. Neither explicitly detects a Windows sleep/wake wall-clock jump to immediately reopen wedged MSMF/WASAPI handles. |
| **F. Closing & Recovery** | Speech helper hang / app freeze | **BROKEN** | `SpeechOutput._ensure_started()` (`speech_output.py:75`) has no wait timeout on `stdout.readline()`. |
| **F. Closing & Recovery** | Temporary voice recordings deleted after crash | **WORKING** | AST + text scan confirmed GestureVoice writes **zero temporary `.wav` files to disk** during normal operation (`speech_engines.py:430` encodes WAV in memory via `io.BytesIO`). |
| **G. Hidden Errors** | `except Exception` & empty `pass` audit | **BROKEN** (select paths) | AST scan found **111** broad/pass handlers across `gesturevoice/`. Critical runtime paths swallow errors silently without logging (`camera_worker.py:369, 462, 470, 489`, `state.py:977, 1854`, `gesture_engine.py:740`). |
| **H. Health Screen** | "System Health" diagnostic & safe-export view | **MISSING** | Not yet implemented. |

---

## 2. Baseline PC Impact Measurements (Before Fixes)

Measured on this PC (8 logical CPUs, Windows 11, offscreen Qt + real engines):

| Stage | Working Set (RSS) | Handles | Python Threads | Process CPU % (all cores) | Notes |
|---|---:|---:|---:|---:|---|
| `0_Baseline_Qt_Only` (app closed / bare Qt) | 50.8 MB | 336 | 1 | 0.2% | Reference baseline |
| `1_AppController_Idle` (app open, idle) | 75.9 MB | 469 | 2 | 0.0% | `CursorGlide` thread active (144 Hz wakeup) |
| `2_Gestures_Only` (MediaPipe HandLandmarker 720p) | 210.1 MB | 650 | 4 | 10.5% | MediaPipe TFLite XNNPACK loaded |
| `3_Voice_AudioEnh_Only` (48 kHz enhancer) | 210.6 MB | 650 | 4 | 1.3% | Very light CPU impact |
| `4_Gestures_Plus_Voice` | 211.0 MB | 650 | 4 | 10.3% | Minimal extra load from voice audio |
| `5_All_Effects_ON` (Gestures + AutoFraming + AI Blur + Audio) | 237.1 MB | 742 | 6 | 15.3% | Moderate CPU, ~237 MB RAM |
| `6_Soak_150_Frames` (accelerated continuous run) | +1.17 MB delta | +0 delta | 6 | — | No handle leak detected; 30-min real-time run NOT TESTED |
| `7_After_Close` (`shutdown()` cleanup) | 152.3 MB | 702 | **2** | — | `close_ms=1492.4 ms`, **`CursorGlide` thread leaked alive!** |

---

## 3. Confirmed Problems Table (Prioritized)

| # | Problem | Severity | Cause | Evidence | Effect on User | Suggested Fix |
|---|---|---|---|---|---|---|
| 1 | Emergency `Stop` does not pause/mute Voice, does not release modifier keys, and does not cancel pending AI-chat Enter submit thread | **Critical** | `stop_all_operations()` only pauses gestures and releases mouse buttons; `_submit_when_ready` has no cancel event. | `state.py:2145-2167`, `system_executor.py:748-770` | Pressing Stop (`Ctrl+Alt+X`) leaves voice live, can leave `Ctrl/Alt/Shift/Win` stuck if interrupted, and can press Enter in another app seconds later. | Add `release_all_inputs()` (mouse + modifier keys + cancel submit timer) and mute/pause voice in `stop_all_operations()` until user resumes. |
| 2 | `SpeechOutput` PowerShell TTS helper can hang forever and leak zombie processes / open pipes | **Critical** | `stdout.readline()` has no timeout; failed `_send()` orphans `_proc`; `close()` leaves `stdin`/`stdout` unclosed. | `speech_output.py:75, 92-94, 121-134`; `ResourceWarning` in test runs | App or TTS thread can hang permanently, leak `powershell.exe` processes, or delay exit. | Add bounded `4.0s` startup timeout, hard process kill + pipe close on timeout/failure/close, and safe automatic restart. |
| 3 | `_CursorGlide` thread runs an infinite 144 Hz loop and never terminates on app exit | **High** | `while True: time.sleep(1.0 / 144.0)` with no stop event or `close()` method. | `system_executor.py:332-353`; benchmark showed `Live threads=['MainThread', 'CursorGlide']` after `shutdown()`. | Unnecessary 144 Hz wakeups while idle; leaked thread on shutdown. | Gate `_CursorGlide` with a `Condition`/stop event (0 Hz when idle) and stop+join in `SystemExecutor.close()` from `AppController.shutdown()`. |
| 4 | App close (`closeEvent`) stops workers serially and can exceed 3 seconds | **High** | `ptt_hotkey` (1.5s) + `stop_hotkey` (1.5s) + `CameraWorker` (4.6s) + `VoiceWorker` (2.2s) + `SpeechOutput` (1.0s) stopped one-by-one. | `main_window.py:833-852`, `camera_worker.py:287-300`, `voice_worker.py:598-607` | Closing GestureVoice can hang for 5–10 seconds when hardware drivers are slow. | Signal all workers/hotkeys/helpers to stop **in parallel first**, then join within a strict `< 2.5s` combined deadline. |
| 5 | Mapped & intent voice commands can execute twice on rapid duplicate emission | **High** | Only `_handle_unmapped()` debounces; `trigger_voice_command()` has no duplicate guard for mapped/intent commands. | `state.py:1392-1575` | One spoken command can fire twice (double screenshot, closing two windows/tabs). | Add a `1.2s` mic-transcript deduplication window in `trigger_voice_command()` (always allowing `"stop"`). |
| 6 | `Voice Priority` / `Gesture Priority` fusion modes work inconsistently | **High** | `Voice Priority` missing from `handle_hand_tracking()`; `_gesture_busy` stays `True` while hand rests still, blocking voice in `Gesture Priority`. | `state.py:893, 1039-1267, 1416` | Selecting Voice/Gesture Priority does not behave reliably when hand and voice overlap. | Enforce `Voice Priority` in both hand paths; replace sticky `_gesture_busy` with a short timestamped busy window (`0.45s` on active drag/scroll/motion). |
| 7 | Camera & mic workers do not proactively recover from Windows sleep/wake clock jumps | **High** | Only sequential read failures / 5s audio silence trigger reconnect; sleep/wake wall-clock jumps are ignored. | `camera_worker.py:596-617`, `voice_worker.py:1035-1044` | After laptop sleep/wake, camera or mic may stay frozen until manually toggled. | Detect wall-clock jumps (`> 5.0s`), reopen camera/mic cleanly with clear user-facing status & log entry. |
| 8 | Critical `except Exception: pass` blocks silently hide real errors from rotating logs & users | **Medium** | Bare silent catches in `camera_worker.py:369, 462, 470, 489`, `state.py:977, 1854`, `gesture_engine.py:740`. | AST scan of 111 handlers across `gesturevoice/` | Real runtime failures in hand dispatch, AI models, or effects disappear silently with no log trail or user tip. | Log rate-limited privacy-safe errors to rotating logs + expose recent issues with plain-English "How to fix" tips in System Health. |
| 9 | Rotating log filter & report export need explicit scrubbing of speech/typed-text/PII patterns | **Medium** | `_PrivacyRedactFilter` scrubs API keys only; no diagnostic export exists yet. | `app_runtime.py:25-47` | Risk of accidental transcript/user-path leakage if future logs or exported reports include them. | Extend redaction filter for transcript/typed-text/user-path scrubbing and enforce sanitization in System Health export. |
| 10 | No "System Health" diagnostic screen | **Medium** | Feature not implemented (`MISSING`). | `main_window.py:311-317` | Users cannot inspect real FPS, cursor delay, CPU/RAM, hardware status, recent errors, or export a safe diagnostic report. | Add `System Health` sidebar page (`health_monitor.py` + `health_view.py`) with live measured metrics, safe `Run check` (no real mouse movement), and PII-free `Export report`. |

---

## 4. Notable Hidden-Error Audit Summary (111 `except Exception` / `pass` Handlers)

- **Benign / Expected (96 handlers)**: Teardown guards (`close()`, `release()`, `disconnect()`, `queue.Full` drops, optional Win32 probes returning `False`/`None`, or already logging via `logger.warning`).
- **Hiding Real Problems (15 handlers — targeted in Step 2)**:
  - `gesturevoice/services/camera_worker.py:360, 369, 462, 470, 489, 502` (silent hand-callback / invisibility / auto-framing failures)
  - `gesturevoice/state.py:977, 1854, 2082` (silent fast-hand / SmartQA / AIAnswer exceptions)
  - `gesturevoice/services/gesture_engine.py:740` (silent MediaPipe hand-model init failure)
  - `gesturevoice/services/speech_output.py:129, 132` (swallowed close/kill failures + unclosed pipes)
  - `gesturevoice/services/system_executor.py:760, 766, 1118` (silent submit-thread / mouseUp failures)
