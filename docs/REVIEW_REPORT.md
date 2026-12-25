# GestureVoice — Comprehensive Pre-Fix Technical & UX Review Report

**Review Scope:** Honest, evidence-based audit of GestureVoice (Windows 11 x64 · Python 3.12.10 · PySide6 · OpenCV · MediaPipe · Vosk) captured **prior to applying Mini HUD, cursor, setup, and reliability fixes**.

---

## PART A — Requirements, Environment, Launcher & README

### A.1 Clean Temporary Virtual Environment Install & Startup
- **Method:** Created fresh venv at `%TEMP%\gv_clean_audit_venv` using base Python `3.12.10` (`C:\Users\HP\AppData\Local\Programs\Python312\python.exe`), ran `pip install -r requirements.txt` without touching `.venv`, and launched `MainWindow(AppController())` cleanly.
- **Result:** **`PASS`** — `CLEAN_VENV_INSTALL_EXIT=0`, `CLEAN_VENV_STARTUP_OK rc=0`.
- **Caveat:** `py -3.12` launcher is **not installed** on this PC (`ObjectNotFound`), so `run_gesturevoice.bat` line 7 falls back to `python` on PATH (which failed when `python` wasn't on PATH or could invoke a non-3.12 interpreter).

### A.2 Import vs `requirements.txt` Audit
Static AST scan across `main.py` and all files under `gesturevoice/`:
- **Direct third-party imports found (12):** `PIL`, `PySide6`, `anthropic`, `certifi`, `cv2`, `mediapipe`, `numpy`, `pyautogui`, `pyperclip`, `sounddevice`, `truststore`, `vosk`.
- **Unused package in `requirements.txt` (1):**
  - `pynput>=1.7.7` (`requirements.txt:9`) — **0 imports** anywhere in the codebase (global PTT hotkey uses Win32 `RegisterHotKey`/`GetAsyncKeyState` in `ptt_hotkey.py`).
- **Directly imported packages missing from `requirements.txt` (2 — currently only work via transitive deps):**
  - `certifi` (`gesturevoice/services/ai_answer.py:19`, `gesturevoice/services/smart_assistant.py:31`)
  - `pyperclip` (`gesturevoice/services/system_executor.py:789`)
- **Version pinning & lock file:** **BROKEN** — `requirements.txt` uses open-ended `>=` lower bounds with **zero upper limits** and **no lock file** (`requirements.lock.txt`). A breaking upstream release (e.g., NumPy 3, PySide6 7, MediaPipe 2) will silently break fresh installs.

### A.3 Model Files Verification (`gesturevoice/assets/`)
All 5 required local AI models exist on disk:
- `hand_landmarker.task` — **7,819,105 bytes** (present)
- `selfie_segmenter_256x256.tflite` — **249,537 bytes** (present)
- `selfie_segmenter.tflite` — **250,177 bytes** (present)
- `blaze_face_short_range.tflite` — **229,746 bytes** (present)
- `vosk-model-small-en-us-0.15/` — **70,898,967 bytes** (present)

### A.4 `run_gesturevoice.bat` Review (`run_gesturevoice.bat:1-19`)
| Scenario | Current Behaviour | Verdict |
|---|---|---|
| **First run** | Runs `py -3.12 -m venv .venv \|\| python -m venv .venv`, then `pip install`. | **PARTIAL** — fails if Python isn't on PATH or picks wrong version |
| **Wrong Python version** | Falls back to ANY `python` on PATH (3.10/3.13/3.14) without checking `3.12`. | **BROKEN** (`run_gesturevoice.bat:7`) |
| **Failed install** | Lines 14–15 (`pip install`) have **no `if errorlevel 1` check**. Continues straight to `pythonw.exe main.py`. | **BROKEN** (`run_gesturevoice.bat:14-15`) |
| **Half-finished `.venv`** | Because `.venv\Scripts\python.exe` exists right after `venv` creation, a failed `pip install` leaves a broken `.venv` that line 5 (`if not exist ".venv\Scripts\python.exe"`) skips forever on future runs! | **BROKEN** (`run_gesturevoice.bat:5`) |
| **Changed `requirements.txt`** | Existing `.venv` never detects changes to `requirements.txt` and never reinstalls. | **BROKEN** (`run_gesturevoice.bat:5-16`) |
| **Hidden startup errors** | Line 18 runs `start "" ".venv\Scripts\pythonw.exe" main.py` with no crash dialog and no log file — any import/startup error fails silently with zero feedback to the user. | **BROKEN** (`run_gesturevoice.bat:18`) |

### A.5 `README.md` vs Real Code Discrepancies
- `README.md:3, 51-53`: Claims voice uses **"SpeechRecognition / Windows SAPI with automatic fallback to Google Speech Recognition"** — **OUTDATED / FALSE**. Real code defaults to **100% offline Vosk** (`vosk-model-small-en-us-0.15`) + **Push-to-Talk** default (`models.py:77-81`), removed the built-in Google key, and only uses opt-in OpenAI Whisper API with user's own Windows Credential Manager key.
- `README.md:22`: Claims API keys are stored in `%APPDATA%\GestureVoice` — real code stores them securely in **Windows Credential Manager** (`credential_store.py`).
- `README.md:56`: Claims `Esc` is an emergency stop — real code only binds `Esc` locally to `MainWindow` (broken in HUD/other apps).
- Missing documentation for: **AI Background Studio**, **AI Auto Framing**, **OBS Virtual Camera**, **Virtual Microphone (VB-CABLE)**, **Invisibility Cloak**, **Right-Click / Double-Click / Drag / Fist Clutch gestures**, privacy guarantees, known Windows UIPI limits, and troubleshooting.

### A.6 Git Secrets & `.gitignore` Audit
- **Committed secrets check (`git log --all` + `git grep`):** **CLEAN** — 0 real API keys or `.env` files committed (only UI placeholder string `"sk-ant-..."` in `settings_view.py:473, 806`).
- **`.gitignore` (`lines 1-13`):** **INCOMPLETE** — missing `.env` / `.env.*`, `*.log`, `logs/`, voice benchmark recordings (`recordings/`, `*.wav`), `build/`, `dist/`, `*.spec`, while needing explicit preservation of `gesturevoice/assets/` model files.

### A.7 Full Existing Test Suite Output (Baseline)
Ran all 11 test modules cleanly via `.venv\Scripts\python.exe -m unittest`:
- `test_ai_background_replacement`: 12/12 OK
- `test_auto_framing`: 16/16 OK
- `test_background_quality_upgrade`: 8/8 OK
- `test_four_features_integration`: 6/6 OK
- `test_hand_control`: 18/18 OK
- `test_invisibility_and_bg_capture`: 13/13 OK
- `test_offline_speech`: 9/9 OK
- `test_phase1_audio_enhancement`: 7/7 OK
- `test_virtual_camera`: 8/8 OK
- `test_virtual_microphone_router`: 5/5 OK
- `test_voice_activation`: 10/10 OK
- **Baseline Total:** **112 / 112 PASSED**.

---

## PART B — Mini HUD Audit (Verified with Mocked Mouse)

| # | Audit Question | Result | File, Line & Empirical Test Output |
|---:|---|---|---|
| **1** | Can "Demo Click" click itself repeatedly? | **YES — CRITICAL** | `floating_hud.py:98-101` connects `Demo Click` to `controller.trigger_gesture("g_pinch_click", 0.96)` which sends a real OS left-click at the cursor (directly over `Demo Click`). Output: `B1_DEMO_CLICK_EXISTS=True REAL_CLICKS_SENT=1`. |
| **2** | Does `Esc` work when HUD is on and another app is focused? | **NO — CRITICAL** | `main_window.py:453` binds `QShortcut(QKeySequence("Escape"), self)` locally on `MainWindow`. When HUD is active (`MainWindow.isHidden() == True`) or another app is focused, `Esc` does nothing. Output: `B2_ESC_IS_WINDOW_LOCAL_ONLY=True (MainWindow hidden=True)`. |
| **3** | After `Stop`, can the hand still move the mouse? | **YES — CRITICAL** | `state.py:2012-2026` (`stop_all_operations`) does **not** set `self._gesture_paused = True`. Next hand frame immediately moves the mouse! Output: `B3_PAUSED_AFTER_STOP=False MOVES_AFTER_STOP=1`. |
| **4** | Does the HUD show the truth for camera lost, no hand, paused, PREVIEW, muted? | **NO — HIGH** | `floating_hud.py:125-163` only checks `gesture_enabled`, `gesture_paused`, `voice_enabled`. When camera is lost AND `OS Control: PREVIEW` is off, HUD still shows green `● Vision: Active`! Output: `B4_HUD_WHEN_CAM_LOST_AND_PREVIEW: vision_pill='● Vision: Active' voice_pill='● Voice: Muted'`. |
| **5** | Does HUD take keyboard focus or cover other apps' buttons? | **YES — HIGH** | `floating_hud.py:27-33` lacks `Qt.WindowType.WindowDoesNotAcceptFocus` and `WA_ShowWithoutActivating`; fixed `470 px` width with no compact mode, no hover fade, no saved position, no off-screen clamping. Output: `B5_HUD_DOES_NOT_ACCEPT_FOCUS=False WIDTH=470`. |
| **6** | What happens after `Alt+F4` on HUD? Can the app run with no window? | **YES — CRITICAL** | `floating_hud.py` has no `closeEvent`; `MainWindow` is hidden (`main_window.py:441`) and there is **no system tray icon**. Closing HUD leaves the app running invisibly with camera & mouse active! Output: `B6_AFTER_HUD_CLOSE: hud_visible=False main_visible=False has_tray=False`. |
| **7** | Is video work still done for hidden windows? | **YES — MEDIUM** | `main_window.py:437-449` (`_switch_hud_mode`) does not call `_sync_preview_active()`, and `camera_worker.py:429-455` still runs `InvisibilityEngine`, `AutoFramingEngine`, and `BackgroundReplacementEngine` on every frame even when `MainWindow` is hidden, `Stream Pop-Out` is closed, and `Virtual Camera` is OFF. |

---

## PART C — Cursor in Other Apps

### C.1 Tracking FPS & Camera-Frame-to-Cursor Delay (Quiet CPU, Mocked Mouse, 720p)
Measured over 60 frames fed at 30 FPS (`33.3 ms` cadence) through decoupled `_hand_loop` + `_effects_loop` threads:

| Mode | Effects | Tracked / 60 | Tracking FPS | Avg Delay | P95 Delay |
|---|---|---:|---:|---:|---:|
| Dashboard (preview ON) | OFF | 20 / 60 | 9.5 FPS | 128.59 ms | 225.38 ms |
| Dashboard (preview ON) | ON (Blur) | 14 / 60 | 6.5 FPS | 186.56 ms | 283.12 ms |
| Mini HUD (preview OFF) | OFF | 15 / 60 | 7.5 FPS | 153.06 ms | 269.08 ms |
| Mini HUD (preview OFF) | ON (Blur) | 17 / 60 | 7.8 FPS | 150.25 ms | 227.81 ms |

*Root cause note:* On empty/synthetic frames with `small_hand_boost=True`, `GestureEngine` runs MediaPipe `HandLandmarker` **twice** per frame (full frame + zoomed center crop), doubling no-hand frame time to ~120–150 ms; with a hand continuously present, single-pass inference is ~30–45 ms.

### C.2 DPI Awareness & Windows Privilege (UIPI) Bugs
- **PyAutoGUI DPI conflict (`main.py:12` → `state.py` → `system_executor.py:18`):**
  - Empirically verified: `DPI_AWARENESS_BEFORE_IMPORT=0` → `AFTER_IMPORT_STATE_BEFORE_QAPP=1` (`PROCESS_SYSTEM_DPI_AWARE`, legacy). Importing `pyautogui` before `QApplication` locks Windows into legacy System DPI instead of Per-Monitor V2 (`2`), breaking mixed-scaling multi-monitor edge coordinates.
- **Elevated apps (UIPI) silent failure (`system_executor.py:99-103`):**
  - Windows User Interface Privilege Isolation (UIPI) silently drops `SendInput` / `SetCursorPos` when the foreground window runs elevated (e.g., Task Manager, admin PowerShell, installers). GestureVoice never checks foreground process elevation and falsely reports success.
- **`main.py:41` `_disable_windows_background_throttling()`:**
  - Missing `argtypes`/`restype` for `GetCurrentProcess` (`c_void_p`) and `SetProcessInformation`, ignores return value, silently swallows failures (`except Exception: pass`).

### C.3 Manual Test Sheet (For User Verification in Real Apps)
*(All cells below are **`NOT TESTED`** in this automated environment — never guessed.)*

| Target App / Scenario | Move | Left Click | Double-Click | Right-Click | Drag & Drop | Scroll | Status |
|---|---|---|---|---|---|---|---|
| Windows Desktop | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| File Explorer | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| Google Chrome | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| Microsoft Word | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| PowerPoint Slide Show | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| Zoom / Microsoft Teams | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| VS Code | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| Task Manager *(elevated UIPI test)* | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| Full-Screen Video (YouTube/VLC) | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| Auto-Hidden Taskbar (bottom edge) | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| Second Monitor (negative X/Y coords) | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| Mixed Display Scaling (100% / 150%) | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |

---

## PART D — First-Time Non-Technical User Review
- **Setup:** Double-clicking `run_gesturevoice.bat` silently closes with zero message if Python 3.12 isn't installed or pip fails mid-way; no first-run hardware/model readiness check explains why camera/mic/models failed.
- **Accidental actions:** `Demo Click` in Mini HUD clicks itself; clicking `Stop` does not pause hand tracking; `Esc` doesn't work outside GestureVoice's own window; closing HUD strands the app invisibly.
- **Tired arms & distance:** Touchpad-style relative movement + Fist Clutch + Small-Hand Boost help greatly, though users need clear HUD feedback for `"No hand"`, `"Paused"`, and `"Too dark"` when sitting back or in dim rooms.
- **Understanding errors:** Elevated apps (Task Manager / UAC / admin terminals) silently ignore hand clicks with no explanation; startup crashes via `pythonw.exe` disappear with no error window or log file.

---

## Consolidated Issue Table

| # | Issue | Severity | Evidence | Effect on User | Suggested Fix |
|---:|---|---|---|---|---|
| 1 | **`Demo Click` sends real mouse clicks onto itself** | **Critical** | `floating_hud.py:98-101`; `REAL_CLICKS_SENT=1` | Clicking Demo Click can loop-click itself or click underlying windows accidentally | Remove `Demo Click` from Mini HUD completely |
| 2 | **`Stop` does not pause hand control; next frame still moves cursor** | **Critical** | `state.py:2012-2026`; `B3_PAUSED_AFTER_STOP=False MOVES_AFTER_STOP=1` | User hits Stop in an emergency and cursor keeps moving/clicking | Make `stop_all_operations()` release all mouse buttons AND pause hand control until explicitly resumed |
| 3 | **No global emergency stop hotkey (window-local `Esc` fails in HUD/other apps)** | **Critical** | `main_window.py:453`; `B2_ESC_IS_WINDOW_LOCAL_ONLY=True` | Cannot emergency-stop cursor while working in Chrome/Word/PowerPoint | Add Win32 global emergency stop hotkey (configurable, safe default e.g. `Ctrl+Alt+Space`, shown on HUD) |
| 4 | **`Alt+F4` on Mini HUD leaves app running headless with no window or tray icon** | **Critical** | `floating_hud.py` (no `closeEvent`); `B6_AFTER_HUD_CLOSE: hud_visible=False main_visible=False has_tray=False` | App stays running invisibly with live camera & mouse control; user must kill Python in Task Manager | Add system tray icon (`Show Dashboard`, `Show HUD`, `Pause/Resume`, `Exit`) and handle HUD close safely |
| 5 | **Elevated apps (UIPI) silently block mouse input with false success** | **High** | `system_executor.py:99-103` (no token elevation check) | Cursor/clicks appear broken in Task Manager or admin apps with no explanation | Compare foreground process elevation via Win32 token API; show `"Windows does not allow control of this app"` |
| 6 | **PyAutoGUI forces legacy System DPI before Qt initializes Per-Monitor V2** | **High** | `main.py:12` → `system_executor.py:18`; `AFTER_IMPORT_STATE_BEFORE_QAPP=1` | Wrong screen bounds / misaligned coordinates on mixed 100%/150% multi-monitor setups | Set Per-Monitor V2 DPI awareness & create `QApplication` BEFORE importing `pyautogui` (lazy import) |
| 7 | **Mini HUD steals keyboard focus, hides real states, fixed 470 px size, no position save** | **High** | `floating_hud.py:27-33, 125-163`; `B4`/`B5` output | Typing in Word/Chrome gets interrupted; HUD lies (`Vision: Active` when camera lost or PREVIEW); covers buttons | Add `WindowDoesNotAcceptFocus` + `WA_ShowWithoutActivating`; compact/expand pill; draggable + saved clamped position; cursor-near fade; truthful states (`Ready/No hand/Moving/Click/Drag/Scroll/Paused/Camera lost/Preview`) |
| 8 | **`run_gesturevoice.bat` breaks on wrong Python, failed install, half-finished `.venv`, changed `requirements.txt`, and hides startup errors** | **High** | `run_gesturevoice.bat:5-18` | Non-technical users get silent crashes or permanently broken `.venv` | Require exact Python 3.12, check pip exit codes, recover incomplete `.venv`, track requirements hash, show crash dialog + rotating logs |
| 9 | **No single-instance guard, no startup error dialog, no rotating logs, no first-run check** | **High** | `main.py:46-59` | Double-clicking twice launches two fighting cameras/apps; crashes fail silently | Add single-instance `QLocalServer`/mutex raising existing window, rotating logs in `%APPDATA%\GestureVoice\logs` (no speech/text/keys), startup crash dialog, first-run hardware/model check |
| 10 | **Unnecessary hidden video processing when Dashboard & Pop-Out are hidden and Virtual Cam is OFF** | **Medium** | `main_window.py:437-449`, `camera_worker.py:429-455` | Wastes CPU on hidden AI effects while user is in Mini HUD mode | Gate effects pipeline when no preview, no pop-out, and no Virtual Camera consumer is active |
| 11 | **`requirements.txt` has unused `pynput`, missing explicit `certifi`/`pyperclip`, no upper limits or lock file** | **Medium** | `requirements.txt:1-11`, AST scan | Unreproducible builds and unnecessary dependency bloat | Remove `pynput`, add bounded versions for all direct imports, create `requirements.lock.txt` |
| 12 | **`_disable_windows_background_throttling()` ignores ctypes types & return value** | **Medium** | `main.py:27-43` | 64-bit HANDLE truncation risk and silent failure | Set proper `argtypes`/`restype`, check return value, log failures cleanly |
| 13 | **`.gitignore` misses `.env`, logs, recordings, `build/`, `dist/`; `README.md` outdated** | **Medium** | `.gitignore:1-13`, `README.md:3, 22, 51-56` | Risk of committing secrets/logs; users misled about SAPI/Google vs offline Vosk | Update `.gitignore` (keeping `gesturevoice/assets/` tracked) and rewrite `README.md` to match real code |

---

## What Works Well
- **Clean temp-venv install:** `requirements.txt` installs cleanly on Python 3.12 and launches without missing packages.
- **Decoupled fast hand thread:** `CameraWorker._hand_loop` runs on its own boosted-priority thread with `_LatestFrameSlot` dropping stale frames and bypassing the UI thread for OS cursor calls.
- **Offline-first voice & privacy defaults:** Vosk offline speech + Push-to-Talk default + Windows Credential Manager key storage + fail-closed AI Background privacy.
- **Comprehensive existing automated tests:** 112/112 unit & integration tests pass cleanly.

## What Was NOT TESTED
- Interactive mouse control inside real third-party Windows applications (Desktop, Explorer, Chrome, Word, PowerPoint, Zoom/Teams, VS Code, Task Manager, full-screen video, auto-hidden taskbar, physical second monitor, physical 100%/150% DPI displays).
- Real-world webcam lighting, arm fatigue over long sessions, and real-microphone accuracy.

## Final Verdict (Pre-Fix)
**Not ready for daily use yet.** Four Critical safety/usability bugs (`Demo Click` self-clicking, `Stop` not pausing hand control, no global emergency stop hotkey, and closing the Mini HUD stranding the app headless without a tray icon) plus the PyAutoGUI DPI conflict, elevated-window UIPI blind spot, and fragile `run_gesturevoice.bat` / silent startup failures must be resolved first.
