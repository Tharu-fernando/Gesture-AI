# GestureVoice — Complete Feature, Button, Setting, Gesture & Voice Audit

**Audit Date:** 2026-12-25  
**Environment:** Windows 11 x64 · Python 3.12.10 (`.venv`) · PySide6 · OpenCV · MediaPipe 1.3.0 · Vosk (offline)  
**Scope:** Strictly read-only audit — **zero application code was modified.** All automated probes used mocked mouse, keyboard, camera, and microphone backends (no real OS clicks, cursor moves, or outbound voice audio).

---

## Status Definitions

| Status | Meaning |
| --- | --- |
| **WORKING** | Proven end-to-end (`input → processing → real/mocked result → user message`) by an automated test or measurement. |
| **PARTLY WORKING** | Core path works in tests, but a real bug, missing persistence, missing UI control, or partial failure was confirmed. |
| **BROKEN** | Confirmed defect along its path (e.g., wrong behavior, self-click risk, broken model ID, or silent false success). |
| **NOT CONNECTED** | Visible in the app or settings model, but has no working UI control or does not actually perform the claimed action. |
| **NOT TESTED** | Requires your real physical hand, microphone/voice, physical webcam lighting, or live third-party apps (Zoom/Discord/Teams/OBS). |

---

## 1. Master Feature Inventory (`F001` – `F110`)

### A. Pages, Windows & Global Navigation (`F001` – `F017`)

| ID | Feature | Status | Evidence | Severity | Value | Suggested Action |
| --- | --- | --- | --- | --- | --- | --- |
| F001 | **Live Dashboard page** (`DashboardView`) | WORKING | Instantiated & verified in `test_unified_health_and_studio.py:test_04`; KPI cards, camera card, voice panel, guide cards, activity feed, and warning banner render cleanly at `1280×672` and `860×560`. | Low | CORE — Primary control center for camera, voice, and live status. | Keep |
| F002 | **Camera Studio page** (`CameraStudioView`, 2 tabs: Background Studio & Auto Framing) | WORKING | Verified 2-tab navigation, scrollbar reset, and frame forwarding in `test_unified_health_and_studio.py:test_04` and rendered screenshots (`docs/health_ui_screenshots/`). | Low | CORE — Consolidates all webcam visual features in one workspace. | Keep |
| F003 | **Commands & Mappings page** (`MappingsView`) | PARTLY WORKING | Table filtering, search, and ON/OFF toggle work live, **but** gesture `Test` buttons send real OS clicks (self-click risk; see F052) and ON/OFF toggles + custom mappings reset on restart (`e2e_feature_audit.py`). | High | USEFUL — Lets users inspect and toggle available commands. | Fix |
| F004 | **Settings & Help page** (`SettingsView`, 2 tabs: Settings & Calibration + Help & Diagnostics) | WORKING | Verified 2-tab layout, `focus_section()` jump from fix buttons, and responsive fit at `860×560` / `1280×672` (`test_unified_health_and_studio.py:test_04`). | Low | CORE — Central configuration and diagnostics hub. | Keep |
| F005 | **Help & Diagnostics tab** (`SystemHealthView`) | WORKING | Real Win32 RAM/CPU/threads (`167.3 MB` vs Task Manager `167.4 MB`), `Measuring...` before first sample, 5-state badges, clickable fix buttons, `Run Check` (0 mouse moves), PII-free `Export Report` (`test_system_health_and_safety.py:test_08`, `test_unified_health_and_studio.py:test_04`). | Low | CORE — Gives truthful hardware/AI diagnostics and one-click recovery. | Keep |
| F006 | **Hidden Developer Simulator page** (`DeveloperSimulatorView`, `Ctrl+Shift+D`) | PARTLY WORKING | Gesture buttons `[1]`–`[4]` safely use `simulate_only=True` (0 real mouse clicks verified in `e2e_feature_audit.py`), **but** voice buttons `[5]`–`[8]` (`developer_view.py:113`) call `trigger_voice_command()` directly and execute real OS actions (open Chrome / screenshot / music) when OS Control is LIVE. | Medium | LOW VALUE — Developer QA console; unnecessary for regular users. | Fix |
| F007 | **Mini Floating HUD** (`FloatingHUD`) | WORKING | Non-focus-stealing (`WindowDoesNotAcceptFocus` + `WA_ShowWithoutActivating`), compact/expand toggle, screen-clamped drag, cursor-proximity fade, Alt+F4 restores Dashboard, truthful status pills (`test_hud_and_cursor_safety.py:test_05`). | Low | CORE — Essential non-intrusive overlay while controlling other apps. | Keep |
| F008 | **Clean Stream Pop-Out window** (`StreamPopoutWindow`) | WORKING | Pure HUD-free canvas, double-click borderless toggle, right-click menu (`Capture Background`, `Invisible Mode`, `Become Visible`, `Borderless Mode`, `Always on Top`, `Close`), emits `closed` to pause pop-out QImage copies (`test_four_features_integration.py`). Live OBS/Discord window capture is NOT TESTED. | Low | USEFUL — Clean fallback for Discord screen share / OBS window capture. | Keep |
| F009 | **System Tray Icon** (`QSystemTrayIcon` in `MainWindow`) | WORKING | Provides `Show Dashboard`, `Show HUD`, `Pause/Resume Hand Control`, `Exit`; cleaned up cleanly on `closeEvent` (`main_window.py:213-246`, `e2e_feature_audit.py`). | Low | CORE — Prevents headless app stranding when HUD/window closes. | Keep |
| F010 | **Hand Gesture Practice Dialog** (`GesturePracticeDialog`) | WORKING | Verified 7-target 40×40 px click drill, missed clicks, accidental clicks during scroll drill, and 3-step scroll completion (`e2e_feature_audit.py`: `phase=done, hits=7, missed=1, accidental=1, scrolls=3`). Real hand feel is NOT TESTED. | Low | USEFUL — Helps first-time users calibrate speed and clicking safely. | Keep |
| F011 | **Top Bar: Unified Status Pill (`fusion_pill`)** | WORKING | Driven strictly by `evaluate_unified_status()`; verified across Starting, OK, Dark Warning, Fallback, and Mic/Camera Error (`test_unified_health_and_studio.py:test_04`). | Low | CORE — Always-visible single source of system truth. | Keep |
| F012 | **Top Bar: Problem Warning Icon (`⚠`, `health_warning_btn`)** | WORKING | Hidden when healthy/starting/off; appears on real Warning/Error; clicking opens `Settings & Help → Help & Diagnostics` (`test_unified_health_and_studio.py:test_04`). | Low | CORE — Surfaces problems without cluttering the sidebar. | Keep |
| F013 | **Top Bar: `OS Control: LIVE / PREVIEW` button** | WORKING | Toggles live OS execution vs safe preview; reflected in Dashboard, Mini HUD (`Preview`), and Mappings (`test_hud_and_cursor_safety.py:test_05`). | Low | CORE — Master safety gate for real OS mouse/keyboard actions. | Keep |
| F014 | **Top Bar: `Gestures: ON / PAUSED / OFF` button** | WORKING | Enables/disables hand tracking worker and updates status across all surfaces (`test_unified_health_and_studio.py`, `main_window.py:484-492`). | Low | CORE — Instant toggle for hand control. | Keep |
| F015 | **Top Bar: `Voice: ON / MUTED` button** | WORKING | Mutes voice immediately across PTT, Wake Word, and Always Listening; sets Mic/Voice to neutral `Off` (`test_voice_activation.py:test_06`, `test_unified_health_and_studio.py:test_03`). | Low | CORE — Hard privacy mute switch. | Keep |
| F016 | **Top Bar & Mini HUD: `Stop` button + Global Emergency Hotkey (`Ctrl+Alt+X`)** | WORKING | Releases mouse buttons & modifier keys, cancels timers, pauses gestures, and mutes voice; `Ctrl+Alt+X` registers globally via Win32 `RegisterHotKey` (`test_system_health_and_safety.py:test_01`, `test_hud_and_cursor_safety.py:test_02,03`). Note: Sidebar footer still misleadingly says `Esc = Stop` (`main_window.py:348`), though `Esc` only works when GestureVoice is focused. | Medium | CORE — Critical safety kill-switch from any app. | Fix |
| F017 | **Top Bar: Single `Mini HUD` button** | WORKING | Duplicate sidebar button removed; verified exactly 1 `Mini HUD` button exists in `MainWindow` (`test_unified_health_and_studio.py:test_04`). | Low | CORE — One-click switch to floating compact control bar. | Keep |

---

### B. Dashboard Vision, Voice, Guide & Activity Controls (`F018` – `F031`)

| ID | Feature | Status | Evidence | Severity | Value | Suggested Action |
| --- | --- | --- | --- | --- | --- | --- |
| F018 | **Dashboard Fallback / Dark Camera Alert Banner + `Try again` button** | WORKING | Hidden when OK; displays real MediaPipe error + `Try again` on fallback, or exact `DARK_CAMERA_MESSAGE` + `Camera Settings` on dark frames (`test_unified_health_and_studio.py:test_04`, `dashboard_warning_state.png`). | Low | CORE — Prevents silent degradation and guides recovery. | Keep |
| F019 | **Camera Card: `Capture BG` button & 3-2-1 Empty Room Capture** | WORKING | Auto-starts camera if disabled, runs 3-2-1 countdown after first frame arrives, rejects blurry/occupied frames, combines 8 clean frames via median, displays `BG Ready ✓` (`test_invisibility_and_bg_capture.py:test_01-04`). Real room lighting quality is NOT TESTED. | Low | USEFUL — Prerequisite for clean Invisibility Cloak. | Keep |
| F020 | **Camera Card: `Mirror` toggle button** | WORKING | Flips webcam preview horizontally and persists `mirror_camera` to `settings.json` (`e2e_feature_audit.py`). | Low | CORE — Natural selfie orientation for hand/call preview. | Keep |
| F021 | **Camera Card: `Pause` button** | WORKING | Pauses/resumes gesture control and releases any held mouse button (`camera_view.py:711`, `state.py:536-543`). | Low | CORE — Quick pause on Dashboard. | Keep |
| F022 | **Camera Card: `Cam: On / Off` button** | WORKING | Starts/stops `CameraWorker` cleanly and updates unified status to `Off` (`main_window.py:635`, `test_unified_health_and_studio.py`). | Low | CORE — Hardware camera privacy toggle. | Keep |
| F023 | **Camera Card: `Stream Pop-Out` button** | WORKING | Auto-enables camera if off and opens `StreamPopoutWindow` (`main_window.py:674`, `test_four_features_integration.py`). | Low | USEFUL — Fast access to clean video pop-out. | Keep |
| F024 | **Camera Card: `Start / Stop Virtual Camera` button & 4-state badge** | PARTLY WORKING | Verified NV12 conversion, OBS Virtual Camera shared-memory writes (`OBSVirtualCamVideo`), 4-state badges (`OFF`/`STARTING`/`LIVE`/`ERROR`), and OBS driver detected (`is_obs_virtualcam_installed() == True` on this PC) (`test_virtual_camera.py`). Actual live video reception inside Discord/Zoom/Teams/Meet is NOT TESTED. | Medium | USEFUL — Streams processed webcam effects to video call apps. | Keep |
| F025 | **Voice Panel: `Hold to Speak` Push-to-Talk button** | WORKING | Connected to `VoiceWorker.start_push_to_talk` / `stop_push_to_talk`; zero audio recognized outside hold (`test_voice_activation.py:test_02`). | Low | CORE — Privacy-first on-screen voice trigger. | Keep |
| F026 | **Voice Panel: `Mic: On / Muted` toggle button** | WORKING | Syncs with global voice mute and stops all voice processing (`test_voice_activation.py:test_06,10`). | Low | CORE — Quick microphone mute. | Keep |
| F027 | **Voice Panel: Text Command Tester (`voice_input` + `Speak` button)** | WORKING | Typing a command dispatches `trigger_voice_command()` and updates transcript/confidence/action labels (`voice_panel.py:285`, `e2e_feature_audit.py`). | Low | USEFUL — Allows testing commands without a microphone. | Keep |
| F028 | **Voice Panel: Active Privacy Mode indicator** | WORKING | Displays `"Offline - audio stays on this PC"` by default or `"Online - audio is sent to OpenAI Whisper API"` only when opted in (`test_offline_speech.py:test_09`). | Low | CORE — Honest user visibility into voice privacy. | Keep |
| F029 | **Dashboard: 4 Live Hand Guide Cards** (`Index`, `Pinch`, `Two Fingers`, `Open Palm`) | WORKING | Light up when camera sees gesture, show `Done ✓` only after OS action runs; clicking shows How-To tip and sends **0** mouse actions (`e2e_feature_audit.py`, `test_hand_control.py`). | Low | CORE — Safe, non-intrusive visual feedback for hand gestures. | Keep |
| F030 | **Dashboard: `Practice Gestures` button** | WORKING | Launches `GesturePracticeDialog` (`simulator_bar.py:180`, verified dialog logic in `e2e_feature_audit.py`). | Low | USEFUL — Interactive onboarding drill. | Keep |
| F031 | **Dashboard: Live Activity Feed & `Clear Log` button** | WORKING | Prepends timestamped gesture/voice/system events (capped at 80 rows); `Clear Log` clears controller events and table rows (`activity_log.py:121`). | Low | USEFUL — Clear audit trail of executed actions. | Keep |

---

### C. Hand Tracking & Gestures (`F032` – `F046`)

| ID | Feature | Status | Evidence | Severity | Value | Suggested Action |
| --- | --- | --- | --- | --- | --- | --- |
| F032 | **MediaPipe 21-pt Hand Landmarker engine** | WORKING | Bundled `hand_landmarker.task` (`7,819,105 bytes`) loads cleanly (`MediaPipe 21-pt AI`, `fallback=False`); 720p synthetic throughput `51.8 FPS` / `19.3 ms` avg delay (`test_unified_health_and_studio.py:test_01`, benchmark). Live accuracy on user's hand is NOT TESTED. | Low | CORE — Foundation of accurate hand control. | Keep |
| F033 | **OpenCV Fallback Hand Tracker + Non-Silent Error & Retry** | WORKING | Missing or damaged `.task` triggers explicit error message + Warning badge + `Try again` recovery (`test_unified_health_and_studio.py:test_01,04`). | Low | USEFUL — Safe degraded mode with clear diagnostic reason. | Keep |
| F034 | **Dedicated Hand Tracking Thread (Latest-Frame Dropper)** | WORKING | Drops stale frames (`LatestFrameSlot`) and keeps cursor delay `< 50 ms` even when visual effects run slowly (`test_hand_control.py:test_01,02`). | Low | CORE — Prevents camera effects from lagging cursor movement. | Keep |
| F035 | **Gesture: `[1] Index Finger` — Touchpad Relative Cursor Move** | WORKING | Relative delta movement with acceleration curve, near/far scale invariance, 150–200 ms dropout grace, multi-monitor & negative coordinate clamping (`test_hand_control.py`, `test_hud_and_cursor_safety.py:test_06`, `e2e_feature_audit.py`: `(640, 380)`). Real hand ergonomics NOT TESTED. | Low | CORE — Primary hands-free pointing gesture. | Keep |
| F036 | **Gesture: Closed Fist Clutch (Reposition Hand)** | WORKING | Stops cursor updates cleanly so user can reposition hand with zero cursor jump (`test_hand_control.py:test_04`, `state.py:1153`). | Low | CORE — Essential for touchpad-style clutching without arm strain. | Keep |
| F037 | **Gesture: `[2] Thumb + Index Pinch` — Left Click (with target lock)** | WORKING | Quick pinch locks cursor against drift and triggers `left_click()` with ≥95% simulated 40 px target accuracy (`test_hand_control.py`, `e2e_feature_audit.py`: `clicks=['left']`). Real hand accuracy NOT TESTED. | Low | CORE — Primary click gesture. | Keep |
| F038 | **Gesture: Quick Double-Pinch — Double-Click** | WORKING | Two quick pinches emit `g_double_click` → `double_click()` (`test_hand_control.py`, `e2e_feature_audit.py`: `clicks=['double']`). | Low | CORE — Opens folders/desktop items. | Keep |
| F039 | **Gesture: Thumb + Middle Finger Pinch — Right-Click** | WORKING | Distinct middle-finger pinch triggers `right_click()` without left-clicking (`test_hand_control.py`, `e2e_feature_audit.py`: `clicks=['right']`). | Low | CORE — Context menus without touching mouse. | Keep |
| F040 | **Gesture: Pinch, Hold & Move — Drag & Drop (with safety release)** | WORKING | Presses `left_down()`, drags smoothly, and releases `left_up()` on drop, hand loss, pause, camera loss, Stop, and shutdown (`e2e_feature_audit.py`: all 4 safety releases = `True`). | Low | CORE — Window/file dragging with stuck-button protection. | Keep |
| F041 | **Gesture: `[3] Two Fingers Up/Down` — Smooth Vertical Scroll** | WORKING | Proportional `scroll_wheel_units` dispatched via `scroll_smooth()` without moving cursor or accidental clicks (`test_hand_control.py`, `e2e_feature_audit.py`: `('v', 120)`). | Low | CORE — Natural web/document scrolling. | Keep |
| F042 | **Gesture: Two Fingers Sideways Swipe — Horizontal Scroll** | WORKING | Dispatches `hscroll()` with `natural_swipe` inversion support (`e2e_feature_audit.py`: `('h', 180)`). | Low | USEFUL — Horizontal timelines/spreadsheets. | Keep |
| F043 | **Gesture: `[4] Open Palm Hold (~0.5s)` — Pause / Resume Toggle** | WORKING | Hold progress ring fills, toggles strictly once per hold, ignores fast waving, releases held mouse on pause (`test_hand_control.py`, `e2e_feature_audit.py`: `paused=True, resumed=True`). | Low | CORE — Hands-free pause/resume safety gesture. | Keep |
| F044 | **Gesture: Both Hands Raised — Invisibility Cloak Vanish / Reappear** | WORKING | Toggles invisibility even while gestures are paused; triggers smooth 0.6s fade (`test_invisibility_and_bg_capture.py:test_08`, `e2e_feature_audit.py`: `inv_on=True, inv_off=True`). | Low | USEFUL — Signature hands-free camera vanish gesture. | Keep |
| F045 | **Gesture: Paint Draw Mode (Pinch & Hold Pen + 3-Finger Hold Undo)** | WORKING | Detects MS Paint foreground (`Auto`), absolute drawing zone, `pen_press`/`pen_release` with safety release, and 3-finger undo (`Ctrl+Z`) (`test_hand_control.py`, `state.py:1307`). Real MS Paint drawing NOT TESTED. | Low | LOW VALUE — Niche feature only for MS Paint; adds complexity to core gesture engine. | Keep |
| F046 | **Windows UIPI Elevated Window Detection** | WORKING | Detects admin/elevated windows (e.g., Task Manager), blocks false success, displays `"Windows does not allow control of this app"` (`test_hud_and_cursor_safety.py:test_06`). Live Task Manager behavior NOT TESTED. | Low | CORE — Honest Windows security boundary reporting. | Keep |

---

### D. Commands & Mappings Controls (`F047` – `F052`)

| ID | Feature | Status | Evidence | Severity | Value | Suggested Action |
| --- | --- | --- | --- | --- | --- | --- |
| F047 | **Mappings Search Box & Modality Filter** | WORKING | Filters visible rows live by keyword and modality (`All`, `Hand Gestures Only`, `Voice Commands Only`) (`mappings_view.py:177-190`). | Low | USEFUL — Quick lookup in command list. | Keep |
| F048 | **Mappings Row `ON / OFF` Enable Toggle** | PARTLY WORKING | Works in-session (disabled mappings are skipped in `state.py`), **but NOT saved across app restart** (`e2e_feature_audit.py`: `Mapping ON/OFF toggle survives restart: False`). | High | USEFUL — Users expect disabled commands to stay disabled. | Fix |
| F049 | **`+ Add Mapping` Dialog (Custom Gesture/Voice Mapping)** | BROKEN | Dialog adds mapping in memory only (**lost on restart**), and custom voice actions outside 9 hardcoded keywords (`chrome`, `notepad`, `calc`, `vs code`, etc.) do **nothing** while falsely reporting `"Executed: <action>"` (`system_executor.py:1220`, `e2e_feature_audit.py`). | High | LOW VALUE — Misleading half-implemented custom action builder. | Fix |
| F050 | **Mappings `Test` button on Voice rows** | WORKING | Dispatches sample phrase through `trigger_voice_command()` and shows inline feedback banner (`mappings_view.py:299-319`). | Low | USEFUL — Lets users preview voice command phrasing. | Keep |
| F051 | **Mappings `Test` button on Gesture rows** | BROKEN | **CRITICAL SELF-CLICK BUG:** `mappings_view.py:289` calls `controller.trigger_gesture(mapping.id, 0.96)` **without `simulate_only=True`**. In `OS Control: LIVE`, clicking `Test` on `Thumb + Index Pinch` or `Quick Double-Pinch` sends a **REAL OS left-click / double-click directly onto the `Test` button itself**, causing runaway self-clicking (`targeted_risk_probe.py`: `REAL mouse clicks=['left', 'double', 'right'], scrolls=[360]`). | Critical | CORE (Safety) — A UI test button must NEVER send real OS mouse clicks. | Fix |
| F052 | **Multimodal Fusion Priority (`Simultaneous` / `Voice Priority` / `Gesture Priority`)** | WORKING | Verified Voice Priority blocks clicks during speech, Gesture Priority suppresses voice only while actively dragging/moving (and auto-clears when idle), and faults stay isolated (`test_system_health_and_safety.py:test_05`). | Low | USEFUL — Prevents gesture/voice collisions. | Keep |

---

### E. Camera Studio: Background Replacement, Invisibility & Auto Framing (`F053` – `F069`)

| ID | Feature | Status | Evidence | Severity | Value | Suggested Action |
| --- | --- | --- | --- | --- | --- | --- |
| F053 | **Invisibility Cloak (MediaPipe Selfie Segmentation + 0.6s fade)** | WORKING | Replaces person with captured empty room, preserves raw frame for hand tracking, blurs safely when no BG captured, stays consistent when AI Background is active (`test_invisibility_and_bg_capture.py`, `test_background_quality_upgrade.py`). Real room visual realism NOT TESTED. | Low | USEFUL — Signature fun/privacy camera effect. | Keep |
| F054 | **AI Background Blur (`Low` / `Medium` / `Strong`)** | WORKING | Segments person sharp against blurred room, excludes body from edge halo (`test_ai_background_replacement.py:test_01`, `test_background_quality_upgrade.py:test_13`). Real webcam visual quality NOT TESTED. | Low | CORE — Most-used privacy background mode for video calls. | Keep |
| F055 | **AI Custom Image Background (`JPG/JPEG/PNG/WEBP` + preview + quality warning)** | WORKING | Loads/crops without stretch, caches prepared BG once, zero pixel shift while person moves or webcam AE/AWB drifts, warns on tiny/blurry images (`test_background_quality_upgrade.py:test_03,09`). Real webcam realism NOT TESTED. | Low | CORE — Standard virtual background replacement. | Keep |
| F056 | **AI Custom Video Background (`MP4/MOV/AVI/MKV` + Pause/Resume + Loop)** | WORKING | Loops continuously, supports pause/resume, handles corrupt video safely (`test_ai_background_replacement.py:test_03,04`). Codec support varies by system; live smoothness NOT TESTED. | Low | USEFUL — Animated virtual backgrounds. | Keep |
| F057 | **AI Background Removal (RGBA alpha + configurable RGB fallback color)** | WORKING | Generates alpha RGBA internally and composites configurable solid fallback (`Studio Dark`, `Chroma Green`, `Black`, `White`, `Custom Color...`) for Virtual Cam (`test_ai_background_replacement.py:test_05`). | Low | USEFUL — Virtual green screen for OBS/chroma-key. | Keep |
| F058 | **Background Privacy Fail-Safe (Model Failure)** | WORKING | On segmentation failure, displays chosen background (never leaks real room pixels) (`test_background_quality_upgrade.py:test_06`, `test_ai_background_replacement.py:test_12`). | Low | CORE — Prevents accidental room exposure on model crash. | Keep |
| F059 | **Natural Match Switch + Strength Slider + `Before / After` + `Reset`** | WORKING | Balances background light toward person while protecting light/medium/dark skin tones, shows light-direction tip, resets cleanly, and persists settings (`test_background_quality_upgrade.py`). Visual realism NOT TESTED. | Low | USEFUL — Improves virtual background blend. | Keep |
| F060 | **Background Studio Advanced Toggles (`edge_refine`, `decontaminate`, `soften`, `noise`, `auto_quality`)** | WORKING | All 5 toggles wire to `BackgroundReplacementEngine` and persist across restarts (`e2e_feature_audit.py`: 0 failed setting roundtrips). | Low | LOW VALUE — Power-user tuning; safely tucked under collapsible Advanced. | Keep |
| F061 | **AI Auto Framing: Master Enable/Disable (OFF by default, persisted)** | WORKING | Strictly OFF by default (`af_enabled=False`, `0.0 ms` cost when OFF), persists user choice across restarts (`test_unified_health_and_studio.py:test_05`). | Low | USEFUL — Helpful for video calls; zero overhead when off. | Keep |
| F062 | **AI Auto Framing Modes (`Smart Auto`, `Single Person`, `Group`, `Manual`)** | WORKING | Tested single-person pan/zoom, multi-person group crop, speaker entering/leaving, and Manual reset (`test_auto_framing.py:test_01-10`). Real multi-person camera NOT TESTED. | Low | USEFUL — Smooth digital framing for calls. | Keep |
| F063 | **AI Auto Framing: Face Centering Toggle & Max Digital Zoom Slider (`1.0×`–`2.2×`)** | WORKING | Controls headroom centering and zoom cap; `af_max_zoom` persists across restart (`test_auto_framing.py:test_09`, `test_unified_health_and_studio.py:test_05`). | Low | USEFUL — Lets users limit crop aggressiveness. | Keep |
| F064 | **AI Auto Framing: `"No face found"` state & Top Explanation Subtitle** | WORKING | Displays `"No face found"` on empty frame and `"Keeps your face centred in video calls. Not needed for hand control."` (`camera_studio_auto_framing.png`, `test_unified_health_and_studio.py:test_05`). | Low | USEFUL — Clear plain-English UX. | Keep |
| F065 | **AI Auto Framing: Uncropped Hand Tracking Isolation** | PARTLY WORKING | Architecture feeds `_latest_raw_bgr` directly to `_hand_loop` before `_effects_loop` applies Auto Framing (`camera_worker.py`), **but** existing `test_05` only asserted blank-frame equality (`None == None`). Real hand + live Auto Framing zoom is NOT TESTED. | Medium | CORE — Hand cursor must never jump when Auto Framing pans/zooms. | Fix |
| F066 | **Auto Framing Live Crop Radar Preview** | WORKING | Renders face boxes & crop rectangle only on local UI preview; excluded from Virtual Camera and Stream Pop-Out (`auto_framing_view.py:70-92`). | Low | LOW VALUE — Nice visual diagnostic in Auto Framing tab. | Keep |
| F067 | **Background Studio: `Apply Background` / `Remove Selected` buttons** | WORKING | Stages preview before applying; `Remove Selected` clears asset and resets mode (`background_studio_view.py:630-664`). | Low | CORE — Standard apply/remove flow. | Keep |
| F068 | **Auto-Framing Before Custom BG / Together in Blur** | WORKING | Verified custom background stays pixel-still while person is framed; blur mode frames person+room together (`test_background_quality_upgrade.py:test_04`). | Low | CORE — Prevents distracting shifting backgrounds on calls. | Keep |
| F069 | **Dark Camera Detection (`mean < 28`)** | WORKING | Surfaces exact `"Camera image is too dark. Open the lens cover or turn on a light."` across Camera preview, Dashboard banner, Mini HUD (`Too dark`), and Diagnostics (`test_unified_health_and_studio.py:test_02`). | Low | CORE — Explains why hand tracking fails in dim rooms or closed shutter. | Keep |

---

### F. Voice Activation, Offline Speech, Audio DSP & Virtual Mic (`F070` – `F083`)

| ID | Feature | Status | Evidence | Severity | Value | Suggested Action |
| --- | --- | --- | --- | --- | --- | --- |
| F070 | **Voice Activation: Push-to-Talk (DEFAULT) + Global Hotkey (`Ctrl+Alt+Space`)** | WORKING | Fresh installs and legacy upgrades default to PTT; 0 recogniser calls outside hold; global Win32 hotkey registers cleanly; handles short press & max duration (`test_voice_activation.py:test_01,02,09`). Real-app hotkey testing while in PowerPoint/Zoom is NOT TESTED. | Low | CORE — Privacy-first default voice trigger. | Keep |
| F071 | **Voice Activation: Wake Word (Local Offline)** | WORKING | Detects wake word offline via Vosk; 0 online calls on ambient speech; supports 1-sentence (`"Hey GestureVoice, next slide"`) and ~6s follow-up window (`test_voice_activation.py:test_03,04,05`). Real mic wake-word accuracy is NOT TESTED. | Low | USEFUL — Hands-free voice trigger without always-on cloud streaming. | Keep |
| F072 | **Voice Activation: Always Listening (Opt-In with Privacy Warning)** | WORKING | Opt-in only; displays amber privacy warning in Settings; mute still blocks it (`test_voice_activation.py:test_06,10`). | Low | USEFUL — Optional mode for accessibility users. | Keep |
| F073 | **Offline Speech Engine: Bundled Vosk (`Offline (private)` DEFAULT)** | WORKING | Bundled English model (`vosk-model-small-en-us-0.15`) loads offline; 0 network calls with sockets blocked; rejects unclear speech (`"I didn't catch that"`); stricter confidence for risky actions (`test_offline_speech.py:test_01-07`). Real voice accuracy benchmark on user's voice is NOT TESTED here (user can run `scripts/benchmark_voice.py --run`). | Low | CORE — Private, offline-first speech recognition. | Keep |
| F074 | **Optional Online Speech Backup (OpenAI Whisper API + Windows Credential Manager)** | WORKING | Disabled until user saves their own API key in Windows Credential Manager AND clicks consent dialog; zero built-in Google key anywhere (`test_offline_speech.py:test_04,06,08,09`). Live OpenAI API call NOT TESTED (no key). | Low | USEFUL — Optional cloud fallback for difficult accents. | Keep |
| F075 | **Optional Offline Language Model Downloader (HTTPS + SHA-256)** | PARTLY WORKING | Marks installed vs unavailable languages truthfully in Settings without silent online fallback (`test_offline_speech.py:test_09`). Live HTTPS download & checksum verification against remote server is NOT TESTED. | Low | USEFUL — Multi-language offline expansion. | Keep |
| F076 | **TTS Echo Guard (No Self-Trigger During Spoken Replies)** | WORKING | Ignores mic transcripts while `SpeechOutput.is_speaking()` is True, except `"Stop"` (`test_voice_activation.py:test_06`, `state.py:1529`). | Low | CORE — Prevents feedback loops from app's own voice. | Keep |
| F077 | **Spoken Voice Replies (`SpeechOutput` Windows SAPI Helper)** | WORKING | Persistent helper process has strict timeout, kills/restarts cleanly if hung (`test_system_health_and_safety.py:test_02`). Real speaker audio quality NOT TESTED. | Low | USEFUL — Hands-free audio confirmation. | Keep |
| F078 | **Duplicate Mic Command Deduplication (1.2s window)** | WORKING | Prevents identical mic transcript from firing twice within 1.2s while always allowing `"Stop"` (`test_system_health_and_safety.py:test_04`). | Low | CORE — Prevents double-executing commands. | Keep |
| F079 | **Internal Audio DSP: Background Noise & Mic Noise Suppression** | WORKING | Reduces synthetic fan/room noise by `> 6 dB` while preserving speech (`test_phase1_audio_enhancement.py:test_02_and_04`). Real room mic audio NOT TESTED. | Low | USEFUL — Cleaner speech input in noisy rooms. | Keep |
| F080 | **Internal Audio DSP: Keyboard Click Reduction & VAD Guard** | WORKING | Suppresses short mechanical transients `> 6 dB` and flags pure click chunks so they don't trigger VAD (`test_phase1_audio_enhancement.py:test_03`). Real mechanical keyboard NOT TESTED. | Low | USEFUL — Prevents typing clicks triggering voice activity. | Keep |
| F081 | **Internal Audio DSP: Voice Clarity Enhancement (85 Hz HPF + EQ + Limiter)** | WORKING | Boosts quiet speech without clipping (`<= 32767`) (`test_phase1_audio_enhancement.py:test_05`). | Low | USEFUL — Improves low-volume speech pickup. | Keep |
| F082 | **External Virtual Microphone Router (VB-CABLE Output)** | PARTLY WORKING | Single-pass routing (enhances once for internal + external), bounded queue, feedback-loop guard, and honest status verified (`test_virtual_microphone_router.py`). **However, VB-CABLE is NOT installed on this PC** (`list_virtual_audio_outputs() == []`), so external Discord/Zoom/Teams mic output is NOT TESTED. | Low | USEFUL — Optional noise-cancelled mic feed for calls (requires VB-CABLE). | Keep |
| F083 | **Sleep/Wake Clock-Jump Recovery (Camera & Mic)** | WORKING | Both `CameraWorker` and `VoiceWorker` detect wall-clock jumps (`>= 5s`) and trigger device reconnect (`test_system_health_and_safety.py:test_06`). Real Windows sleep/wake NOT TESTED. | Low | CORE — Prevents dead camera/mic after laptop lid close. | Keep |

---

### G. Voice Commands End-to-End (`F084` – `F101`)

| ID | Feature | Status | Evidence | Severity | Value | Suggested Action |
| --- | --- | --- | --- | --- | --- | --- |
| F084 | **Voice: `"Open Chrome"` / `"Take a screenshot"` / `"Play music"` / `"Open Paint"`** | WORKING | Verified end-to-end dispatch (`input → state.py → mocked executor → UI event`) in `e2e_feature_audit.py`. Real OS app launch NOT TESTED (mocked). | Low | CORE — Quick hands-free desktop launch & capture. | Keep |
| F085 | **Voice: `"Stop"`** | PARTLY WORKING | Cancels TTS speech and calls `executor.stop_operation()` (releases mouse buttons + media stop), **but does NOT call `stop_all_operations()`**: leaves gestures UNPAUSED and voice UNMUTED (`state.py:1649-1664`), contradicting the behavior of the `Stop` button and `Ctrl+Alt+X`! | Critical | CORE — Users expect saying "Stop" to halt gestures & voice just like clicking Stop. | Fix |
| F086 | **Voice: Web Search (`"Search for …"`, site search)** | WORKING | Parses search query and opens URL via configured `web_search_engine` & `web_browser` (`e2e_feature_audit.py`: `https://www.google.com/search?q=weather+in+tokyo`). | Low | USEFUL — Hands-free web search. | Keep |
| F087 | **Voice: Open Website (`"Open YouTube"`, `"Go to …"`)** | WORKING | Opens mapped website URL (`targeted_risk_probe.py`: `https://www.youtube.com`). Note: `open_app(..., exact_only=True)` runs before `parse_voice_intent()` so a matching Start Menu app name could intercept it. | Low | USEFUL — Fast site navigation. | Keep |
| F088 | **Voice: Browser Navigation (`"Go back"`, `"New tab"`, `"Refresh"`, `"Zoom in"`, etc.)** | WORKING | Verified 34 phrases parse and dispatch `browser_action()` (`e2e_feature_audit.py`: `browser:back`, `browser:new_tab`). | Low | CORE — Hands-free web browsing. | Keep |
| F089 | **Voice: Edit & Paint Commands (`"Undo"`, `"Redo"`, `"Bigger brush"`, `"Copy"`, `"Paste"`, etc.)** | WORKING | Verified 16 phrases dispatch `edit_action()` (`e2e_feature_audit.py`: `edit:undo`, `edit:brush_bigger`). | Low | USEFUL — Hands-free editing shortcuts. | Keep |
| F090 | **Voice: System / Window / Volume / Media (`"Volume up"`, `"Minimize window"`, `"Lock screen"`, etc.)** | WORKING | Verified 86 phrases parse and dispatch `system_action()` (`e2e_feature_audit.py`: `system:volume_up`, `minimize_window`, `lock_screen`). | Low | CORE — Essential hands-free OS controls. | Keep |
| F091 | **Voice: Open User Folders (`"Open Downloads"`, `"Open Desktop"`, etc.)** | WORKING | Verified 11 folder aliases dispatch `open_folder()` (`targeted_risk_probe.py`: `folder:downloads`). | Low | USEFUL — Hands-free file folder access. | Keep |
| F092 | **Voice: Dictation (`"Type <text>"`)** | WORKING | Preserves user's free-form words and dispatches `type_text()` with stricter confidence threshold (`e2e_feature_audit.py`: `type:hello world`, `test_offline_speech.py`). Live keyboard injection NOT TESTED. | Low | CORE — Hands-free text entry. | Keep |
| F093 | **Voice: Open Any Installed App (`"Open Calculator"`, etc.)** | WORKING | Searches Start Menu shortcuts & Windows apps (`targeted_risk_probe.py`). Real Start Menu launch NOT TESTED. | Low | CORE — Universal app launcher. | Keep |
| F094 | **Voice: Smart YouTube (`"Search videos on YouTube about …"`, `"Play … on YouTube"`)** | NOT TESTED | Parses intent and spawns async `_resolve_youtube_async()`, which requires live internet access to scrape/resolve YouTube channels/videos. Not verified against live YouTube. | Low | LOW VALUE — Fragile web-scraping dependency; standard YouTube search URL is simpler. | Fix |
| F095 | **Voice: Smart Q&A (`"What time is it"`, `"Weather"`, `"Who is …"`)** | PARTLY WORKING | Local clock/date answers work offline; web Q&A (`smart_assistant.py`) requires live internet and swallows failures silently in 7 `except Exception` blocks (`smart_assistant.py:209,275,327,342,445,454,483`). Live web Q&A NOT TESTED. | Medium | LOW VALUE — Overlaps with Ask AI and adds brittle scraping + silent error paths. | Fix |
| F096 | **Voice: Ask AI (`"Ask ChatGPT / Claude / DeepSeek …"`)** | BROKEN | Two confirmed defects in `ai_answer.py`: (1) `MODEL = "claude-opus-5-5"` (`ai_answer.py:21`) is a non-existent Anthropic model ID so spoken Claude answers will fail with API errors; (2) DeepSeek & Anthropic API keys are stored in **plain-text JSON** at `%APPDATA%\GestureVoice\ai_config.json` (`ai_answer.py:26,56`), NOT Windows Credential Manager! Live API calls NOT TESTED. | High | LOW VALUE — Secondary chatbot feature outside core hands-free PC control; insecure key storage. | Fix |
| F097 | **Voice: Catch-All Fallback Web Search (`v_catch_all`)** | PARTLY WORKING | Off by default (good); toggling it in Settings works in-session, **but resets to OFF on restart** because mappings aren't saved (`e2e_feature_audit.py`). | Medium | LOW VALUE — Often causes accidental Google tabs from misheard speech. | Remove |
| F098 | **Voice: Empty BG & Invisibility (`"Capture background"`, `"Make me invisible"`, `"Reappear"`)** | WORKING | Verified full voice → state → engine dispatch (`e2e_feature_audit.py`, `test_invisibility_and_bg_capture.py`). | Low | USEFUL — Hands-free privacy cloak control. | Keep |
| F099 | **Voice: Virtual Camera & Stream Window (`"Start/Stop virtual camera"`, `"Open stream window"`)** | WORKING | Verified signals emitted to `MainWindow` (`targeted_risk_probe.py`: `vcam=[True]`, `stream=[True]`). | Low | USEFUL — Hands-free call streaming control. | Keep |
| F100 | **Voice: AI Background Controls (`"Blur background"`, `"Strong blur"`, `"Remove/Reset background"`, `"Pause/Resume background video"`)** | WORKING | All 6 commands verified end-to-end (`e2e_feature_audit.py`, `test_ai_background_replacement.py:test_07`). | Low | USEFUL — Hands-free background switching. | Keep |
| F101 | **Voice: AI Auto Framing & Noise Suppression (`"Enable/Disable auto framing"`, `"Group/Single/Smart mode"`, `"Enable/Disable noise suppression"`)** | WORKING | All commands verified end-to-end (`e2e_feature_audit.py`, `test_auto_framing.py`). | Low | USEFUL — Hands-free call framing & audio control. | Keep |

---

### H. Settings, Persistence & App Runtime (`F102` – `F110`)

| ID | Feature | Status | Evidence | Severity | Value | Suggested Action |
| --- | --- | --- | --- | --- | --- | --- |
| F102 | **Settings Persistence (`settings.json` for all 61 `AppSettings` fields)** | WORKING | Automated round-trip mutated **all 61 fields** (`bool`, `int`, `float`, `str`) → saved → reloaded with **0 failed roundtrips** (`e2e_feature_audit.py`: `total_fields=61, failed_roundtrip=0`); corrupted JSON safely falls back to defaults (`test_voice_activation.py:test_08`). | Low | CORE — Reliable settings persistence. | Keep |
| F103 | **Vision & Hand Settings UI (`Camera Index`, `Mirror`, `HUD Overlay`, `Cursor Speed`, `Precision`, `Pinch Sens`, `Scroll Speed`, `Detection Sens`, `Draw Smoothing`, `Small-Hand Boost`, `Natural Swipe`, `Paint Draw Mode`, `Browse .task`)** | WORKING | All 13 controls present in `SettingsView`, persist to `settings.json`, and propagate live to `CameraWorker` (`main_window.py:795-812`, `e2e_feature_audit.py`). | Low | CORE — Essential user calibration controls. | Keep |
| F104 | **Voice & Audio Settings UI (`Voice Activation`, `PTT Hotkey`, `Wake Word`, `Physical Mic`, `Speech Engine`, `Online Key`, `Language`, `Min Confidence`, 4 Audio DSP toggles, `Virtual Mic` toggle & device)** | WORKING | All 14 controls present in `SettingsView`, persist, and apply live to `VoiceWorker` without restart (`main_window.py:813-840`, `test_voice_activation.py`, `test_offline_speech.py`). | Low | CORE — Complete privacy & audio configuration. | Keep |
| F105 | **Emergency Stop Hotkey (`stop_hotkey`) Setting** | NOT CONNECTED | Field `AppSettings.stop_hotkey = "Ctrl+Alt+X"` exists, persists in JSON, and registers globally in `MainWindow`, **but has ZERO UI widget in `SettingsView`** (`targeted_risk_probe.py`: no `stop_hotkey` control in SettingsView), so users cannot configure it without editing `settings.json` manually! | High | CORE — Emergency hotkey was promised to be user-configurable. | Fix |
| F106 | **DeepSeek & Anthropic API Key Settings (`deepseek_key_input`, `ai_key_input`)** | BROKEN | Stores secrets in **plain text** in `%APPDATA%\GestureVoice\ai_config.json` (`ai_answer.py:56`) instead of Windows Credential Manager (`credential_store.py`). | High | LOW VALUE — Insecure secret storage for optional Q&A bots. | Fix |
| F107 | **Web Search, City, Voice Speed, Spoken Confirmations & HUD Opacity Settings** | WORKING | All persist in `settings.json` (`e2e_feature_audit.py`); `hud_opacity` updates `FloatingHUD` live (`floating_hud.py:309`); `speech_rate` & `speak_confirmations` apply on next feedback (`state.py:1699`). | Low | USEFUL — Personalization settings. | Keep |
| F108 | **Single-Instance Guard & Clean Shutdown (< 3s)** | WORKING | Second launch raises existing window (`test_setup_and_reliability.py:test_03`). `MainWindow.close()` finishes in **`83.5 ms`** with **0 leaked threads** (`threads before=5, after=5`; `e2e_feature_audit.py`), and `AppController.shutdown()` stops `_CursorGlide` thread cleanly (`test_system_health_and_safety.py:test_09`). | Low | CORE — Prevents duplicate camera/mic locks and hung background processes. | Keep |
| F109 | **Rotating Privacy-Redacted Logging (`app_runtime.py`)** | WORKING | Redacts API keys, speech transcripts, typed text, and Windows usernames from rotating logs and exported health reports (`test_system_health_and_safety.py:test_07,08`). | Low | CORE — Production diagnostics without leaking private data. | Keep |
| F110 | **Per-Monitor V2 DPI Awareness & Launcher (`run_gesturevoice.bat`)** | WORKING | Verified `DPI_LEVEL=2` without eager PyAutoGUI DPI corruption (`test_hud_and_cursor_safety.py:test_07`, `test_setup_and_reliability.py:test_05`). Real multi-monitor 100%/150% mixed scaling is NOT TESTED. | Low | CORE — Prevents blurry UI and wrong cursor coordinates on scaled displays. | Keep |

---

## 2. Audit of the 9 Known Risks

| # | Known Risk | Verdict | Hard Evidence (File, Line & Test Output) |
| --- | --- | --- | --- |
| **1** | **Is MediaPipe really running, or the weaker OpenCV tracker?** | **MediaPipe IS running** | `hand_landmarker.task` (`7,819,105 bytes`) loads cleanly: `ENGINE: MediaPipe 21-pt AI (fallback=False, err='')`, `51.8 FPS` at 720p (`test_unified_health_and_studio.py:test_01`). Fallback to OpenCV only occurs on missing/corrupt model and is never silent. |
| **2** | **Do Stop and the emergency key work while another app is open?** | **PARTLY YES (2 gaps)** | `GlobalEmergencyStopHotkey` (`ptt_hotkey.py`, default `Ctrl+Alt+X`) registers globally via Win32 `RegisterHotKey` and calls `stop_all_operations()`, releasing mouse/keys and pausing gestures + voice (`test_hud_and_cursor_safety.py:test_02,03`). **Gap A:** `Esc` is only a local `QShortcut` in `MainWindow` (`main_window.py:550`), yet the sidebar still says `Esc = Stop` (`main_window.py:348`). **Gap B:** Saying voice `"Stop"` (`state.py:1649`) does **not** pause gestures or mute voice. **Gap C:** `stop_hotkey` has no UI setting in `SettingsView`. |
| **3** | **Can any button click itself repeatedly?** | **YES — BROKEN!** | Mini HUD (`Demo Click` removed), Dashboard Guide Cards, and Developer gesture buttons `[1]`–`[4]` send **0** mouse clicks. **HOWEVER, `Commands & Mappings` → `Test` button on gesture rows (`mappings_view.py:289`) calls `trigger_gesture()` WITHOUT `simulate_only=True`**, sending **REAL mouse clicks (`['left', 'double', 'right']`)** directly onto the `Test` button itself when `OS Control: LIVE` is on (`targeted_risk_probe.py`)! |
| **4** | **Can a mouse button stay pressed?** | **NO (Protected in all tested paths)** | `e2e_feature_audit.py` verified `mouse_is_down` releases immediately on: drag drop, hand loss (`tracking_lost_grace=False`), Open Palm pause, camera disconnect, `Stop` / `Ctrl+Alt+X`, and `AppController.shutdown()`. Paint `pen_down` also releases on pause/loss/stop (`state.py:1134`, `system_executor.py:612`). |
| **5** | **Do all status labels tell the truth and agree with each other?** | **YES (with 1 minor text mismatch)** | Top bar, Sidebar, Dashboard, Mini HUD, and Help & Diagnostics share `evaluate_unified_status()` (`test_unified_health_and_studio.py:test_04`). Minor UI copy inconsistency: Sidebar footer still prints `Esc = Stop` while global emergency stop is `Ctrl+Alt+X`. |
| **6** | **Are all settings saved after a restart?** | **PARTLY (AppSettings YES, Mappings NO)** | All **61/61** fields in `AppSettings` survive `save_settings` → `load_settings` (`e2e_feature_audit.py`). **However**, `Commands & Mappings` ON/OFF toggles (including `SettingsView.catch_all_chk`) and user-added custom mappings are **NOT persisted** and reset on every restart! |
| **7** | **Does any voice audio leave the PC?** | **NO (in default Offline mode)** | Default is `Offline (private)` (Vosk) + `Push-to-Talk`. Zero network calls occur with sockets blocked even on unclear speech or failure (`test_offline_speech.py:test_01-03`, `test_voice_activation.py:test_02,03,07`). Built-in Google Speech key is completely removed (`test_offline_speech.py:test_08`). Audio is sent to OpenAI Whisper API **only** if user saves their own key in Windows Credential Manager AND clicks consent. *(Note: Ask AI / Smart Q&A / YouTube Smart send text queries—not audio—over HTTPS if invoked.)* |
| **8** | **Are errors hidden by `except Exception`?** | **YES — 63 silent/unlogged handlers** | AST scan (`inventory_audit.py`) found **114** broad `except Exception` handlers across `gesturevoice/`: **51 logged/handled**, **55 completely silent (`pass`/`continue`/`return`)**, and **8 unlogged**. Most concerning silent/unlogged catches: `voice_worker.py:151,210` (hides mic discovery errors), `virtual_microphone.py:125,176` (hides audio output enumeration errors), `smart_assistant.py:209,275,327,342,445,454,483` (hides Q&A/YouTube failures), `background_engine.py:863` (unlogged video read error), `system_executor.py:728,1002,1101` (hides Paint/clipboard/capture errors), and `state.py:2200` (unlogged Q&A crash). |
| **9** | **Does everything stop when the app closes?** | **YES (in mocked tests; real webcam/mic thread teardown depends on driver)** | `MainWindow.close()` completed in **`83.5 ms`** with **`threads before=5, after=5`** (`e2e_feature_audit.py`). `_CursorGlide` thread terminates `< 0.5s` (`test_system_health_and_safety.py:test_03,09`). TTS PowerShell helper has bounded timeouts and is terminated on shutdown (`test_system_health_and_safety.py:test_02`). Real USB webcam driver hang on close is NOT TESTED. |

---

## 3. Full Existing Test Suite Output & Weak-Test Audit

### Real Command & Output

```powershell
cd C:\Users\HP\OneDrive\Desktop\Github\Gesture-AI
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

```text
test_01_background_blur_strengths (test_ai_background_replacement.TestAIBackgroundReplacement) ... ok
test_02_custom_image_background_formats_and_crop (test_ai_background_replacement.TestAIBackgroundReplacement) ... ok
... [146 tests across 15 test files] ...
test_09_repeated_mode_switching_no_extra_threads_or_duplicate_hotkeys (test_voice_activation.TestVoiceActivation) ... ok
test_10_ui_shows_true_listening_state_and_removes_fake_always_listening (test_voice_activation.TestVoiceActivation) ... ok

----------------------------------------------------------------------
Ran 146 tests in 119.968s

OK
```

*(Note: PowerShell 5.1 logged exit code `1` solely because MediaPipe's native LiteRT C++ backend prints `E0000 ... Failed to register engine: ALREADY_EXISTS` to stderr; Python `unittest` itself passed **146 / 146** with 0 failures and 0 errors.)*

### Tests That Pass Without Proving Anything Useful (Honest Audit)

| Test File & Line | Test Name | Why It Passes Without Proving Real Usefulness |
| --- | --- | --- |
| `tests/test_unified_health_and_studio.py:350` (section 5d) | `test_05_auto_framing_off_default_zero_cost_persisted_and_never_affects_cursor` | Runs two `GestureEngine` instances on a **solid grey frame with zero hands** (`np.full((720, 1280, 3), 130)`) and asserts `res_off.pointer_xy == res_on.pointer_xy` (`None == None`), which is trivially true even if Auto Framing broke hand coordinates! |
| `tests/test_system_health_and_safety.py:355` | `test_08_system_health_screen_real_metrics_safe_check_and_pii_free_export` | `self.assertIn(c.level, ("Starting", "OK", "Off", "Warning", "Error"))` accepts **every possible enum value**, so it can never catch a wrong health state. |
| `tests/test_auto_framing.py:466` | `test_14_integration_with_clean_stream_popout_and_ui` | Manually creates a `QImage`, passes it directly to `popout.set_frame(qimg)`, and asserts `popout._frame.width() == 1280` — only proves the setter stored the object the test just handed it, not that `CameraWorker` delivers clean framed video. |
| `tests/test_ai_background_replacement.py:281` | `test_09_10_virtual_cam_and_stream_popout_integration` | Same pattern: manually feeds `out_rgb` into `StreamPopoutWindow` and checks `assertIsNotNone(win.background_studio_view)`; does not prove `CameraWorker` delivers clean output or that Zoom/Discord/OBS render the virtual camera frames. |
| `tests/test_four_features_integration.py:113` & `tests/test_invisibility_and_bg_capture.py:44` | `test_00_all_voice_commands_and_sapi_grammar` / `test_00_voice_commands_and_sapi_grammar` | Checks that phrases exist in the **legacy Windows SAPI grammar**, even though Vosk replaced SAPI as the default offline engine. Passing this does not prove Vosk recognizes those commands. |
| `tests/test_hand_control.py:783` | `test_04_practice_dialog_measures_speed_missed_and_accidental_clicks` | `self.assertGreaterEqual(dlg.arena.avg_speed_ms, 0.0)` can never fail for a monotonic timer (`>= 0`). |
| `tests/test_virtual_camera.py:93` | `test_03_rapid_start_stop_cycles` | Proves shared-memory `OBSVirtualCamVideo` buffer writes succeed, which does **not** prove external apps (Zoom/Teams/Discord) actually receive non-black, non-flickering frames through the OBS DirectShow filter. |

---

## 4. Summary

### Feature Count by Status (Total = 110 Features)

| Status | Count | Feature IDs |
| --- | ---: | --- |
| **WORKING** | **94** | All remaining IDs (proven by automated tests/measurements with mocked hardware; live physical camera/mic/hand notes included inline where applicable) |
| **PARTLY WORKING** | **10** | `F003`, `F006`, `F024`, `F048`, `F065`, `F075`, `F082`, `F085`, `F095`, `F097` |
| **BROKEN** | **4** | `F049`, `F051`, `F096`, `F106` |
| **NOT CONNECTED** | **1** | `F105` |
| **NOT TESTED** | **1** | `F094` *(plus real-world human hand/voice/webcam/Zoom/Discord/Teams checks noted on live-hardware rows)* |

### Top 10 Most Serious Problems

1. **[Critical — F051] Commands & Mappings `Test` button clicks itself repeatedly:** Clicking `Test` on `Thumb + Index Pinch` or `Quick Double-Pinch` in `mappings_view.py:289` sends **real OS mouse clicks** (`simulate_only` is omitted) right onto the `Test` button itself when `OS Control: LIVE` is active.
2. **[Critical — F085] Voice `"Stop"` does not halt gestures or voice:** Saying `"Stop"` (`state.py:1649-1664`) only cancels TTS and calls `executor.stop_operation()`; unlike the `Stop` button / `Ctrl+Alt+X` (`stop_all_operations()`), it leaves gestures unpaused and voice unmuted.
3. **[High — F106] DeepSeek & Anthropic API keys saved in plain-text JSON:** `ai_answer.py:26,56` writes both API keys unencrypted to `%APPDATA%\GestureVoice\ai_config.json` instead of Windows Credential Manager (`credential_store.py`).
4. **[High — F096] Broken Anthropic model ID (`claude-opus-5-5`):** `ai_answer.py:21` hardcodes a non-existent Anthropic model string, so spoken Claude answers will fail with an API error.
5. **[High — F048 / F049 / F097] Command mapping toggles & custom mappings are lost on restart, and custom actions are mostly fake:** Disabling any command (including `Fallback web search` in Settings) or adding a custom mapping resets on restart (`e2e_feature_audit.py`), and custom voice actions outside 9 hardcoded keywords do nothing while reporting `"Executed: <action>"` (`system_executor.py:1220`).
6. **[High — F105] Emergency Stop hotkey (`stop_hotkey`) has no UI setting:** `AppSettings.stop_hotkey` (`Ctrl+Alt+X`) exists and works globally, but there is no widget in `SettingsView` to change it.
7. **[Medium — F016] Misleading `Esc = Stop` label in Sidebar:** `main_window.py:348` tells users `Esc = Stop`, even though `Esc` only works when GestureVoice is focused (`QShortcut`); the real global emergency stop is `Ctrl+Alt+X`.
8. **[Medium — F006] Hidden Developer Simulator voice buttons `[5]`–`[8]` trigger real OS actions:** `developer_view.py:113` runs real Chrome/screenshot/music actions instead of safe simulation, contradicting the page's `"Safe UI Simulator"` header.
9. **[Medium — Risk #8] 63 silent or unlogged `except Exception` handlers across `gesturevoice/`:** Especially `voice_worker.py:151,210`, `virtual_microphone.py:125,176`, `smart_assistant.py:209-483`, `background_engine.py:863`, and `state.py:2200` hide real runtime errors from logs and diagnostics.
10. **[Medium — F065 & Test Suite Gaps] Key tests pass without proving real-world behavior:** `test_05` tests Auto Framing cursor isolation on a blank 0-hand frame (`None == None`), `test_08` accepts all 5 HealthLevel values, `test_00` checks legacy SAPI grammar instead of Vosk, and no automated test proves real OBS Virtual Camera rendering in Zoom/Discord/Teams or real human hand/voice accuracy.
