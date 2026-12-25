# GestureVoice — Hands-Free Computer Control & AI Webcam Studio (Windows)

A Windows desktop application built with **Python 3.12**, **PySide6**, **OpenCV**, **MediaPipe**, **Vosk**, and **sounddevice** for hands-free mouse control, private offline voice commands, AI background replacement, and OBS Virtual Camera streaming.

## Privacy First (Default Behaviour)
- **Offline Speech Recognition by Default:** Speech runs **100% locally on your PC** using bundled **Vosk** (`vosk-model-small-en-us-0.15`). No microphone audio leaves your computer unless you explicitly enable optional online backup and enter your own API key (stored in **Windows Credential Manager**, never in plain text or logs).
- **Push-to-Talk by Default:** Voice is **not** always listening on a fresh install. Hold **`Ctrl+Alt+Space`** (or the on-screen button) to speak, or switch to offline **Wake Word** (`"Hey GestureVoice"`) in Settings.
- **Fail-Closed Background Privacy:** If AI background segmentation fails, GestureVoice shows only your chosen background or a privacy fallback — never your unmasked real room.
- **Privacy-Safe Logs:** Rotating diagnostic logs are stored in `%APPDATA%\GestureVoice\logs` and never log speech transcripts, typed text, or API keys.

## Hand Gestures (Touchpad-Style Relative Control)
| Hand Gesture | Action |
|---|---|
| **Index Finger** | Moves the mouse cursor smoothly across all monitors (slow = precise, fast = crosses screen) |
| **Fist (Clutch)** | Freezes cursor so you can reposition your hand with zero jump |
| **Thumb + Index Pinch** | Left click; two quick pinches = double-click; pinch, hold & move = drag & drop |
| **Thumb + Middle Pinch** | Right-click (context menu) |
| **Two Fingers Up / Down / Sideways** | Smooth vertical or horizontal scroll (locks axis, never clicks) |
| **Open Palm (hold ~0.5 s)** | Safely pauses or resumes hand control (with visual progress ring) |
| **Both Hands Raised** | Toggles Invisibility Cloak reappear |

### Paint Draw Mode (MS Paint)
Activates automatically while MS Paint is focused (*Settings → Paint Draw Mode*): point to hover, pinch & hold to draw, hold 3 fingers (~0.4 s) to Undo (`Ctrl+Z`), open palm to pause/lift pen.

## Mini Floating HUD & Safety Controls
- **Non-focus-stealing compact pill** that stays on top without taking keyboard focus from Chrome, Word, PowerPoint, or Zoom.
- **Expandable (`▾`)**, **draggable** (position saved and clamped to visible screens), and **fades when your cursor passes nearby** while keeping **Pause** and **Stop** clear and usable.
- **Global Emergency Stop (`Ctrl+Alt+X` by default, configurable):** Works while *any* app is focused — immediately releases all held mouse buttons and **pauses** hand control until you explicitly resume.
- **System Tray Icon:** Always available with **Show Dashboard**, **Show HUD**, **Pause / Resume**, and **Exit** so the app never runs without visible controls.
- **1-Click `OS Control: LIVE / PREVIEW`** switch in the top bar for safe testing.

## Voice Commands (Offline Vosk)
- **System & Apps:** `"Open Chrome"`, `"Open <any installed app>"`, `"Take a screenshot"`, `"Play music"`, `"Volume up / down"`, `"Mute"`, `"Stop"`.
- **Browser & Editing:** `"Go back"`, `"New tab"`, `"Refresh"`, `"Scroll down"`, `"Undo"`, `"Redo"`, `"Search for …"`.
- **Webcam & Studio:** `"Capture background"`, `"Invisible mode"`, `"Reappear"`, `"Blur background"`, `"Remove background"`, `"Reset background"`, `"Start virtual camera"`, `"Open stream window"`, `"Enable Auto Framing"`.

## AI Webcam Studio & Audio
- **AI Background Studio:** Background Blur (Low/Medium/Strong), Custom Image (JPG/PNG/WEBP), Custom Looping Video (MP4/MOV), Remove Background (RGBA + solid fallback), **Natural Match** linear-light balancing with light/medium/dark skin protection, **Before / After** preview, and automatic slow-PC quality scaling.
- **AI Auto Framing:** Single Person, Group, Smart Auto, and Manual framing modes (applied before custom backgrounds so custom images stay still).
- **Empty Background Capture & Invisibility Cloak:** 3-2-1 empty-room capture + smooth vanish/reappear.
- **Virtual Camera & Clean Stream Pop-Out:** Streams clean 720p video (zero HUD overlays, right-way-round text/person) to Discord, Zoom, Google Meet, Microsoft Teams, and OBS Studio via **OBS Virtual Camera** (requires free OBS Studio installed once; OBS does not need to stay open).
- **Real-Time Audio Enhancement & Virtual Microphone:** Background noise suppression, keyboard click reduction, voice clarity, and optional routing to **VB-CABLE** (`CABLE Input` → `CABLE Output`).

## Quick Start (Windows, Python 3.12 Required)
1. Install **Python 3.12** from [python.org](https://www.python.org/downloads/release/python-31210/) (check *"Add python.exe to PATH"*).
2. Double-click **`run_gesturevoice.bat`** (automatically creates `.venv` with Python 3.12, installs `requirements.txt`, verifies imports, and launches GestureVoice).

Or from PowerShell:
```powershell
.\.venv\Scripts\python.exe main.py
```
For reproducible exact versions, install from `requirements.lock.txt`:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

## Known Limits & Troubleshooting
- **Elevated Windows Apps (Task Manager, UAC, Admin PowerShell):** Windows User Interface Privilege Isolation (UIPI) blocks standard apps from sending simulated mouse clicks to elevated windows. GestureVoice detects this and displays **`"Windows does not allow control of this app"`** rather than faking success. (GestureVoice intentionally does not run as Administrator.)
- **Camera In Use / Not Opening:** Close other apps using your physical webcam, or switch Discord/Zoom to **`OBS Virtual Camera`** so GestureVoice owns the physical camera and shares the processed feed.
- **Missing Models / First-Run Check:** On startup, GestureVoice checks your webcam, microphone, `gesturevoice/assets/hand_landmarker.task`, and `gesturevoice/assets/vosk-model-small-en-us-0.15/` and explains how to fix any missing component.
- **Startup Errors & Logs:** If GestureVoice cannot start, it displays a readable error dialog and saves logs to `%APPDATA%\GestureVoice\logs\gesturevoice.log`. Run `run_gesturevoice.bat --console` to inspect live console output.
