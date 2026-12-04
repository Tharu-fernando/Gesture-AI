# GestureVoice — AI-Based Hands-Free Computer Control System

A full-stack Python desktop application built with **PySide6**, **OpenCV**, **MediaPipe**, **SpeechRecognition / Windows SAPI**, **sounddevice**, and **PyAutoGUI** that lets you control your computer using **hand gestures** and **voice commands** working together.

## Features

| Your Action | System Response |
|---|---|
| **Show your index finger** | Smoothly moves the mouse cursor across your screen |
| **Pinch thumb & index finger** | Performs a left mouse click (debounced) |
| **Move two fingers upward** | Scrolls up (and downward to scroll down) |
| **Show an open palm (hold ~0.5s)** | Safely pauses or resumes gesture control |
| **Say "Open Chrome"** | Launches Google Chrome |
| **Say "Take a screenshot"** | Captures the desktop to `~/Pictures/GestureVoice Screenshots/` |
| **Say "Play music"** | Opens Spotify / Windows Media Player & toggles playback |
| **Say "Stop"** | Stops the current operation / pauses media playback |
| **Slide two fingers left / right** | Scrolls sideways (the first movement locks up/down vs left/right) |
| **Say "Search for …"** | Web search in your browser, e.g. "Search YouTube for lo-fi music", "Google weather tomorrow" |
| **Say "Open YouTube" / "Go to …"** | Opens a website (YouTube, Gmail, GitHub, Wikipedia, … or any spoken domain) |
| **Say "Go back" / "New tab" / "Refresh" / "Scroll down"** | Browses the active browser window |
| **Say "Tell me today's weather using ChatGPT"** | Opens ChatGPT with that question and submits it (also "Ask ChatGPT …", "Ask Claude …", "… with Perplexity", "Ask AI …") |
| **Spoken answers** | AI questions are also answered by Claude (with live web search) and read aloud by the Windows voice. Say "Stop" to interrupt. Set up in **Settings → Web Search & Browsing**: paste an Anthropic API key (stored only in `%APPDATA%\GestureVoice`) or set `ANTHROPIC_API_KEY`; add your city for weather. Usage is billed to that key. |
| **Say "Open Paint"** | Opens MS Paint; Draw Mode gestures switch on while Paint is the active window |
| **Say "Open <any app>"** | Launches any installed app found in your Start menu ("Open Spotify", "Open Word", "Open Calculator", "Open Settings"), no mapping needed |
| **Say anything else** | Phrases that aren't a command ("Today's weather", "Cricket score", "Who won the World Cup") open a live Google search in Chrome. Questions are also answered aloud when an Anthropic API key is set. Turn off in **Settings → Web Search & Browsing** if background talk opens tabs. |

### Draw Mode (MS Paint)

Active automatically while Paint is the foreground window (Settings → Paint Draw Mode: Auto / Always on / Off).

| Gesture | Action |
|---|---|
| Point (index finger) | Move the pen without drawing |
| Pinch thumb + index **and hold** while moving | Draw (pen down) — open your fingers to lift the pen |
| Hold three fingers up (~0.4 s) | Undo last stroke (Ctrl+Z) |
| Two fingers | Scroll / pan the canvas |
| Open palm (hold) | Pause / resume (also lifts the pen) |

Voice in Paint: "Undo", "Redo", "Bigger brush", "Smaller brush", "Save drawing".

### Small / Far-Away Hands

**Settings → Small Hands → Small-Hand Boost** (on by default) re-runs MediaPipe detection on a zoomed crop
whenever the full frame finds no hand, so children's hands or users sitting far from the webcam are tracked.

### Architecture Highlights

- **Dual-Engine Vision Hand Tracking** ([gesture_engine.py](gesturevoice/services/gesture_engine.py)):
  - **Built-in OpenCV Local Hand Tracker**: Works immediately out-of-the-box with zero external downloads, rendering live hand contour & fingertip overlays.
  - **MediaPipe 21-Point HandLandmarker AI**: Automatically activates if `gesturevoice/assets/hand_landmarker.task` is present (or selected in **Settings → MediaPipe Model → Browse .task...**), rendering the full 21-point hand skeleton.
- **Dual-Engine Voice Command Listener** ([voice_worker.py](gesturevoice/services/voice_worker.py)):
  - Captures real-time 16 kHz microphone audio via `sounddevice` with live waveform visualization and adaptive Voice Activity Detection (VAD).
  - Runs **Offline Windows SAPI** (`Microsoft Speech Recognizer` loaded with your exact GestureVoice command grammar) with automatic fallback to **Google Speech Recognition**.
- **Real OS Automation Executor** ([system_executor.py](gesturevoice/services/system_executor.py)):
  - Executes low-latency cursor movement, clicks, scrolling, Chrome launch, PNG screenshots, media controls, and common custom app/volume voice commands.
  - Includes a 1-click **`OS Control: LIVE / PREVIEW`** safety switch in the top bar and an **`Esc`** emergency stop shortcut.
- **Full Control Dashboard + Mini Floating HUD**:
  - Switch seamlessly between the full dashboard and a draggable, translucent, always-on-top Mini HUD pill.

## Quick Start

Requires **Python 3.12** (MediaPipe does not yet support every newer Python release) on Windows.

From the project folder:

```powershell
# 1. Create a virtual environment (use the full path to python.exe if it isn't on PATH)
python -m venv .venv

# 2. Install dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Run
.\.venv\Scripts\python.exe main.py
```

After the first setup, only step 3 is needed.

## Optional: Upgrade to MediaPipe 21-Point Neural Hand Tracking

Download Google's official `hand_landmarker.task` model from:
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`

Save it to `gesturevoice/assets/hand_landmarker.task` (or select it via **Settings & Calibration → MediaPipe Model → Browse .task...**). GestureVoice will immediately switch to 21-point MediaPipe neural tracking!
