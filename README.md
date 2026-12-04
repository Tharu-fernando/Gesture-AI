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

```powershell
cd C:\Users\tharu\.gemini\antigravity\scratch\gesturevoice
.\.venv\Scripts\python.exe main.py
```

## Optional: Upgrade to MediaPipe 21-Point Neural Hand Tracking

Download Google's official `hand_landmarker.task` model from:
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`

Save it to `gesturevoice/assets/hand_landmarker.task` (or select it via **Settings & Calibration → MediaPipe Model → Browse .task...**). GestureVoice will immediately switch to 21-point MediaPipe neural tracking!
