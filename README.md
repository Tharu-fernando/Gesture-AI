# GestureVoice — AI-Based Hands-Free Computer Control System (Frontend)

A modern Python desktop frontend built with **PySide6** and **OpenCV**, designed to control a computer using **hand gestures** and **voice commands** working together.

## What's Included (Frontend Phase)

- **Live OpenCV Webcam Viewport** (`gesturevoice/services/camera_worker.py` & `camera_view.py`)
  - Real-time threaded webcam capture with FPS counter, resolution indicator, mirror toggle, and HUD reticle overlay.
  - Graceful animated standby screen if no webcam is attached or in use.
- **Voice Command Engine Panel** (`voice_panel.py`)
  - Real-time animated audio waveform visualizer, live transcript card, confidence bar, microphone mute toggle, and custom phrase tester.
- **Interactive AI Simulator** (`simulator_bar.py`)
  - 1-click triggers (plus keyboard shortcuts `1–8`) for every core gesture and voice command:
    - **Gestures**: Index Finger (Move cursor), Thumb + Index Pinch (Mouse click), Two Fingers Upward (Scroll up), Open Palm (Pause/Resume gesture control)
    - **Voice**: `"Open Chrome"`, `"Take a screenshot"`, `"Play music"`, `"Stop"`
    - **Camera + Voice Fusion Demo**: Simulates pointing + voice screenshot simultaneously.
- **Full Control Dashboard + Toggleable Mini Floating HUD** (`main_window.py` & `floating_hud.py`)
  - Switch seamlessly between the full dashboard and a sleek, draggable, always-on-top Mini HUD pill.
- **Commands & Mappings Manager** (`mappings_view.py`)
  - Search, filter, enable/disable, test, and add new gesture or voice mappings.
- **Settings & Calibration View** (`settings_view.py`)
  - Camera index selector, mirror orientation, gesture sensitivity, cursor smoothing, voice language, wake word guard, fusion coordination mode, and Mini HUD opacity.

## Quick Start

```powershell
cd C:\Users\tharu\.gemini\antigravity\scratch\gesturevoice
.\.venv\Scripts\python.exe main.py
```

Or install into any Python environment:

```powershell
pip install -r requirements.txt
python main.py
```

## Connecting Your AI Backend Later

All UI components communicate through the central signal bus in `gesturevoice/state.py` (`AppController`). When you are ready to build the backend:

1. **Hand Tracking (MediaPipe + OpenCV)**: Run inference on frames inside `CameraWorker` (or a dedicated vision worker) and call `controller.trigger_gesture(gesture_id, confidence)`.
2. **Speech Recognition (Whisper / SpeechRecognition / Vosk)**: Run a microphone listener thread and call `controller.trigger_voice_command(transcript, confidence)`.
3. **OS Automation (PyAutoGUI / pynput / subprocess)**: Subscribe to `controller.gesture_detected` and `controller.voice_command_detected` to execute real mouse movement, clicks, scrolling, app launching, and screenshots.
