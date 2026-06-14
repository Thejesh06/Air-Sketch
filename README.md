# AirSketch

AirSketch is a real-time air drawing application that uses OpenCV and MediaPipe for hand gesture detection. Draw in the air using just your index finger — no mouse, no touch screen needed.

## Features

- **Real-time Drawing** — Draw in the air using your index finger as a brush.
- **Pen-Lift Gesture** — Bring your thumb close to your index finger to lift the pen and start a new stroke.
- **Color Selection** — Choose from Blue, Green, Red, and Yellow via the on-screen toolbar.
- **Clear Canvas** — Reset the canvas instantly using the CLEAR button.
- **Save Canvas** — Press `s` to save your drawing as a PNG to the `saved_sketches/` folder.
- **Hand Landmark Visualization** — MediaPipe's 21-point hand skeleton is overlaid on the live feed.

## Tech Stack

- **OpenCV** — Webcam capture, frame rendering, and drawing
- **MediaPipe** — Real-time hand landmark detection (21 keypoints)
- **NumPy** — Canvas array management

## Architecture

The app is structured into three classes:

| Class | Responsibility |
|---|---|
| `GestureDetector` | Wraps MediaPipe; returns fingertip & thumb coordinates per frame |
| `Canvas` | Manages stroke storage (list of deques), color selection, rendering, and saving |
| `AirSketch` | Orchestrator — runs the main loop and connects the webcam, detector, and canvas |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python AirSketch.py
```

| Key | Action |
|---|---|
| `s` | Save canvas to `saved_sketches/` |
| `q` | Quit the application |

## How It Works

1. Each webcam frame is passed to MediaPipe, which returns 21 normalized hand landmark coordinates.
2. **Landmark 8** (index fingertip) acts as the drawing cursor.
3. **Landmark 4** (thumb tip) acts as the pen-lift trigger — when the vertical distance between thumb and index is below a threshold, a new stroke segment begins.
4. Strokes are stored as a **list of deques** — each deque is one continuous stroke. Breaking between strokes prevents lines from connecting across gaps when you reposition your hand.
5. Press `s` at any time to save the current canvas as a timestamped PNG.
