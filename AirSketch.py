import cv2 # type: ignore
import numpy as np # type: ignore
import mediapipe as mp # type: ignore
from collections import deque
from datetime import datetime
from pathlib import Path

SAVE_DIR = Path(__file__).parent / "saved_sketches"
SAVE_DIR.mkdir(exist_ok=True)

# --- Constants ---
STROKE_MAXLEN      = 512
PEN_LIFT_THRESHOLD = 50
TOOLBAR_HEIGHT     = 65

# Button regions: (x1, y1, x2, y2)
BTN_CLEAR  = (40,  1, 140, TOOLBAR_HEIGHT)
BTN_BLUE   = (160, 1, 255, TOOLBAR_HEIGHT)
BTN_GREEN  = (275, 1, 370, TOOLBAR_HEIGHT)
BTN_RED    = (390, 1, 485, TOOLBAR_HEIGHT)
BTN_YELLOW = (505, 1, 600, TOOLBAR_HEIGHT)

COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]

BUTTONS = [
    (BTN_CLEAR,  (0, 0, 0),     "CLEAR",  49),
    (BTN_BLUE,   (255, 0, 0),   "BLUE",   185),
    (BTN_GREEN,  (0, 255, 0),   "GREEN",  298),
    (BTN_RED,    (0, 0, 255),   "RED",    420),
    (BTN_YELLOW, (0, 255, 255), "YELLOW", 520),
]


class GestureDetector:
    """Wraps MediaPipe Hands to extract fingertip and thumb coordinates."""

    def __init__(self):
        self._hands = mp.solutions.hands.Hands(
            max_num_hands=1, min_detection_confidence=0.7
        )
        self._draw        = mp.solutions.drawing_utils
        self._connections = mp.solutions.hands.HAND_CONNECTIONS

    def process(self, frame):
        """
        Detect hand in frame (BGR). Draws landmarks onto frame in-place.
        Returns (index_tip, thumb_tip) as pixel tuples, or None if no hand found.
        """
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None

        handslms  = result.multi_hand_landmarks[0]
        self._draw.draw_landmarks(frame, handslms, self._connections)

        landmarks = [(int(lm.x * 640), int(lm.y * 480)) for lm in handslms.landmark]
        return landmarks[8], landmarks[4]  # index fingertip, thumb tip

    def close(self):
        self._hands.close()


class Canvas:
    """Manages stroke storage, color selection, rendering, and the paint window."""

    def __init__(self):
        self._color_index = 0
        self._strokes     = [[deque(maxlen=STROKE_MAXLEN)] for _ in range(4)]
        self._indices     = [0, 0, 0, 0]

        self._window = np.zeros((800, 700, 3)) + 255
        self._draw_toolbar(self._window)
        cv2.namedWindow('Paint', cv2.WINDOW_AUTOSIZE)

    def _draw_toolbar(self, img):
        for (x1, y1, x2, y2), color, label, tx in BUTTONS:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (tx, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)

    def handle(self, center, thumb):
        """Route fingertip position to pen-lift, toolbar action, or draw."""
        if thumb[1] - center[1] < PEN_LIFT_THRESHOLD:
            self.new_stroke()
        elif center[1] <= TOOLBAR_HEIGHT:
            self._handle_toolbar(center[0])
        else:
            self._strokes[self._color_index][self._indices[self._color_index]].appendleft(center)

    def _handle_toolbar(self, x):
        if   BTN_CLEAR[0]  <= x <= BTN_CLEAR[2]:  self.clear()
        elif BTN_BLUE[0]   <= x <= BTN_BLUE[2]:   self._color_index = 0
        elif BTN_GREEN[0]  <= x <= BTN_GREEN[2]:  self._color_index = 1
        elif BTN_RED[0]    <= x <= BTN_RED[2]:    self._color_index = 2
        elif BTN_YELLOW[0] <= x <= BTN_YELLOW[2]: self._color_index = 3

    def new_stroke(self):
        """Break the current stroke so points don't connect across gaps."""
        for i in range(4):
            self._strokes[i].append(deque(maxlen=STROKE_MAXLEN))
            self._indices[i] += 1

    def clear(self):
        self._strokes = [[deque(maxlen=STROKE_MAXLEN)] for _ in range(4)]
        self._indices = [0, 0, 0, 0]
        self._window[TOOLBAR_HEIGHT + 2:, :, :] = 255

    def render(self, frame):
        """Draw all stored strokes onto both the webcam frame and the paint window."""
        self._draw_toolbar(frame)
        for i, strokes in enumerate(self._strokes):
            for stroke in strokes:
                pts = list(stroke)
                for k in range(1, len(pts)):
                    if pts[k - 1] is None or pts[k] is None:
                        continue
                    cv2.line(frame,        pts[k - 1], pts[k], COLORS[i], 2)
                    cv2.line(self._window, pts[k - 1], pts[k], COLORS[i], 2)

    def show(self):
        cv2.imshow("Paint", self._window)

    def save(self, path):
        cv2.imwrite(str(path), self._window)
        print(f"Canvas saved → {path}")


class AirSketch:
    """Main application — connects webcam, gesture detector, and canvas."""

    def __init__(self):
        self._cap      = cv2.VideoCapture(0)
        self._detector = GestureDetector()
        self._canvas   = Canvas()

        if not self._cap.isOpened():
            raise RuntimeError("Could not open webcam.")

    def run(self):
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break

            frame  = cv2.flip(frame, 1)
            result = self._detector.process(frame)

            if result:
                center, thumb = result
                cv2.circle(frame, center, 3, (0, 255, 0), -1)
                self._canvas.handle(center, thumb)
            else:
                self._canvas.new_stroke()

            self._canvas.render(frame)
            cv2.imshow("Output", frame)
            self._canvas.show()

            key = cv2.waitKey(1)
            if key == ord('q'):
                break
            if key == ord('s'):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self._canvas.save(SAVE_DIR / f"airsketch_{timestamp}.png")

    def close(self):
        self._cap.release()
        self._detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = AirSketch()
    try:
        app.run()
    finally:
        app.close()
