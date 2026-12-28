"""Constants, kept in one place."""

from pathlib import Path

APP_NAME = "Tenfold"

# Camera
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FRAME_RATE = 30
PREFERRED_CAMERAS = ("FaceTime", "MacBook")
AVOIDED_CAMERAS = ("iPhone", "iPad", "Desk View")  # phones and tablets acting as webcams
PERMISSION_WAIT_S = 60.0  # macOS fails every open while its permission dialog is showing
OPEN_RETRY_S = 1.0
OPEN_DELAY_S = 0.2  # lets the window draw before opening blocks the main thread
FIRST_FRAME_TIMEOUT_S = 10.0
STALL_TIMEOUT_S = 3.0
READ_RETRY_S = 0.05
CLOSE_TIMEOUT_S = 2.0

# Window
WAIT_KEY_MS = 5
MESSAGE_S = 2.0
IDLE_REDRAW_S = 0.25
FPS_SPAN_S = 1.0
INFERENCE_SMOOTHING = 0.1  # share of each new timing in the number shown in the debug overlay

# Hand model
MODEL_PATH = Path(__file__).parent / "assets" / "hand_landmarker.task"
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Hand detection
MAX_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.4  # 0.5 missed more close-up hands
MIN_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
