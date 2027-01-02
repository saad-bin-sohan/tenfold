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

# Reports and photos
REPORT_FOLDER = Path("reports")  # under the folder the app is started from
REPORT_DELAY_S = 3.0  # time to get back into a pose before a report is taken again
MAX_TOTAL = 5 * MAX_HANDS

# Which fingers are raised. A finger's ratio is |tip - wrist| / |middle joint - wrist| in 3D;
# the thumb gets a probability from a small network. Both switch on and off at different values.
FINGER_RAISED = 1.20  # for the first reading of a hand
FINGER_ON = 1.22
FINGER_OFF = 1.18
THUMB_MODEL_PATH = Path(__file__).parent / "assets" / "thumb_model.json"
THUMB_RAISED = 0.5
THUMB_ON = 0.6
THUMB_OFF = 0.4
FLAT_THUMB_MAX_BEND_DEG = 60.0  # an open hand with a thumb straighter than this counts it

# Following hands
MATCH_LIMIT = 0.25  # share of the frame width a wrist may move between two frames
CONFIRM_S = 0.1  # a new hand counts once it has been seen this long
GRACE_S = 0.3  # a hand that goes missing keeps its count this long
SIDE_VOTE_S = 1.0  # Left or Right is the majority over this long

# Smoothing: how far back the readings of a finger are compared, by level
SMOOTHING_LEVELS = {"off": 0.0, "light": 0.1, "balanced": 0.2, "strong": 0.4}  # seconds
DEFAULT_SMOOTHING = "balanced"
STABLE_PERCENT = 70  # share of those readings that must agree before a finger flips
MIN_READINGS = 2  # compared even when they are further apart than the level says

# Choosing with fingers
MENU_DWELL_S = 1.2
RESULT_DWELL_S = 1.5
GAP_S = 0.5  # updates further apart mean nobody was watching: holds restart and clocks wait

# Games
ROUNDS = 10
HIT_POINTS = 100
SPEED_POINTS = 100  # on top for an instant answer, shrinking to none at the time limit
GET_READY_S = 1.5  # time to lower the hand that chose the game
ROUND_RESULT_S = 1.0  # a round's points stay up this long before the next one

# Show me
ROUND_LIMIT_S = 8.0
MATCH_HOLD_S = 0.8

# Math
LEVEL_DWELL_S = 1.2
EASY_LIMIT_S = 10.0
HARD_LIMIT_S = 15.0
ANSWER_HOLD_S = 1.0
ANSWER_SHOWN_S = 1.5  # after time runs out, the answer stays up this long

# Rock Paper Scissors
RPS_WINS = 3  # rounds won that take a match; ties do not count
BEAT_S = 0.7  # how long each of "3", "2", "1" and "GO!" stays up
SAMPLE_FROM_S = 0.25  # the player's move is read from this long after "GO!" comes up
SAMPLE_TO_S = 0.65  # until this long after
AGREEING_PERCENT = 50  # share of those frames that must show the same move
NEXT_ROUND_S = 2.0  # what a round showed stays at least this long

# Sound. The recipes of the instruments are in audio/sounds.py, with the sample rate.
AUDIO_BLOCK = 256  # samples per callback: 5 ms
MAX_VOICES = 48
REPLAY_FADE_S = 0.005  # a string struck again drops its old note this fast, without a click
DEFAULT_VOLUME = 0.8
VOLUME_STEP = 0.1  # per press of - or =
STRING_GAIN = 0.5  # a hard strum of six strings then stays clear of the soft clipping
NYLON_GAIN = 0.4  # nylon notes come out 2 dB stronger: this evens them with steel

# The layout of the instruments is measured on a picture of this size and scaled to the real one.
LAYOUT_WIDTH = 1280
LAYOUT_HEIGHT = 720

# Strumming, in layout pixels
STRUM_FRESH_S = 0.1  # a fingertip's last position must be newer than this
STRUM_MIN_MOVE = 4.0  # less is a hand held still
STRUM_MAX_MOVE = LAYOUT_HEIGHT / 2  # more is a hand that jumped
STRING_REARM = 10.0  # a fingertip leaves a string by this much before striking it again
STRING_RETRIGGER_S = 0.09
STROKE_GAP_S = 0.15  # strikes closer together than this belong to one stroke
LOUDNESS_FLOOR = 0.3
LOUDNESS_SPEED = 2500.0  # pixels per second that add the rest of the loudness

# Guitar and ukulele screens
GUITAR_TYPES = ("steel", "nylon")  # the kinds of strings a guitar can have
HANDS = ("Right", "Left")  # the hand that strums; the usual one first
GUITAR_STRING_TOP = 368.0
GUITAR_STRING_BOTTOM = 532.0
UKULELE_STRING_TOP = 390.0
UKULELE_STRING_BOTTOM = 510.0
STRING_END = 1000.0  # the strings run from the left edge to here
FIST_MUTE_S = 0.15  # a fist resting this long on the strings stops them
FIST_MUTE_MARGIN = 60.0  # its wrist may be this far outside them
MUTE_FADE_S = 0.06
VIBRATION_PX = 14.0  # how far the loudest string swings at first
GUITAR_RING_S = 0.6  # the swing dies away with this time constant
UKULELE_RING_S = 0.4
VIBRATION_HZ = 7.0  # how fast the waves on it travel, slow enough to see at 30 FPS
