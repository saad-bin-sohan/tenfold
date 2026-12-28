"""Hand detection. The only module that imports MediaPipe."""

import contextlib
import hashlib
import os
import sys
import tempfile
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from tenfold import config

# MediaPipe is imported where it is used: it is slow to load, and everything else can then
# import HandObservation without it.
if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult


@dataclass(frozen=True)
class HandObservation:
    handedness: str  # "Left" | "Right", the user's real hand
    score: float  # handedness score
    image_px: np.ndarray  # (21, 2) pixels in the unmirrored frame
    world: np.ndarray  # (21, 3) metres


class Detector(Protocol):
    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[HandObservation]: ...
    def close(self) -> None: ...


class ModelError(Exception):
    """The model file cannot be used. The message says how to get a good copy."""


def model_problem(path: Path = config.MODEL_PATH) -> str | None:
    """Why the hand model cannot be used and how to get a good copy, or None if it is fine."""
    if path.is_file():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == config.MODEL_SHA256:
                return None
        what = "does not match its checksum"
    else:
        what = "is missing"
    return (
        f"hand model {what}: {path}\n"
        f'        download it with: curl -fL -o "{path}" {config.MODEL_URL}\n'
        f"        expected SHA-256: {config.MODEL_SHA256}"
    )


@contextlib.contextmanager
def hidden_native_logs(hide: bool = True) -> Generator[None]:
    """Drop what native code writes to stderr inside the block, unless the block fails.

    MediaPipe logs straight to file descriptor 2 and ignores the usual environment variables.
    Not on Windows: its DLL has its own C runtime, which would keep using the handle that
    redirecting closes.
    """
    if not hide or sys.platform == "win32":
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    failed = True
    with tempfile.TemporaryFile() as sink:
        os.dup2(sink.fileno(), 2)
        try:
            yield
            failed = False
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            if failed:
                sink.seek(0)
                os.write(2, sink.read())


def observations(result: HandLandmarkerResult, width: int, height: int) -> list[HandObservation]:
    """MediaPipe's result for a `width` x `height` frame, in the app's own terms.

    The frame must not be mirrored: MediaPipe's "Left" and "Right" are then the user's own hands.
    """
    found = zip(result.handedness, result.hand_landmarks, result.hand_world_landmarks, strict=True)
    return [
        HandObservation(
            handedness=categories[0].category_name,
            score=categories[0].score,
            image_px=np.array([(p.x, p.y) for p in landmarks], float) * (width, height),
            world=np.array([(p.x, p.y, p.z) for p in world], float),
        )
        for categories, landmarks, world in found
    ]


class HandDetector:
    """Finds up to two hands in each frame of a video."""

    def __init__(self, path: Path = config.MODEL_PATH, *, quiet: bool = True) -> None:
        if problem := model_problem(path):
            raise ModelError(problem)
        self._quiet = quiet
        self._last_ms = -1
        with hidden_native_logs(quiet):
            from mediapipe.tasks.python import BaseOptions, vision

            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=config.MAX_HANDS,
                min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_hand_presence_confidence=config.MIN_PRESENCE_CONFIDENCE,
                min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[HandObservation]:
        """The hands in an unmirrored BGR frame."""
        import mediapipe as mp

        # MediaPipe rejects a time that is not later than the one before.
        self._last_ms = max(timestamp_ms, self._last_ms + 1)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._last_ms)
        return observations(result, frame_bgr.shape[1], frame_bgr.shape[0])

    def close(self) -> None:
        with hidden_native_logs(self._quiet):
            self._landmarker.close()
