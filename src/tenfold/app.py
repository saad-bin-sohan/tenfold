"""The window and the main loop."""

import contextlib
import logging
import math
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from tenfold import config, macos
from tenfold.camera import (
    Camera,
    CameraController,
    Status,
    camera_by_index,
    choose_camera,
    list_cameras,
    open_camera_source,
    open_video_source,
    permission_help,
)
from tenfold.detector import Detector, HandDetector, ModelError
from tenfold.tracking import HandState, Tracker
from tenfold.ui import hud, skeleton, theme

log = logging.getLogger(__name__)


class Display(Protocol):
    def show(self, image: np.ndarray) -> None: ...
    def read_key(self) -> int: ...
    def is_open(self) -> bool: ...
    def set_fullscreen(self, on: bool) -> None: ...
    def close(self) -> None: ...


class Window:
    """The only code that calls OpenCV's window functions."""

    def __init__(self, title: str) -> None:
        self.title = title
        self._seen_visible = False
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, config.FRAME_WIDTH, config.FRAME_HEIGHT)
        self._mac = macos.adjust_window(title) if sys.platform == "darwin" else None

    def show(self, image: np.ndarray) -> None:
        cv2.imshow(self.title, image)

    def read_key(self) -> int:
        return cv2.waitKey(config.WAIT_KEY_MS)

    def is_open(self) -> bool:
        try:
            visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False
        if visible:
            self._seen_visible = True
            return True
        # Some systems never report visibility, and macOS calls a minimised window invisible.
        return not self._seen_visible or (self._mac is not None and self._mac.is_minimized())

    def set_fullscreen(self, on: bool) -> None:
        mode = cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.title, cv2.WND_PROP_FULLSCREEN, mode)

    def close(self) -> None:
        cv2.destroyAllWindows()


def screen_text(
    status: Status, camera: str, reason: str, platform: str = sys.platform
) -> tuple[str, list[str], str]:
    """Title, lines and key hint for the screen shown instead of the camera picture."""
    retry = "C  try again or switch camera      Q  quit"
    if status is Status.WAITING:
        asks = "macOS is asking whether Terminal may use the camera."
        return "Allow camera access, then wait", [asks], "Q  quit"
    if status is Status.STOPPED:
        return "Camera stopped. Press C to try another", [reason], retry
    if status is Status.FAILED:
        return "Can't use the camera", [*permission_help(platform), "", reason], retry
    return "Starting camera", [camera], "Q  quit"


class App:
    def __init__(
        self,
        camera: CameraController,
        window: Display,
        *,
        detector: Detector | None = None,
        mirror: bool = True,
        debug: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera = camera
        self.window = window
        self.mirror = mirror
        self.debug = debug
        self.fullscreen = False
        self.skeleton_only = False
        self._detector = detector
        self._tracker = Tracker()
        self._state = HandState()  # the hands as of the camera frame on screen
        self._inference_ms: float | None = None
        self._clock = clock
        self._fps = hud.FpsMeter()
        self._message = ""
        self._message_until = 0.0
        self._status = camera.status
        self._frame: np.ndarray | None = None  # the camera frame on screen
        self._drawn_at = -math.inf  # minus infinity means "redraw now"

    def run(self) -> None:
        self.camera.start(self._clock())
        try:
            while self.step():
                pass
        finally:
            self.camera.close()
            self.window.close()

    def step(self) -> bool:
        """One turn of the loop: draw, read a key, let the camera move on. False to quit."""
        now = self._clock()
        self._draw(now)
        key = self.window.read_key()
        if key >= 0 and not self.handle_key(key, now):
            return False
        if not self.window.is_open():
            return False
        self.camera.poll(now)
        if self.camera.status is not self._status:
            self._status = self.camera.status
            self._drawn_at = -math.inf
            if self._status is Status.LIVE:
                self._say(f"Camera: {self.camera.name}", now)
        return True

    def handle_key(self, key: int, now: float) -> bool:
        """Act on a key press. False means quit."""
        pressed = chr(key).lower() if key < 128 else ""
        if pressed == "q":
            return False
        if pressed == "f":
            self.fullscreen = not self.fullscreen
            self.window.set_fullscreen(self.fullscreen)
        elif pressed == "v":
            self.mirror = not self.mirror
            self._say(f"Mirror {'on' if self.mirror else 'off'}", now)
        elif pressed == "s":
            self.skeleton_only = not self.skeleton_only
            self._say(f"Skeleton view {'on' if self.skeleton_only else 'off'}", now)
        elif pressed == "c":
            if not self.camera.switch(now):
                self._say("No other camera found", now)
        elif pressed == "d":
            self.debug = not self.debug
        elif pressed in ("[", "]"):
            self._change_smoothing(1 if pressed == "]" else -1, now)
        self._drawn_at = -math.inf
        return True

    def compose(self, frame: np.ndarray | None, now: float) -> np.ndarray:
        if frame is None:
            text = screen_text(self.camera.status, self.camera.name, self.camera.reason)
            image = hud.status_screen(*text)
        else:
            if self.skeleton_only:
                image = np.full_like(frame, theme.BACKGROUND)
            else:
                image = cv2.flip(frame, 1) if self.mirror else frame.copy()
            for hand in self._state.hands:
                skeleton.draw_hand(
                    image,
                    hand.observation.image_px,
                    hand.side,
                    raised=hand.raised,
                    mirrored=self.mirror,
                )
            hud.total(image, self._state.total)
        if self.debug:
            size = "no picture" if frame is None else f"{frame.shape[1]} x {frame.shape[0]}"
            lines = [f"FPS {self._fps.value(now):.1f}"]
            if frame is not None and self._inference_ms is not None:
                lines.append(f"inference {self._inference_ms:.1f} ms")
            lines += [size, self.camera.name, f"mirror {'on' if self.mirror else 'off'}"]
            hud.debug_panel(image, lines)
        if self._message:
            hud.message(image, self._message)
        return image

    def _say(self, message: str, now: float) -> None:
        self._message, self._message_until = message, now + config.MESSAGE_S
        self._drawn_at = -math.inf

    def _change_smoothing(self, step: int, now: float) -> None:
        levels = list(config.SMOOTHING_LEVELS)
        wanted = levels.index(self._tracker.smoothing) + step
        self._tracker.smoothing = levels[max(0, min(wanted, len(levels) - 1))]
        self._say(f"Smoothing: {self._tracker.smoothing}", now)

    def _find_hands(self, frame: np.ndarray, now: float) -> None:
        if self._detector is None:
            return
        started = time.perf_counter()
        found = self._detector.detect(frame, int(now * 1000))
        taken = (time.perf_counter() - started) * 1000
        self._state = self._tracker.update(found, frame.shape[1], now)
        previous = taken if self._inference_ms is None else self._inference_ms
        self._inference_ms = previous + config.INFERENCE_SMOOTHING * (taken - previous)

    def _draw(self, now: float) -> None:
        frame = self.camera.frame() if self.camera.status is Status.LIVE else None
        new = frame is not None and frame is not self._frame
        if self._message and now >= self._message_until:
            self._message, self._drawn_at = "", -math.inf
        if not new and now - self._drawn_at < config.IDLE_REDRAW_S:
            return
        if new:
            self._fps.tick(now)
            self._find_hands(frame, now)
        elif frame is None:
            self._tracker.reset()
            self._state = HandState()
        self._frame, self._drawn_at = frame, now
        self.window.show(self.compose(frame, now))


def run_app(*, camera_index: int | None, video: Path | None, mirror: bool, debug: bool) -> int:
    if debug:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_INFO)
    try:
        detector = HandDetector(quiet=not debug)
    except ModelError as error:
        log.error("%s", error)
        return 1
    if video is not None:
        only = Camera(0, video.name)
        camera = CameraController(lambda: [only], lambda _: open_video_source(video))
    else:
        choose = choose_camera
        if camera_index is not None:
            choose = partial(camera_by_index, index=camera_index)
        camera = CameraController(
            list_cameras,
            open_camera_source,
            choose=choose,
            wait_for_permission=sys.platform == "darwin",
        )
    with contextlib.closing(detector):
        window = Window(config.APP_NAME)
        App(camera, window, detector=detector, mirror=mirror, debug=debug).run()
    return 0
