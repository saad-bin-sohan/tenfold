"""The window and the main loop."""

import contextlib
import logging
import math
import random
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from tenfold import config, fingers, macos, reports, storage, thumb
from tenfold.audio.engine import Audio, Output, Silent
from tenfold.audio.sounds import Bank, Notes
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
from tenfold.modes import menu, show_me
from tenfold.modes.back import Back
from tenfold.modes.base import Layered, Mode, ModeRequest, Screen, View
from tenfold.modes.count import Count
from tenfold.modes.math_quiz import MathLevels, MathQuiz
from tenfold.modes.menu import Menu
from tenfold.modes.pickers import GuitarPicker
from tenfold.modes.rps import RockPaperScissors
from tenfold.modes.show_me import ShowMe
from tenfold.modes.strings import GUITARS, UKULELE, Fretted, Instrument
from tenfold.storage import Settings
from tenfold.tracking import HandState, TrackedHand, Tracker
from tenfold.ui import hud, skeleton, theme

log = logging.getLogger(__name__)

# Key codes. Enter and Delete differ between systems.
ESC = 27
ENTER = (3, 10, 13)
BACKSPACE = (8, 127)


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
        settings: Settings | None = None,
        settings_file: Path | None = None,  # None keeps changes for this run only
        photo_folder: Path | None = None,
        report_folder: Path = config.REPORT_FOLDER,
        remember_camera: bool = True,
        mirror: bool = True,
        debug: bool = False,
        clock: Callable[[], float] = time.monotonic,
        start: Screen = Screen.MENU,
        rng: random.Random | None = None,  # picks the games' numbers
        audio: Output | None = None,  # None makes no sound
        bank: Notes | None = None,
    ) -> None:
        self.camera = camera
        self.window = window
        self.settings = settings or Settings()
        self.mirror = mirror  # may differ from the saved choice (--no-mirror)
        self.debug = debug
        self.fullscreen = False
        self.skeleton_only = False
        self.help = False
        self._detector = detector
        self._tracker = Tracker(self.settings.smoothing)
        self._state = HandState()  # the hands as of the camera frame on screen
        self._inference_ms: float | None = None
        self._clock = clock
        self._fps = hud.FpsMeter()
        self._message = ""
        self._message_until = 0.0
        self._status = camera.status
        self._frame: np.ndarray | None = None  # the camera frame on screen
        self._drawn_at = -math.inf  # minus infinity means "redraw now"
        self._settings_file = settings_file
        self._photo_folder = photo_folder or storage.photo_folder()
        self._report_folder = report_folder
        self._remember_camera = remember_camera
        self._switched = False  # C was pressed: remember the camera once it works
        self._report: reports.Snapshot | None = None  # set while its total is typed
        self._typed = ""
        self._capture_at: float | None = None  # when a delayed report is due
        self._rng = rng or random.Random()
        self._audio = audio or Silent()
        self._audio.set_volume(self.settings.volume)
        self._bank = bank or Bank()
        self._request = ModeRequest(start)
        mode = self._build(self._request)
        assert mode is not None
        self._mode = mode

    @property
    def _screen(self) -> Screen:
        return self._request.mode

    def run(self) -> None:
        self.camera.start(self._clock())
        try:
            while self.step():
                pass
        finally:
            self.camera.close()
            self.window.close()
            self._audio.close()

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
                if self._switched:
                    self._switched = False
                    self.settings.camera = self.camera.name
                    self._save_settings()
        return True

    def handle_key(self, key: int, now: float) -> bool:
        """Act on a key press. False means quit."""
        pressed = chr(key).lower() if key < 128 else ""
        if pressed == "q":
            return False
        self._drawn_at = -math.inf
        if self._report is not None:  # typing a total: the other keys wait
            self._type_total(key, pressed, now)
        elif pressed == "f":
            self.fullscreen = not self.fullscreen
            self.window.set_fullscreen(self.fullscreen)
        elif pressed == "v":
            self.mirror = not self.mirror
            self.settings.mirror = self.mirror
            self._save_settings()
            self._say(f"Mirror {'on' if self.mirror else 'off'}", now)
        elif pressed == "s":
            self.skeleton_only = not self.skeleton_only
            self._say(f"Skeleton view {'on' if self.skeleton_only else 'off'}", now)
        elif pressed == "c":
            if self.camera.switch(now):
                self._switched = self._remember_camera
            else:
                self._say("No other camera found", now)
        elif pressed == "d":
            self.debug = not self.debug
        elif pressed in ("[", "]"):
            self._change_smoothing(1 if pressed == "]" else -1, now)
        elif pressed in ("-", "_", "=", "+"):  # with or without Shift
            self._change_volume(-1 if pressed in ("-", "_") else 1, now)
        elif pressed == "h":
            self.help = not self.help
        elif pressed == "p":
            self._save_photo(now)
        elif pressed == "r" and self._screen is Screen.COUNT and self._capture_at is None:
            self._capture(now)
        elif key == ESC and self._capture_at is not None:
            self._capture_at = None
            self._say("Report cancelled", now)
        elif key == ESC and self.help:
            self.help = False
        elif key == ESC or pressed == "m":
            self.help = False
            up = ModeRequest(Screen.MENU) if pressed == "m" else menu.parent(self._request)
            if up is not None and self._screen is not Screen.MENU:
                self._open(up, now)
        elif self._frame is not None:  # a screen's own keys act only while it can be seen
            request = self._mode.key(pressed, now)
            if request is not None:
                self._open(request, now)
        return True

    def compose(self, frame: np.ndarray | None, now: float, *, notices: bool = True) -> np.ndarray:
        """The picture to show. Without `notices` it is what a photo keeps: nothing passing."""
        if frame is None:
            text = screen_text(self.camera.status, self.camera.name, self.camera.reason)
            image = hud.status_screen(*text)
        else:
            if self.skeleton_only:
                image = np.full_like(frame, theme.BACKGROUND)
            else:
                image = cv2.flip(frame, 1) if self.mirror else frame.copy()
            if isinstance(self._mode, Layered):
                self._mode.draw_under(image, self._state, now)
            for hand in self._state.hands:
                skeleton.draw_hand(
                    image,
                    hand.observation.image_px,
                    hand.side if self.debug else None,  # the cards say which is which
                    raised=hand.raised,
                    mirrored=self.mirror,
                )
            self._mode.draw(image, self._state, now)
        if self.help:
            hud.help_panel(image)
        if notices:  # they share the top of the picture, so one at a time
            if self._report is not None:
                hud.report_panel(image, self._typed, self._report.state.total)
            elif self._capture_at is not None:
                hud.countdown(image, max(1, math.ceil(self._capture_at - now)))
            elif self._message:
                below_chords = 128 if isinstance(self._mode, Fretted) else 24
                hud.message(image, self._message, top=below_chords)
        if self.debug:
            # Below whatever the screen has in its top-left corner.
            corners = {Screen.COUNT: 204, Screen.SHOW_ME: 136, Screen.MATH: 136, Screen.RPS: 136}
            corner = 150 if isinstance(self._mode, Fretted) else corners.get(self._screen, 16)
            top = 16 if frame is None else corner
            hud.debug_panel(image, self._debug_lines(frame, now), top=top)
        return image

    def _debug_lines(self, frame: np.ndarray | None, now: float) -> list[str]:
        size = "no picture" if frame is None else f"{frame.shape[1]} x {frame.shape[0]}"
        lines = [f"FPS {self._fps.value(now):.1f}"]
        if frame is not None and self._inference_ms is not None:
            lines.append(f"inference {self._inference_ms:.1f} ms")
        lines += [size, self.camera.name, f"mirror {'on' if self.mirror else 'off'}"]
        lines.append(f"smoothing {self._tracker.smoothing}")
        lines += self._audio.details()
        hands: Sequence[TrackedHand] = () if frame is None else self._state.hands
        for hand in hands:  # T is the network's probability, the rest are finger reach ratios
            seen = hand.observation
            up = thumb.probability(thumb.features(seen.image_px))
            index, middle, ring, pinky = fingers.ratios(seen.world)
            values = f"T {up:.2f}  I {index:.2f}  M {middle:.2f}  R {ring:.2f}  P {pinky:.2f}"
            lines.append(f"{hand.side}  {values}")
        return lines

    def _say(self, message: str, now: float) -> None:
        self._message, self._message_until = message, now + config.MESSAGE_S
        self._drawn_at = -math.inf

    def _view(self) -> View:
        """The picture on screen, for screens that care where on it a hand is."""
        frame = self._frame
        shape = (config.FRAME_HEIGHT, config.FRAME_WIDTH) if frame is None else frame.shape
        return View(shape[1], shape[0], self.mirror)

    def _back(self, request: ModeRequest) -> Back:
        """The Back button of a screen below the start menu."""
        up = menu.parent(request)
        assert up is not None
        return Back(up, self._view)

    def _build(self, request: ModeRequest) -> Mode | None:
        """The screen a request asks for, or None for one that is still to come."""
        match request.mode:
            case Screen.MENU:
                tip = menu.MAC_TIP if sys.platform == "darwin" else ""
                return Menu(self._state.total, tip=tip)
            case Screen.GAMES | Screen.MUSIC:
                return Menu(self._state.total, page=request.mode, back=self._back(request))
            case Screen.COUNT:
                return Count(mirrored=lambda: self.mirror, fps=self._fps.value)
            case Screen.SHOW_ME:
                key = show_me.SCORE_KEY
                best = self.settings.best_scores.get(key, 0)
                return ShowMe(rng=self._rng, best=best, save_best=partial(self._save_best, key))
            case Screen.MATH:
                level = request.options.get("level")
                if level is None:  # from the menu: ask which level first
                    return MathLevels(self._state.total, back=self._back(request))
                key = level.score_key
                best = self.settings.best_scores.get(key, 0)
                save = partial(self._save_best, key)
                return MathQuiz(level, rng=self._rng, best=best, save_best=save)
            case Screen.RPS:
                tally = self.settings.rps_tally
                return RockPaperScissors(
                    rng=self._rng,
                    wins=tally["wins"],
                    losses=tally["losses"],
                    save_tally=self._save_tally,
                )
            case Screen.GUITAR:
                name = request.options.get("strings")
                if name is None:  # from the menu: ask which strings first
                    return GuitarPicker(self._state.total, back=self._back(request))
                self._save_guitar(name)
                return self._fretted(GUITARS[name], self._back(request))
            case Screen.UKULELE:
                return self._fretted(UKULELE, self._back(request))
            case _:
                return None

    def _fretted(self, instrument: Instrument, back: Back) -> Fretted:
        return Fretted(
            instrument,
            audio=self._audio,
            bank=self._bank,
            view=self._view,
            back=back,
            strum_hand=self.settings.strum_hand,
            save_guitar=self._save_guitar,
            save_strum_hand=self._save_strum_hand,
        )

    def _open(self, request: ModeRequest, now: float) -> None:
        mode = self._build(request)
        if mode is None:
            self._say(f"{menu.title(request.mode)} is coming soon", now)
            return
        self._request, self._mode = request, mode
        self._capture_at = None
        self.help = False
        self._drawn_at = -math.inf

    def _save_best(self, game: str, score: int) -> None:
        self.settings.best_scores[game] = score
        self._save_settings()

    def _save_tally(self, wins: int, losses: int) -> None:
        self.settings.rps_tally = {"wins": wins, "losses": losses}
        self._save_settings()

    def _save_guitar(self, name: str) -> None:
        self.settings.guitar = name
        self._save_settings()

    def _save_strum_hand(self, hand: str) -> None:
        self.settings.strum_hand = hand
        self._save_settings()

    def _save_settings(self) -> None:
        if self._settings_file is not None:
            storage.save_settings(self._settings_file, self.settings)

    def _change_smoothing(self, step: int, now: float) -> None:
        levels = list(config.SMOOTHING_LEVELS)
        wanted = levels.index(self._tracker.smoothing) + step
        self._tracker.smoothing = levels[max(0, min(wanted, len(levels) - 1))]
        self.settings.smoothing = self._tracker.smoothing
        self._save_settings()
        self._say(f"Smoothing: {self._tracker.smoothing}", now)

    def _change_volume(self, step: int, now: float) -> None:
        level = self.settings.volume + step * config.VOLUME_STEP
        self.settings.volume = round(min(max(level, 0.0), 1.0), 2)
        self._audio.set_volume(self.settings.volume)
        self._save_settings()
        self._say(f"Volume {self.settings.volume:.0%}", now)

    def _save_photo(self, now: float) -> None:
        picture = self.compose(self._frame, now, notices=False)
        try:
            path = storage.save_photo(picture, self._photo_folder, datetime.now())
        except OSError as error:
            log.error("could not save the photo: %s", error)
            self._say("Couldn't save the photo", now)
        else:
            log.info("photo saved: %s", path)
            self._say("Saved", now)

    def _capture(self, now: float) -> None:
        """Hold on to the count on screen and ask what it should have been."""
        self._capture_at = None
        if self._frame is None or not self._state.hands:
            self._say("No hand to report", now)
            return
        size = (self._frame.shape[1], self._frame.shape[0])
        self._report = reports.Snapshot(self._state, size, self._tracker.smoothing)
        self._typed, self.help = "", False

    def _type_total(self, key: int, pressed: str, now: float) -> None:
        if key == ESC:
            self._report = None
            self._say("Report cancelled", now)
        elif key in BACKSPACE:
            self._typed = self._typed[:-1]
        elif key in ENTER and self._typed:
            self._save_report(now)
        elif pressed.isdigit() and int(self._typed + pressed) <= config.MAX_TOTAL:
            self._typed = str(int(self._typed + pressed))
        elif pressed == "r":  # pressing R took a hand out of the pose: take it again shortly
            self._report = None
            self._message = ""
            self._capture_at = now + config.REPORT_DELAY_S

    def _save_report(self, now: float) -> None:
        assert self._report is not None
        when = datetime.now().astimezone()
        report = reports.build(self._report, int(self._typed), when)
        self._report = None
        try:
            path = reports.save(report, self._report_folder, when)
        except OSError as error:
            log.error("could not save the report: %s", error)
            self._say("Couldn't save the report", now)
        else:
            log.info("report saved: %s", path.resolve())
            self._say(f"Report saved: {path.parent.name}/{path.name}", now)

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
        if self._message and now >= self._message_until:
            self._message, self._drawn_at = "", -math.inf
        typing = self._report is not None  # the picture stands still meanwhile
        if typing:
            frame = self._frame
        else:
            frame = self.camera.frame() if self.camera.status is Status.LIVE else None
        new = not typing and frame is not None and frame is not self._frame
        if not new and now - self._drawn_at < config.IDLE_REDRAW_S:
            return
        if new:
            self._fps.tick(now)
            self._find_hands(frame, now)
        elif frame is None:
            self._tracker.reset()
            self._state = HandState()
        self._frame, self._drawn_at = frame, now
        # A screen runs only while it can be seen: with a live picture and nothing over it.
        if frame is not None and self._report is None and not self.help:
            request = self._mode.update(self._state, now)
            if request is not None:
                self._open(request, now)
        if self._capture_at is not None and now >= self._capture_at:
            self._capture(now)
        self.window.show(self.compose(frame, now))


def run_app(*, camera_index: int | None, video: Path | None, mirror: bool, debug: bool) -> int:
    if debug:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_INFO)
    try:
        detector = HandDetector(quiet=not debug)
    except ModelError as error:
        log.error("%s", error)
        return 1
    settings_file = storage.settings_file()
    settings = storage.load_settings(settings_file)
    if video is not None:
        only = Camera(0, video.name)
        camera = CameraController(lambda: [only], lambda _: open_video_source(video))
    else:
        choose: Callable[[Sequence[Camera]], Camera | None]
        choose = partial(choose_camera, saved_name=settings.camera)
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
        app = App(
            camera,
            window,
            detector=detector,
            settings=settings,
            settings_file=settings_file,
            remember_camera=video is None,
            mirror=mirror and settings.mirror,
            debug=debug,
            audio=Audio(),
        )
        app.run()
    return 0
