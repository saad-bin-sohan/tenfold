import itertools
import sys

import cv2
import numpy as np
import pytest

from tenfold import macos
from tenfold.app import App, Window, screen_text
from tenfold.camera import Camera, CameraController, CameraError, Status
from tenfold.detector import HandObservation
from tenfold.ui import hud, theme


class FakeWindow:
    def __init__(self) -> None:
        self.keys: list[int] = []
        self.shown: list[np.ndarray] = []
        self.fullscreen: list[bool] = []
        self.open = True
        self.closed = False

    def show(self, image):
        self.shown.append(image)

    def read_key(self):
        return self.keys.pop(0) if self.keys else -1

    def is_open(self):
        return self.open

    def set_fullscreen(self, on):
        self.fullscreen.append(on)

    def close(self):
        self.closed = True


class FakeDetector:
    """Always finds one open hand, with its wrist at (1000, 500) in the camera frame."""

    def __init__(self) -> None:
        points = np.array([(1000, 500)] + [(900 + 10 * i, 300) for i in range(20)], float)
        world = np.zeros((21, 3))
        world[[6, 10, 14, 18]] = (0, -0.05, 0)  # middle joints
        world[[8, 12, 16, 20]] = (0, -0.10, 0)  # tips, twice as far from the wrist
        self.hand = HandObservation("Left", 0.9, points, world)
        self.times: list[int] = []
        self.closed = False

    def detect(self, frame_bgr, timestamp_ms):
        self.times.append(timestamp_ms)
        return [self.hand]

    def close(self):
        self.closed = True


class Harness:
    def __init__(self, opener, *names: str, **options) -> None:
        found = [Camera(i, name) for i, name in enumerate(names or ("MacBook Air Camera",))]
        self.now = 0.0
        self.opener = opener
        self.window = FakeWindow()
        self.camera = CameraController(lambda: found, opener)
        self.app = App(self.camera, self.window, clock=lambda: self.now, **options)
        self.camera.start(self.now)

    def step(self, seconds: float = 0.05) -> bool:
        self.now += seconds
        return self.app.step()

    def press(self, key: str) -> bool:
        self.window.keys.append(ord(key))
        return self.step()

    def live(self, frame: np.ndarray | None = None) -> np.ndarray:
        """Get past opening, deliver one frame and return what is then on screen."""
        self.step(0.5)
        self.opener.sources[-1].push(self.now, frame)
        self.step()
        self.step()
        return self.window.shown[-1]

    def hold(self, frame: np.ndarray | None = None) -> np.ndarray:
        """Like `live`, then enough further frames for a hand to count."""
        self.live(frame)
        for _ in range(3):
            self.opener.sources[-1].push(self.now, None if frame is None else frame.copy())
            self.step()
        return self.window.shown[-1]


def half_white() -> np.ndarray:
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, :640] = 255
    return frame


@pytest.mark.parametrize(("mirror", "bright_column"), [(True, 1200), (False, 80)])
def test_picture_is_mirrored_unless_turned_off(opener, mirror, bright_column):
    shown = Harness(opener, mirror=mirror).live(half_white())
    assert shown[600, bright_column].tolist() == [255, 255, 255]
    assert shown[600, 1280 - bright_column].tolist() == [0, 0, 0]


def test_v_toggles_the_mirror(opener):
    harness = Harness(opener)
    harness.live(half_white())
    harness.press("V")  # upper case works too
    harness.step()
    assert harness.window.shown[-1][600, 80].tolist() == [255, 255, 255]


def test_f_toggles_full_screen(opener):
    harness = Harness(opener)
    harness.press("f")
    harness.press("f")
    assert harness.window.fullscreen == [True, False]


def test_q_quits_and_so_does_closing_the_window(opener):
    assert not Harness(opener).press("q")
    harness = Harness(opener)
    harness.window.open = False
    assert not harness.step()


@pytest.mark.parametrize("minimised", [False, True])
def test_window_is_closed_once_it_was_visible_and_no_longer_is(monkeypatch, minimised):
    class MacFix:
        def is_minimized(self):
            return minimised

    visible = iter([-1, 1, 0])
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: next(visible))
    monkeypatch.setattr(macos, "adjust_window", lambda title: MacFix())
    monkeypatch.setattr(sys, "platform", "darwin")
    window = Window("Tenfold")
    assert window.is_open()  # not reported visible yet
    assert window.is_open()
    assert window.is_open() is minimised


def test_run_opens_the_camera_and_releases_everything_on_quit(opener):
    harness = Harness(opener)
    ticks = itertools.count()
    app = App(harness.camera, harness.window, clock=lambda: next(ticks) / 10)
    harness.window.keys = [-1] * 5 + [ord("q")]
    app.run()
    assert opener.opened == ["MacBook Air Camera"]
    assert opener.sources[0].closed
    assert harness.window.closed


def test_messages_name_the_camera_and_then_go_away(opener):
    harness = Harness(opener)
    with_message = harness.live()
    assert with_message[:200].any()  # "Camera: ..." at the top of a black frame
    harness.step(2.5)
    assert not harness.window.shown[-1][:200].any()


def test_d_shows_the_debug_overlay(opener):
    harness = Harness(opener)
    harness.live()
    harness.step(2.5)  # the message has gone, so the picture is plain black
    harness.press("d")
    harness.step()
    assert harness.camera.status is Status.LIVE
    assert harness.window.shown[-1][:200, :300].any()


def test_c_switches_to_the_next_camera(opener):
    harness = Harness(opener, "MacBook Air Camera", "Sam’s iPhone Camera")
    harness.live()
    harness.press("c")
    harness.live()
    assert opener.opened == ["MacBook Air Camera", "Sam’s iPhone Camera"]
    assert harness.camera.status is Status.LIVE


def test_keeps_running_on_the_error_screen(opener):
    opener.errors = [CameraError("MacBook Air Camera: could not open", denied=True)]
    harness = Harness(opener)
    assert harness.step(0.5)
    assert harness.step()
    assert harness.camera.status is Status.FAILED
    assert harness.window.shown[-1].shape == (720, 1280, 3)


def test_looks_for_hands_once_in_each_new_frame(opener):
    detector = FakeDetector()
    harness = Harness(opener, detector=detector)
    harness.live()
    harness.step(0.5)  # redrawn without a new frame
    harness.press("v")
    assert len(detector.times) == 1
    opener.sources[-1].push(harness.now)
    harness.step()
    assert len(detector.times) == 2
    assert detector.times[1] > detector.times[0]


@pytest.mark.parametrize(("mirror", "wrist_x"), [(True, 280), (False, 1000)])
def test_skeleton_is_drawn_where_the_hand_appears(opener, mirror, wrist_x):
    shown = Harness(opener, detector=FakeDetector(), mirror=mirror).hold()
    assert tuple(shown[500, wrist_x]) == theme.TEXT
    assert tuple(shown[500, 1280 - wrist_x]) == (0, 0, 0)


def test_s_hides_the_camera_picture_but_not_the_skeleton(opener):
    harness = Harness(opener, detector=FakeDetector(), mirror=False)
    harness.hold(half_white())
    harness.press("s")
    harness.step()
    shown = harness.window.shown[-1]
    assert tuple(shown[600, 80]) == theme.BACKGROUND  # was white
    assert tuple(shown[500, 1000]) == theme.TEXT
    harness.press("s")
    harness.step()
    assert harness.window.shown[-1][600, 80].tolist() == [255, 255, 255]


def test_debug_overlay_shows_how_long_detection_takes(opener, monkeypatch):
    panels: list[list[str]] = []
    monkeypatch.setattr(hud, "debug_panel", lambda image, lines: panels.append(lines))
    harness = Harness(opener, detector=FakeDetector(), debug=True)
    harness.live()
    assert any(line.startswith("inference ") and line.endswith(" ms") for line in panels[-1])


def test_total_is_a_dash_until_a_hand_has_been_seen_for_a_moment(opener, monkeypatch):
    totals: list[int | None] = []
    monkeypatch.setattr(hud, "total", lambda image, value: totals.append(value))
    harness = Harness(opener, detector=FakeDetector())
    harness.live()
    assert totals[-1] is None
    harness.hold()
    assert totals[-1] == 5


def test_no_total_without_a_camera_picture(opener, monkeypatch):
    totals: list[int | None] = []
    monkeypatch.setattr(hud, "total", lambda image, value: totals.append(value))
    Harness(opener).step()
    assert totals == []


def test_bracket_keys_change_the_smoothing(opener, monkeypatch):
    messages: list[str] = []
    monkeypatch.setattr(hud, "message", lambda image, string: messages.append(string))
    harness = Harness(opener)
    harness.live()
    for key in "]][[[[":
        harness.press(key)
        harness.step()
    levels = [m.removeprefix("Smoothing: ") for m in messages if m.startswith("Smoothing")]
    assert list(dict.fromkeys(levels)) == ["strong", "balanced", "light", "off"]
    assert levels[-1] == "off"  # stays at the last level


@pytest.mark.parametrize(
    ("status", "platform", "expected"),
    [
        (Status.WAITING, "darwin", "Allow camera access, then wait"),
        (Status.STOPPED, "darwin", "Camera stopped. Press C to try another"),
        (Status.FAILED, "darwin", "Privacy & Security › Camera"),
        (Status.FAILED, "win32", "let desktop apps use it"),
    ],
)
def test_screen_text(status, platform, expected):
    title, lines, hint = screen_text(status, "Webcam", "the reason", platform)
    assert expected in " ".join([title, *lines])
    assert "quit" in hint
