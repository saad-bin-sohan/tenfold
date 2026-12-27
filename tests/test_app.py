import itertools
import sys

import cv2
import numpy as np
import pytest

from tenfold import macos
from tenfold.app import App, Window, screen_text
from tenfold.camera import Camera, CameraController, CameraError, Status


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
    assert with_message.any()  # "Camera: ..." on an otherwise black frame
    harness.step(2.5)
    assert not harness.window.shown[-1].any()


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
