"""The whole loop as `tenfold` starts it, with only the OpenCV window replaced."""

import time

import cv2
import numpy as np
import pytest

from tenfold import app, storage
from tenfold.camera import Camera
from tenfold.detector import ModelError


class SelfQuittingWindow:
    """Presses Q once `done` says so, or after a few seconds so a failure cannot hang."""

    def __init__(self) -> None:
        self.shown: list[tuple[int, ...]] = []
        self.done = lambda: False
        self._end = time.monotonic() + 5

    def show(self, image):
        self.shown.append(image.shape)

    def read_key(self):
        time.sleep(0.005)
        return ord("q") if self.done() or time.monotonic() > self._end else -1

    def is_open(self):
        return True

    def set_fullscreen(self, on):
        pass

    def close(self):
        pass


@pytest.fixture
def window(monkeypatch) -> SelfQuittingWindow:
    fake = SelfQuittingWindow()
    monkeypatch.setattr(app, "Window", lambda title: fake)
    return fake


@pytest.mark.parametrize(
    ("number", "name"), [(None, "MacBook Air Camera"), (0, "Sam’s iPhone Camera")]
)
def test_opens_the_built_in_camera_or_the_one_asked_for(monkeypatch, window, opener, number, name):
    found = [Camera(0, "Sam’s iPhone Camera"), Camera(1, "MacBook Air Camera")]
    monkeypatch.setattr(app, "list_cameras", lambda: found)
    monkeypatch.setattr(app, "open_camera_source", opener)
    window.done = lambda: bool(opener.opened)
    assert app.run_app(camera_index=number, video=None, mirror=True, debug=False) == 0
    assert opener.opened == [name]
    assert opener.sources[0].closed


def test_starts_the_way_it_was_left(monkeypatch, window, opener):
    found = [Camera(0, "MacBook Air Camera"), Camera(1, "Desk Camera")]
    monkeypatch.setattr(app, "list_cameras", lambda: found)
    monkeypatch.setattr(app, "open_camera_source", opener)
    started: list[app.App] = []
    monkeypatch.setattr(app.App, "run", lambda self: started.append(self) or self.camera.start(0))
    saved = storage.Settings(camera="Desk Camera", mirror=False, smoothing="strong")
    storage.save_settings(storage.settings_file(), saved)
    assert app.run_app(camera_index=None, video=None, mirror=True, debug=False) == 0
    [running] = started
    assert running.camera.name == "Desk Camera"
    assert not running.mirror
    assert running.settings == saved


def test_plays_a_video_file(tmp_path, window):
    path = tmp_path / "clip.avi"
    fourcc = cv2.VideoWriter.fourcc("M", "J", "P", "G")
    writer = cv2.VideoWriter(str(path), cv2.CAP_OPENCV_MJPEG, fourcc, 30, (320, 240))
    for _ in range(3):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    window.done = lambda: (240, 320, 3) in window.shown
    assert app.run_app(camera_index=None, video=path, mirror=True, debug=False) == 0
    assert (240, 320, 3) in window.shown


def test_stops_before_opening_anything_if_the_model_is_unusable(monkeypatch, window, caplog):
    def refuse(**options):
        raise ModelError("hand model is missing: download it")

    monkeypatch.setattr(app, "HandDetector", refuse)
    monkeypatch.setattr(app, "list_cameras", lambda: pytest.fail("looked for a camera"))
    assert app.run_app(camera_index=None, video=None, mirror=True, debug=False) == 1
    assert "download it" in caplog.text
    assert not window.shown
