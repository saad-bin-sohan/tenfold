import os
import threading
import time
from collections.abc import Callable
from typing import ClassVar

import cv2
import numpy as np
import pytest

from tenfold.camera import (
    Camera,
    CameraController,
    CameraError,
    LatestFrame,
    Status,
    Stream,
    fit_within,
    list_cameras,
    open_camera,
    open_video_source,
)


def controller(opener, *names: str, **options) -> CameraController:
    found = [Camera(i, name) for i, name in enumerate(names or ("MacBook Air Camera",))]
    return CameraController(lambda: found, opener, **options)


def wait_until(condition, report: Callable[[], str] = lambda: "") -> None:
    end = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < end, f"timed out {report()}"
        time.sleep(0.01)


def test_latest_frame_drops_older_ones():
    latest = LatestFrame()
    assert latest.get() == (0, None, 0.0)
    latest.put(np.zeros(1), 1.0)
    newest = np.ones(1)
    latest.put(newest, 2.0)
    number, frame, arrived = latest.get()
    assert (number, arrived) == (2, 2.0)
    assert frame is newest


@pytest.mark.parametrize(
    ("given", "shrunk"),
    [((1080, 1920), (720, 1280)), ((480, 640), (480, 640)), ((1920, 1080), (720, 405))],
)
def test_oversized_frames_are_shrunk(given, shrunk):
    assert fit_within(np.zeros((*given, 3), np.uint8)).shape[:2] == shrunk


class ScriptedCapture:
    def __init__(self, count: int) -> None:
        self.frames = [np.full((4, 4, 3), i, np.uint8) for i in range(count)]
        self.released = False

    def grab(self):
        if self.frames:
            return True
        time.sleep(0.01)
        return False

    def retrieve(self):
        return True, self.frames.pop(0)

    def set(self, prop, value, /):
        return False

    def release(self):
        self.released = True


def test_stream_keeps_the_newest_frame_and_releases_the_capture():
    capture = ScriptedCapture(5)
    stream = Stream(capture)
    wait_until(lambda: stream.failed_reads > 0)
    number, frame, _ = stream.latest.get()
    assert frame is not None
    assert (number, frame[0, 0, 0]) == (5, 4)
    stream.close()
    assert capture.released


def test_stream_says_why_its_reader_died():
    class Unplugged(ScriptedCapture):
        def grab(self):
            raise RuntimeError("unplugged")

    stream = Stream(Unplugged(0))
    wait_until(lambda: stream.error)
    assert "unplugged" in stream.error
    stream.close()


class StalledDirectShow(ScriptedCapture):
    """A DirectShow camera that has stopped. OpenCV still grabs, and read() reports success
    with a picture that was never filled; only retrieve() says there is none."""

    def grab(self):
        time.sleep(0.01)
        return True

    def retrieve(self):
        return False, np.zeros((4, 4, 3), np.uint8)

    def read(self):
        return self.grab(), self.retrieve()[1]


def test_a_picture_that_was_never_filled_is_not_a_frame():
    stream = Stream(StalledDirectShow(0))
    wait_until(lambda: stream.failed_reads >= 3 or stream.latest.get()[0] >= 3)
    assert stream.latest.get()[0] == 0
    assert not stream.error
    stream.close()


def test_video_file_plays_again_from_the_start(tmp_path):
    path = tmp_path / "clip.avi"
    # OpenCV's built-in writer exists on every platform; FFmpeg does not.
    fourcc = cv2.VideoWriter.fourcc("M", "J", "P", "G")
    writer = cv2.VideoWriter(str(path), cv2.CAP_OPENCV_MJPEG, fourcc, 60, (64, 48))
    assert writer.isOpened()
    for shade in range(4):
        writer.write(np.full((48, 64, 3), shade * 60, np.uint8))
    writer.release()
    probe = cv2.VideoCapture(str(path))
    backend = probe.getBackendName() if probe.isOpened() else "none"
    probe.release()
    stream = open_video_source(path)

    def played_past_the_end() -> bool:
        stream.poll()
        return stream.latest.get()[0] > 6

    def report() -> str:
        return (
            f"after {stream.latest.get()[0]} frames, {stream.failed_reads} failed reads, "
            f"error={stream.error!r}, backend={backend}"
        )

    try:
        wait_until(played_past_the_end, report)
    finally:
        stream.close()


def test_video_that_cannot_be_opened_again_keeps_trying():
    stream = Stream(ScriptedCapture(2), reopen=lambda: ScriptedCapture(0))

    def failed_again() -> bool:
        stream.poll()
        return stream.failed_reads >= 3

    wait_until(failed_again)
    assert stream.latest.get()[0] == 2
    assert not stream.error
    stream.close()


class ForwardOnlyVideo(ScriptedCapture):
    """A video that gives no more frames after its end, even after seeking back."""

    def isOpened(self):
        return True

    def get(self, prop):
        return 60.0  # frames a second

    def set(self, prop, value, /):
        return True  # Media Foundation can report a seek that brings no frames


def test_video_repeats_when_seeking_back_brings_no_frames(monkeypatch, tmp_path):
    videos: list[ForwardOnlyVideo] = []
    opened_on: set[threading.Thread] = set()

    def open_file(path):
        opened_on.add(threading.current_thread())
        videos.append(ForwardOnlyVideo(4))
        return videos[-1]

    monkeypatch.setattr(cv2, "VideoCapture", open_file)
    camera = controller(lambda _: open_video_source(tmp_path / "clip.avi"))
    camera.start(time.monotonic())

    def played_three_times() -> bool:
        camera.poll(time.monotonic())
        return len(videos) > 3

    try:
        wait_until(played_three_times)
        assert camera.status is Status.LIVE
    finally:
        camera.close()
    assert opened_on == {threading.main_thread()}
    assert all(video.released for video in videos)


def test_unreadable_video(tmp_path):
    path = tmp_path / "notes.mp4"
    path.write_text("not a video")
    with pytest.raises(CameraError, match="cannot read"):
        open_video_source(path)


def test_opens_after_a_short_delay_and_goes_live(opener):
    camera = controller(opener)
    camera.start(0.0)
    camera.poll(0.1)
    assert not opener.opened  # the window gets time to appear first
    camera.poll(0.3)
    assert camera.status is Status.STARTING
    opener.sources[0].push(0.4)
    camera.poll(0.4)
    assert camera.status is Status.LIVE


def test_retries_while_the_permission_dialog_is_open(opener):
    opener.errors = [CameraError("not yet"), CameraError("not yet")]
    camera = controller(opener, wait_for_permission=True)
    camera.start(0.0)
    camera.poll(0.5)
    assert camera.status is Status.WAITING
    camera.poll(1.0)
    assert len(opener.errors) == 1  # one try a second
    camera.poll(1.6)
    camera.poll(2.7)
    assert camera.status is Status.STARTING
    assert opener.opened == ["MacBook Air Camera"]


def test_gives_up_after_a_minute_without_permission(opener):
    opener.errors = [CameraError("not yet")] * 100
    camera = controller(opener, wait_for_permission=True)
    camera.start(0.0)
    now = 0.0
    while camera.status is not Status.FAILED:
        now += 0.5
        camera.poll(now)
    assert 60 <= now <= 61.5
    assert camera.reason == "not yet"


@pytest.mark.parametrize(
    ("denied", "wait"), [(True, True), (False, False)], ids=["denied", "not macOS"]
)
def test_fails_at_once_when_waiting_cannot_help(opener, denied, wait):
    opener.errors = [CameraError("no", denied=denied)]
    camera = controller(opener, wait_for_permission=wait)
    camera.start(0.0)
    camera.poll(0.3)
    assert camera.status is Status.FAILED


def test_no_camera_at_all(opener, caplog):
    camera = CameraController(list, opener)
    camera.start(0.0)
    assert camera.status is Status.FAILED
    assert "no camera found" in caplog.text


def test_open_camera_that_never_sends_a_frame(opener):
    camera = controller(opener)
    camera.start(0.0)
    camera.poll(0.3)
    camera.poll(10.0)
    assert camera.status is Status.STARTING
    camera.poll(10.5)
    assert camera.status is Status.STOPPED
    assert "no frame arrived" in camera.reason


def test_notices_frames_stopping_and_coming_back(opener, caplog):
    camera = controller(opener)
    camera.start(0.0)
    camera.poll(0.3)
    opener.sources[0].push(0.4)
    camera.poll(0.4)
    camera.poll(3.3)
    assert camera.status is Status.LIVE
    camera.poll(3.5)
    assert camera.status is Status.STOPPED
    assert "no new frame" in caplog.text
    opener.sources[0].push(4.0)
    camera.poll(4.0)
    assert camera.status is Status.LIVE


def test_switching_closes_the_old_camera_and_opens_the_next(opener):
    camera = controller(opener, "MacBook Air Camera", "Sam’s iPhone Camera")
    camera.start(0.0)
    camera.poll(0.3)
    assert camera.switch(1.0)
    assert opener.sources[0].closed
    camera.poll(1.3)
    assert opener.opened == ["MacBook Air Camera", "Sam’s iPhone Camera"]


def test_switching_with_one_camera_only_reopens_a_broken_one(opener):
    camera = controller(opener)
    camera.start(0.0)
    camera.poll(0.3)
    opener.sources[0].push(0.4)
    camera.poll(0.4)
    assert not camera.switch(1.0)
    camera.poll(9.0)
    assert camera.switch(9.0)
    camera.poll(9.3)
    assert len(opener.opened) == 2


class FakeVideoCapture:
    said = b""
    working: tuple[int, ...] = ()
    settings: ClassVar[list[int]] = []

    def __init__(self, index, backend):
        self.backend = backend
        os.write(2, self.said)  # OpenCV prints straight to the file descriptor

    def isOpened(self):
        return self.backend in self.working

    def set(self, prop, value):
        self.settings.append(prop)
        return True

    def release(self):
        pass


@pytest.fixture
def fake_opencv(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", FakeVideoCapture)
    FakeVideoCapture.said, FakeVideoCapture.working = b"", ()
    FakeVideoCapture.settings = []
    return FakeVideoCapture


MAC = Camera(0, "MacBook Air Camera", ((cv2.CAP_AVFOUNDATION, 0),))


@pytest.mark.parametrize(
    ("said", "reason", "denied"),
    [
        (b"OpenCV: camera access has been denied.\n", "access is denied", True),
        (b"OpenCV: not authorized to capture video (status 0)\n", "not granted", False),
        (b"", "AVFoundation could not open index 0", False),
    ],
)
def test_reason_for_a_mac_camera_that_will_not_open(fake_opencv, capfd, said, reason, denied):
    fake_opencv.said = said
    with pytest.raises(CameraError, match=reason) as error:
        open_camera(MAC, "darwin")
    assert error.value.denied is denied
    assert said.decode() in capfd.readouterr().err  # still shown in the terminal


WINDOWS = Camera(0, "USB", ((cv2.CAP_DSHOW, 0), (cv2.CAP_MSMF, 0)))
SIZE = [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT]


def test_directshow_is_asked_for_mjpg_after_everything_else(fake_opencv):
    fake_opencv.working = (cv2.CAP_DSHOW,)
    open_camera(WINDOWS, "win32")
    assert fake_opencv.settings == [cv2.CAP_PROP_FPS, *SIZE, cv2.CAP_PROP_FOURCC]


def test_windows_falls_back_to_media_foundation(fake_opencv):
    fake_opencv.working = (cv2.CAP_MSMF,)
    open_camera(WINDOWS, "win32")
    assert fake_opencv.settings == [*SIZE, cv2.CAP_PROP_FPS]


def test_com_is_running_before_windows_cameras_are_listed(monkeypatch):
    events: list[object] = []
    monkeypatch.setattr("tenfold.camera._start_com", lambda: events.append("COM"))
    monkeypatch.setattr(
        cv2.videoio_registry, "enumerateDevices", lambda backend: events.append(backend) or []
    )
    assert list_cameras("win32") == []
    assert events == ["COM", cv2.CAP_DSHOW, cv2.CAP_MSMF]


def test_listing_the_cameras_of_this_machine_does_not_fail():
    assert isinstance(list_cameras(), list)  # runs the real code of each system
