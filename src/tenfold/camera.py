"""Cameras: listing, choosing, opening and reading.

Cameras are opened on the main thread, because macOS only asks for permission from there.
A background thread does nothing but read frames and keep the newest one.
"""

import contextlib
import ctypes
import enum
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from tenfold import config
from tenfold.native import captured_stderr

log = logging.getLogger("tenfold")

BACKEND_NAMES = {
    cv2.CAP_AVFOUNDATION: "AVFoundation",
    cv2.CAP_DSHOW: "DirectShow",
    cv2.CAP_MSMF: "Media Foundation",
    cv2.CAP_ANY: "OpenCV",
}


@dataclass(frozen=True)
class Camera:
    index: int
    name: str
    sources: tuple[tuple[int, int], ...] = ()  # (backend, index) pairs, in the order to try


class CameraError(Exception):
    """A camera or video could not be opened. The message says why."""

    def __init__(self, reason: str, *, denied: bool = False) -> None:
        super().__init__(reason)
        self.denied = denied  # retrying cannot help


def backends_for(platform: str) -> tuple[int, ...]:
    if platform == "darwin":
        return (cv2.CAP_AVFOUNDATION,)
    if platform == "win32":
        return (cv2.CAP_DSHOW, cv2.CAP_MSMF)
    return (cv2.CAP_ANY,)


def permission_help(platform: str = sys.platform) -> tuple[str, ...]:
    if platform == "darwin":
        return (
            "Open System Settings › Privacy & Security › Camera,",
            "turn on Terminal, then start Tenfold again.",
        )
    if platform == "win32":
        return ("Open Settings › Privacy & security › Camera", "and let desktop apps use it.")
    return ("Check that a camera is connected and not in use.",)


def find_cameras(listings: Sequence[tuple[int, Sequence[tuple[int, str]]]]) -> list[Camera]:
    """Merge (backend, [(index, name), ...]) lists, given in order of preference.

    The first backend that lists anything names the cameras. Every other backend is tried
    with the index it gives the same name, because backends can order devices differently.
    Cameras of one model share a name, so the second of them is matched with the second.
    """
    named_by, devices = next((entry for entry in listings if entry[1]), (None, []))
    cameras = []
    for position, (index, name) in enumerate(devices):
        twin = sum(other == name for _, other in devices[:position])  # which one of its model
        sources = []
        for backend, others in listings:
            match = index
            if backend != named_by:
                same = [i for i, other in others if other == name]
                match = same[twin] if twin < len(same) else index
            sources.append((backend, match))
        cameras.append(Camera(index, name or f"Camera {index}", tuple(sources)))
    return cameras


def _start_com() -> None:
    """Start Windows COM on this thread.

    DirectShow lists no cameras without it, and OpenCV 5.1 does not start it for the list.
    Starting it again is harmless, and it stays on for as long as the program runs.
    """
    if sys.platform == "win32":
        ctypes.windll.ole32.CoInitialize(None)


def list_cameras(platform: str = sys.platform) -> list[Camera]:
    if platform == "win32":
        _start_com()
    listings = []
    for backend in backends_for(platform):
        devices: list[tuple[int, str]] = []
        try:
            found = cv2.videoio_registry.enumerateDevices(backend)
            devices = [(d.cam_idx, d.cam_name) for d in found]
        except (cv2.error, UnicodeError) as error:  # a device name need not be valid UTF-8
            log.warning("could not list cameras with %s: %s", BACKEND_NAMES[backend], error)
        listings.append((backend, devices))
    return find_cameras(listings)


def describe(cameras: Sequence[Camera]) -> str:
    return ", ".join(f"[{c.index}] {c.name}" for c in cameras) or "none"


def _mentions(camera: Camera, words: Sequence[str]) -> bool:
    return any(word.lower() in camera.name.lower() for word in words)


def choose_camera(cameras: Sequence[Camera], saved_name: str | None = None) -> Camera | None:
    """The saved camera if present, else the built-in one. A phone only if nothing else."""
    for camera in cameras:
        if camera.name == saved_name:
            return camera
    usable = [c for c in cameras if not _mentions(c, config.AVOIDED_CAMERAS)] or list(cameras)
    preferred = [c for c in usable if _mentions(c, config.PREFERRED_CAMERAS)]
    return next(iter(preferred or usable), None)


def next_camera(cameras: Sequence[Camera], current: Camera | None) -> Camera | None:
    if not cameras:
        return None
    position = -1
    if current is not None:
        # Numbers shift when a device is plugged in, so match the name first.
        named = [i for i, c in enumerate(cameras) if c.name == current.name]
        same = [i for i in named if cameras[i].index == current.index]  # two of one model
        position = next(iter(same or named), -1)
    return cameras[(position + 1) % len(cameras)]


def camera_by_index(cameras: Sequence[Camera], index: int, platform: str = sys.platform) -> Camera:
    """For --camera N. A number that is not listed is still tried."""
    for camera in cameras:
        if camera.index == index:
            return camera
    log.warning("camera %d is not listed (found: %s); trying it anyway", index, describe(cameras))
    return Camera(index, f"Camera {index}", tuple((b, index) for b in backends_for(platform)))


@contextlib.contextmanager
def native_stderr() -> Generator[list[str]]:
    """Collect what native code prints inside the block, then pass it on to the terminal."""
    said: list[str] = []
    data = bytearray()
    try:
        with captured_stderr() as data:
            yield said
    finally:
        os.write(2, data)
        said.append(data.decode(errors="replace"))


def _configure(capture: cv2.VideoCapture, backend: int) -> None:
    width = (cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    height = (cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    rate = (cv2.CAP_PROP_FPS, config.FRAME_RATE)
    if backend == cv2.CAP_DSHOW:
        # Without MJPG many webcams drop to 10 frames a second. It is asked for last, because
        # OpenCV applies it to the size of that moment and then forgets it: a later change of
        # size or rate picks another format. (Media Foundation refuses the request.)
        mjpg = (cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc("M", "J", "P", "G"))
        settings = (rate, width, height, mjpg)
    else:
        settings = (width, height, rate)
    for prop, value in settings:
        capture.set(prop, value)


def open_camera(camera: Camera, platform: str = sys.platform) -> cv2.VideoCapture:
    """Open a camera. Main thread only."""
    tried: list[str] = []
    said = ""
    for backend, index in camera.sources:
        name = BACKEND_NAMES[backend]
        # On macOS, OpenCV's message is the only way to tell "denied" from "not asked yet".
        listen = native_stderr() if platform == "darwin" else contextlib.nullcontext([])
        try:
            with listen as lines:
                capture = cv2.VideoCapture(index, backend)
        except cv2.error as error:
            tried.append(f"{name} raised an error for index {index}: {error}")
            continue
        said += "".join(lines)
        if capture.isOpened():
            _configure(capture, backend)
            log.info("opened %s (%s, index %d)", camera.name, name, index)
            return capture
        capture.release()
        tried.append(f"{name} could not open index {index}")
    denied = "access has been denied" in said
    if denied:
        tried.append("camera access is denied for this terminal app")
    elif "not authorized" in said:
        tried.append("macOS has not granted camera access yet")
    raise CameraError(f"{camera.name}: {'; '.join(tried) or 'no way to open it'}", denied=denied)


def fit_within(
    frame: np.ndarray, width: int = config.FRAME_WIDTH, height: int = config.FRAME_HEIGHT
) -> np.ndarray:
    """Shrink a frame that is larger than requested. Cameras do not always obey."""
    scale = min(width / frame.shape[1], height / frame.shape[0])
    if scale >= 1:
        return frame
    size = (round(frame.shape[1] * scale), round(frame.shape[0] * scale))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


class LatestFrame:
    """Passes the newest frame from the reader to the main thread. Older ones are dropped."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._number = 0
        self._frame: np.ndarray | None = None
        self._arrived = 0.0

    def put(self, frame: np.ndarray, now: float) -> None:
        with self._lock:
            self._number += 1
            self._frame, self._arrived = frame, now

    def get(self) -> tuple[int, np.ndarray | None, float]:
        """How many frames there have been, the newest one, and when it arrived."""
        with self._lock:
            return self._number, self._frame, self._arrived


class Capture(Protocol):
    def grab(self) -> bool: ...
    def retrieve(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


def _next_frame(capture: Capture) -> tuple[bool, np.ndarray | None]:
    """The next frame, and whether there really is one.

    Not read(): on DirectShow it reports success when no frame arrived, and returns a picture
    that was never filled. retrieve() reports the failure.
    """
    if not capture.grab():
        return False, None
    return capture.retrieve()


class FrameSource(Protocol):
    latest: LatestFrame
    failed_reads: int
    error: str

    def poll(self) -> None: ...
    def close(self) -> None: ...


class Stream:
    """Reads a capture on a background thread."""

    def __init__(
        self,
        capture: Capture,
        *,
        interval: float = 0.0,
        reopen: Callable[[], Capture] | None = None,
    ) -> None:
        self.latest = LatestFrame()
        self.failed_reads = 0  # in a row
        self.error = ""
        self._capture = capture
        self._interval = interval  # paces video files; a camera paces itself
        self._reopen = reopen  # opens a video file again after it has ended
        self._stop = threading.Event()
        self._start()

    def _start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="camera-reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                ok, frame = _next_frame(self._capture)
                if ok and frame is not None:
                    self.failed_reads = 0
                    self.latest.put(fit_within(frame), time.monotonic())
                    if self._interval:
                        self._stop.wait(self._interval - (time.monotonic() - started))
                else:
                    self.failed_reads += 1
                    self._stop.wait(config.READ_RETRY_S)
                    if self._reopen:
                        return  # the video has ended; poll() opens it again
        except Exception as error:  # a reader that dies must say why
            self.error = f"reading failed: {type(error).__name__}: {error}"

    def poll(self) -> None:
        """Open a video again once it has ended. Main thread only.

        Seeking back to the start is not enough: after the end, Media Foundation (video
        files on Windows ARM64) returns no more frames from the same capture.
        """
        reopen = self._reopen
        if reopen and not (self._thread.is_alive() or self._stop.is_set() or self.error):
            self._capture.release()
            self._capture = reopen()
            self._start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(config.CLOSE_TIMEOUT_S)
        if self._thread.is_alive():
            # Releasing a capture while it is being read can crash.
            log.warning("the camera did not stop in time; leaving it open")
        else:
            self._capture.release()


def open_camera_source(camera: Camera) -> Stream:
    return Stream(open_camera(camera))


def open_video_source(path: Path) -> Stream:
    def open_file() -> cv2.VideoCapture:
        return cv2.VideoCapture(str(path))

    capture = open_file()
    if not capture.isOpened():
        capture.release()
        raise CameraError(f"OpenCV cannot read this video: {path}")
    rate = capture.get(cv2.CAP_PROP_FPS)
    if not 0 < rate <= 120:
        rate = config.FRAME_RATE
    log.info("playing %s at %.0f frames a second", path, rate)
    return Stream(capture, interval=1 / rate, reopen=open_file)


class Status(enum.Enum):
    STARTING = enum.auto()  # about to open, or open and waiting for the first frame
    WAITING = enum.auto()  # macOS is showing its permission dialog
    LIVE = enum.auto()
    STOPPED = enum.auto()  # open, but frames stopped arriving
    FAILED = enum.auto()  # could not open


class CameraController:
    """Decides what the camera is doing. Every method runs on the main thread."""

    def __init__(
        self,
        find: Callable[[], Sequence[Camera]],
        open_source: Callable[[Camera], FrameSource],
        *,
        choose: Callable[[Sequence[Camera]], Camera | None] = choose_camera,
        wait_for_permission: bool = False,
    ) -> None:
        self.status = Status.STARTING
        self.camera: Camera | None = None
        self.reason = ""
        self._find = find
        self._open_source = open_source
        self._choose = choose
        self._wait_for_permission = wait_for_permission
        self._permission_deadline = 0.0
        self._source: FrameSource | None = None
        self._open_at: float | None = None
        self._opened_at = 0.0
        self._seen = 0

    @property
    def name(self) -> str:
        return self.camera.name if self.camera else "no camera"

    def frame(self) -> np.ndarray | None:
        return self._source.latest.get()[1] if self._source else None

    def start(self, now: float) -> None:
        cameras = self._find()
        log.info("cameras found: %s", describe(cameras))
        self._permission_deadline = now + config.PERMISSION_WAIT_S
        self._select(self._choose(cameras), now)

    def switch(self, now: float) -> bool:
        """Move to the next camera. False if the working camera is the only one."""
        cameras = self._find()
        if self.status is Status.LIVE and len(cameras) < 2:
            return False
        log.info("switching camera; found: %s", describe(cameras))
        self.close()
        self._select(next_camera(cameras, self.camera), now)
        return True

    def poll(self, now: float) -> None:
        """Open when due, and notice frames arriving or stopping."""
        if self._open_at is not None:
            if now >= self._open_at:
                self._open(now)
            return
        source = self._source
        if source is None:
            return
        source.poll()  # a video that has ended is opened again here
        number, frame, arrived = source.latest.get()
        if number != self._seen and frame is not None:
            self._seen = number
            if self.status is not Status.LIVE:
                log.info("%s: receiving %d x %d", self.name, frame.shape[1], frame.shape[0])
                self.status, self.reason = Status.LIVE, ""
            return
        if self.status is Status.STOPPED:
            return
        if source.error:
            self._stopped(source.error, source)
        elif self.status is Status.STARTING:
            if now - self._opened_at > config.FIRST_FRAME_TIMEOUT_S:
                wait = config.FIRST_FRAME_TIMEOUT_S
                self._stopped(f"opened, but no frame arrived in {wait:.0f} s", source)
        elif now - arrived > config.STALL_TIMEOUT_S:
            self._stopped(f"no new frame for {config.STALL_TIMEOUT_S:.0f} s", source)

    def close(self) -> None:
        self._open_at = None
        if self._source is not None:
            self._source.close()
            self._source = None

    def _select(self, camera: Camera | None, now: float) -> None:
        if camera is None:
            self._failed("no camera found")
            return
        self.camera = camera
        self.status, self.reason = Status.STARTING, ""
        self._open_at = now + config.OPEN_DELAY_S

    def _open(self, now: float) -> None:
        assert self.camera is not None
        self._open_at = None
        try:
            self._source = self._open_source(self.camera)
        except CameraError as error:
            waiting = self._wait_for_permission and not error.denied
            if waiting and now < self._permission_deadline:
                if self.status is not Status.WAITING:
                    seconds = config.PERMISSION_WAIT_S
                    log.warning("%s. Retrying every second for up to %.0f s.", error, seconds)
                self.status, self.reason = Status.WAITING, str(error)
                self._open_at = now + config.OPEN_RETRY_S
            else:
                self._failed(str(error))
            return
        self._wait_for_permission = False  # one successful open settles permission
        self.status, self.reason = Status.STARTING, ""
        self._opened_at, self._seen = now, 0

    def _stopped(self, why: str, source: FrameSource) -> None:
        self.status = Status.STOPPED
        self.reason = f"{why} ({source.failed_reads} failed reads)"
        log.warning("%s stopped: %s. Press C to try another camera.", self.name, self.reason)

    def _failed(self, reason: str) -> None:
        self.status, self.reason = Status.FAILED, reason
        log.error("camera failed: %s", reason)
        for line in permission_help():
            log.error("  %s", line)
