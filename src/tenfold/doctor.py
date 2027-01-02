"""`tenfold doctor`: check that everything the app needs is working."""

import contextlib
import platform
import sys
import time
from collections.abc import Callable, Sequence
from importlib import metadata

import numpy as np

from tenfold import config
from tenfold.audio.engine import default_output
from tenfold.camera import (
    Camera,
    CameraController,
    FrameSource,
    Status,
    describe,
    list_cameras,
    open_camera_source,
    permission_help,
)
from tenfold.detector import Detector, HandDetector, model_problem


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _system() -> str:
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0]}, {platform.machine()}"
    return f"{platform.system()} {platform.release()}, {platform.machine()}"


def run_doctor(
    *,
    camera: bool = True,
    debug: bool = False,
    write: Callable[[str], None] = print,
    find: Callable[[], Sequence[Camera]] = list_cameras,
    open_source: Callable[[Camera], FrameSource] = open_camera_source,
    load_detector: Callable[..., Detector] = HandDetector,
    find_output: Callable[[], str] = default_output,
) -> int:
    """Exit code 0 means healthy."""
    healthy = True

    def check(ok: bool, message: str) -> None:
        nonlocal healthy
        healthy = healthy and ok
        write(f"  {'ok  ' if ok else 'FAIL'}  {message}")

    write("Tenfold doctor")
    check(sys.version_info[:2] == (3, 14), f"Python {platform.python_version()} ({_system()})")
    # Read from package metadata, so a package that cannot be imported is still listed.
    for package in ("mediapipe", "opencv-contrib-python", "numpy", "sounddevice"):
        version = _version(package)
        check(version is not None, f"{package} {version or 'is not installed'}")
    if _version("opencv-python"):
        check(False, "opencv-python is also installed and clashes with the other; remove it")
    problem = model_problem()
    check(problem is None, problem or "hand model verified")
    if problem is None:
        _check_detector(check, lambda: load_detector(quiet=not debug))
    _check_sound(write, find_output)
    if camera:
        _check_camera(check, write, find, open_source)
    write("All checks passed." if healthy else "Some checks failed.")
    return 0 if healthy else 1


def _check_detector(check: Callable[[bool, str], None], load: Callable[[], Detector]) -> None:
    """Load the model and run it once, on a blank picture."""
    blank = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), np.uint8)
    try:
        with contextlib.closing(load()) as detector:
            detector.detect(blank, 0)
    except Exception as error:  # whatever stops MediaPipe here is what the user needs to see
        check(False, f"hand tracking does not run: {type(error).__name__}: {error}")
    else:
        check(True, "hand tracking runs on a blank frame")


def _check_sound(write: Callable[[str], None], find_output: Callable[[], str]) -> None:
    """Name the sound output. Without one the app still runs, so this only ever warns."""
    try:
        name = find_output()
    except Exception as error:  # no PortAudio, no device: the reason is what helps
        write(f"  warn  no sound output: {type(error).__name__}: {error}")
    else:
        write(f"  ok    sound output: {name}")


def _check_camera(
    check: Callable[[bool, str], None],
    write: Callable[[str], None],
    find: Callable[[], Sequence[Camera]],
    open_source: Callable[[Camera], FrameSource],
) -> None:
    cameras = find()
    check(bool(cameras), f"cameras: {describe(cameras)}")
    if not cameras:
        return
    controller = CameraController(
        lambda: cameras, open_source, wait_for_permission=sys.platform == "darwin"
    )
    try:
        controller.start(time.monotonic())
        asked = False
        while controller.status in (Status.STARTING, Status.WAITING):
            if controller.status is Status.WAITING and not asked:
                write("  ...   waiting for you to allow camera access")
                asked = True
            time.sleep(0.05)
            controller.poll(time.monotonic())
        frame = controller.frame()
        if controller.status is Status.LIVE and frame is not None:
            size = f"{frame.shape[1]} x {frame.shape[0]}"
            check(True, f"{controller.name}: received a {size} frame")
        else:
            check(False, f"{controller.name}: {controller.reason}")
            for line in permission_help():
                write(f"        {line}")
    finally:
        controller.close()
