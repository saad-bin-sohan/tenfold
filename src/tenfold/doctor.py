"""`tenfold doctor`: check that everything the app needs is working."""

import hashlib
import platform
import sys
import time
from collections.abc import Callable, Sequence
from importlib import metadata
from pathlib import Path

from tenfold import config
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
    write: Callable[[str], None] = print,
    find: Callable[[], Sequence[Camera]] = list_cameras,
    open_source: Callable[[Camera], FrameSource] = open_camera_source,
) -> int:
    """Exit code 0 means healthy."""
    healthy = True

    def check(ok: bool, message: str) -> None:
        nonlocal healthy
        healthy = healthy and ok
        write(f"  {'ok  ' if ok else 'FAIL'}  {message}")

    write("Tenfold doctor")
    check(sys.version_info[:2] == (3, 14), f"Python {platform.python_version()} ({_system()})")
    # Read from package metadata: importing MediaPipe is slow and noisy.
    for package in ("mediapipe", "opencv-contrib-python", "numpy"):
        version = _version(package)
        check(version is not None, f"{package} {version or 'is not installed'}")
    if _version("opencv-python"):
        check(False, "opencv-python is also installed and clashes with the other; remove it")
    problem = model_problem()
    check(problem is None, problem or "hand model verified")
    if camera:
        _check_camera(check, write, find, open_source)
    write("All checks passed." if healthy else "Some checks failed.")
    return 0 if healthy else 1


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
