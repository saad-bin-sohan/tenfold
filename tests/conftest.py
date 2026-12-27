import numpy as np
import pytest

from tenfold.camera import Camera, CameraError, LatestFrame


class FakeSource:
    """Stands in for a camera stream. Tests push frames by hand."""

    def __init__(self) -> None:
        self.latest = LatestFrame()
        self.failed_reads = 0
        self.error = ""
        self.closed = False

    def push(self, now: float = 0.0, frame: np.ndarray | None = None) -> None:
        self.latest.put(np.zeros((720, 1280, 3), np.uint8) if frame is None else frame, now)

    def poll(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeOpener:
    """Stands in for opening a camera. Raises the queued errors first."""

    def __init__(self) -> None:
        self.errors: list[CameraError] = []
        self.opened: list[str] = []
        self.sources: list[FakeSource] = []

    def __call__(self, camera: Camera) -> FakeSource:
        if self.errors:
            raise self.errors.pop(0)
        self.opened.append(camera.name)
        self.sources.append(FakeSource())
        return self.sources[-1]


@pytest.fixture
def opener() -> FakeOpener:
    return FakeOpener()
