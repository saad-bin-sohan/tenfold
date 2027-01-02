from pathlib import Path

import numpy as np
import pytest

from tenfold.camera import Camera, CameraError, LatestFrame
from tenfold.detector import HandObservation
from tenfold.tracking import HandState, TrackedHand
from tenfold.ui import draw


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


class FakeAudio:
    """Stands in for the sound output and notes what it was asked to do."""

    def __init__(self) -> None:
        self.working = True
        self.started = False
        self.closed = False
        self.played: list[tuple] = []  # sound, gain, delay, group
        self.damped: list[tuple] = []  # group, fade
        self.volumes: list[float] = []

    def start(self) -> None:
        self.started = True

    def play(self, sound, gain, *, delay=0.0, group=None) -> None:
        self.played.append((sound, gain, delay, group))

    def damp(self, group, *, fade) -> None:
        self.damped.append((group, fade))

    def set_volume(self, level) -> None:
        self.volumes.append(level)

    def details(self) -> list[str]:
        return ["sound as the fake tells it"]

    def close(self) -> None:
        self.closed = True


class FakeBank:
    """A note's sound is one sample holding its number, so that tests can read what was played."""

    def __init__(self) -> None:
        self.prepared: dict[str, list[tuple[int, int]]] = {}  # instrument: (midi, twin)
        self.asked: list[tuple[str, int, int]] = []  # instrument, midi, twin

    def note(self, instrument: str, midi: int, twin: int = 0) -> np.ndarray:
        self.asked.append((instrument, midi, twin))
        return np.full(1, midi, np.float32)

    def prepare(self, instrument: str, notes) -> None:
        self.prepared[instrument] = list(notes)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch) -> Path:
    """A throwaway home folder, so no test touches real settings or pictures."""
    folder = tmp_path / "home"
    folder.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(folder))
    monkeypatch.setenv("APPDATA", str(folder / "AppData"))
    monkeypatch.setenv("XDG_DATA_HOME", str(folder / "share"))
    return folder


@pytest.fixture
def opener() -> FakeOpener:
    return FakeOpener()


def _hands(total: int | None) -> HandState:
    """Hands that hold up `total` fingers. Only the counts mean anything."""
    if total is None:
        return HandState()
    nothing = HandObservation("Left", 1.0, np.zeros((21, 2)), np.zeros((21, 3)))
    counts = [5, total - 5] if total > 5 else [total]
    return HandState(
        tuple(
            TrackedHand(i, ("Left", "Right")[i], nothing, (n > 0, n > 1, n > 2, n > 3, n > 4))
            for i, n in enumerate(counts)
        )
    )


@pytest.fixture
def showing():
    return _hands


@pytest.fixture
def screen(monkeypatch) -> list[str]:
    """Every string drawn, in order: what a player could read."""
    strings: list[str] = []
    real_text = draw.text

    def note(image, string, *args, **style):
        strings.append(string)
        real_text(image, string, *args, **style)

    monkeypatch.setattr(draw, "text", note)
    return strings
