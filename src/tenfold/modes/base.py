"""What every screen has in common."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Protocol, runtime_checkable

import numpy as np

from tenfold.tracking import HandState


class Screen(Enum):
    MENU = auto()
    GAMES = auto()
    MUSIC = auto()
    COUNT = auto()
    SHOW_ME = auto()
    MATH = auto()
    RPS = auto()
    GUITAR = auto()
    UKULELE = auto()
    PIANO = auto()
    DRUMS = auto()
    SONGS = auto()


@dataclass(frozen=True)
class View:
    """The picture on screen, for screens that care where on it a hand is."""

    width: int
    height: int
    mirrored: bool

    def points(self, image_px: np.ndarray) -> np.ndarray:
        """Places in the camera frame, as they appear on screen."""
        return image_px * (-1, 1) + (self.width, 0) if self.mirrored else image_px


@dataclass(frozen=True)
class ModeRequest:
    """A screen asking the app to open another one."""

    mode: Screen
    options: Mapping[str, Any] = field(default_factory=dict)


class Mode(Protocol):
    """One screen. `now` is in seconds and only moves forward."""

    def update(self, state: HandState, now: float) -> ModeRequest | None: ...
    def key(self, key: str, now: float) -> ModeRequest | None: ...
    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None: ...


@runtime_checkable
class Layered(Protocol):
    """A screen with something to draw behind the hands, such as the instrument they play."""

    def draw_under(self, canvas: np.ndarray, state: HandState, now: float) -> None: ...
