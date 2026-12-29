"""What every screen has in common."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Protocol

import numpy as np

from tenfold.tracking import HandState


class Screen(Enum):
    MENU = auto()
    COUNT = auto()
    SHOW_ME = auto()
    MATH = auto()
    RPS = auto()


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
