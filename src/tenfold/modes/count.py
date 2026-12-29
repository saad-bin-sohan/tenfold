"""Count mode: each hand's count and the total."""

from collections.abc import Callable

import numpy as np

from tenfold.modes.base import ModeRequest
from tenfold.tracking import HandState
from tenfold.ui import hud


class Count:
    def __init__(self, *, mirrored: Callable[[], bool], fps: Callable[[float], float]) -> None:
        self._mirrored = mirrored  # asked at each draw, as V changes it
        self._fps = fps

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        return None

    def key(self, key: str, now: float) -> ModeRequest | None:
        return None

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        hud.count_screen(canvas, state, mirrored=self._mirrored(), fps=self._fps(now))
