"""The way up from menus and instruments: hold a fingertip or the wrist on the Back button."""

from collections.abc import Callable

import numpy as np

from tenfold import config
from tenfold.modes.base import ModeRequest, View
from tenfold.modes.dwell import Dwell
from tenfold.tracking import HandState
from tenfold.ui import back as art

TOUCHING = [0, 8, 12]  # the wrist and the tips of the index and middle fingers


class Back:
    def __init__(self, to: ModeRequest, view: Callable[[], View]) -> None:
        self.to = to
        self.touched = False  # a hand is on the button now
        self._view = view
        # Blocked, so that a hand already there as the screen opens has to leave first.
        self._dwell = Dwell(config.MENU_DWELL_S, (1,), blocked=1)

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        view = self._view()
        left, top, width, height = art.area(view.width, view.height)
        self.touched = any(
            left <= x < left + width and top <= y < top + height
            for hand in state.hands
            for x, y in view.points(hand.observation.image_px[TOUCHING])
        )
        return self.to if self._dwell.update(1 if self.touched else None, now) else None

    def draw(self, canvas: np.ndarray) -> None:
        art.button(canvas, self._dwell.progress)
