"""Short screens that ask which kind of a thing, before the screen itself."""

import numpy as np

from tenfold import config
from tenfold.modes.back import Back
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.menu import CardMenu
from tenfold.tracking import HandState
from tenfold.ui import game

GUITAR_CARDS = (("Steel strings", "Bright and ringing"), ("Nylon strings", "Soft and warm"))


class GuitarPicker(CardMenu):
    """The first screen of the guitar: 1 for steel strings, 2 for nylon."""

    def __init__(self, total: int | None, *, back: Back | None = None) -> None:
        requests = [ModeRequest(Screen.GUITAR, {"strings": name}) for name in config.GUITAR_TYPES]
        super().__init__(total, requests, seconds=config.MENU_DWELL_S, back=back)

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        game.menu(
            canvas,
            GUITAR_CARDS,
            self._dwell.held,
            self._dwell.progress,
            "",
            title="Guitar",
            ask="Hold up 1 or 2 fingers to choose, or press 1 or 2",
            hints=("M menu", "Esc back", "Q quit"),
        )
        self.draw_back(canvas)
