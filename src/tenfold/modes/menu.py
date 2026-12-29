"""The start screen: four cards, chosen with fingers or keys."""

import numpy as np

from tenfold import config
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.dwell import Dwell
from tenfold.tracking import HandState
from tenfold.ui import game

CARDS = {  # in the order of their numbers
    Screen.COUNT: ("Count", "Live finger count"),
    Screen.SHOW_ME: ("Show me", "Match the number"),
    Screen.MATH: ("Math", "Answer with fingers"),
    Screen.RPS: ("Rock Paper Scissors", "Beat the computer"),
}
CHOICES = dict(enumerate(CARDS, start=1))
# macOS draws these effects into the camera picture when it sees some hand gestures.
MAC_TIP = "Seeing balloons or fireworks? Turn off Reactions in the menu bar's camera menu."


class Menu:
    def __init__(self, total: int | None, *, tip: str = "") -> None:
        """`total` is what is held up as the menu opens, so that it does not choose at once."""
        self._dwell = Dwell(config.MENU_DWELL_S, CHOICES, blocked=total)
        self._tip = tip

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        chosen = self._dwell.update(state.total, now)
        return None if chosen is None else ModeRequest(CHOICES[chosen])

    def key(self, key: str, now: float) -> ModeRequest | None:
        screen = {str(number): screen for number, screen in CHOICES.items()}.get(key)
        return None if screen is None else ModeRequest(screen)

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        game.menu(canvas, list(CARDS.values()), self._dwell.held, self._dwell.progress, self._tip)
