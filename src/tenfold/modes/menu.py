"""Screens of numbered cards, chosen with fingers or keys. The start screen is one."""

from collections.abc import Sequence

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
# macOS draws these effects into the camera picture when it sees some hand gestures.
MAC_TIP = "Seeing balloons or fireworks? Turn off Reactions in the menu bar's camera menu."


class CardMenu:
    """Choosing card 1, 2 and so on asks for the first, second and so on of `requests`."""

    def __init__(
        self, total: int | None, requests: Sequence[ModeRequest], *, seconds: float
    ) -> None:
        """`total` is what is held up as the screen opens, so that it does not choose at once."""
        self._requests = dict(enumerate(requests, start=1))
        self._dwell = Dwell(seconds, self._requests, blocked=total)

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        chosen = self._dwell.update(state.total, now)
        return None if chosen is None else self._requests[chosen]

    def key(self, key: str, now: float) -> ModeRequest | None:
        return {str(number): request for number, request in self._requests.items()}.get(key)


class Menu(CardMenu):
    def __init__(self, total: int | None, *, tip: str = "") -> None:
        requests = [ModeRequest(screen) for screen in CARDS]
        super().__init__(total, requests, seconds=config.MENU_DWELL_S)
        self._tip = tip

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        game.menu(canvas, list(CARDS.values()), self._dwell.held, self._dwell.progress, self._tip)
