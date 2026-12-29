"""The end of a game: what happened, then 1 to play again or 2 for the menu."""

from collections.abc import Sequence

import numpy as np

from tenfold import config
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.dwell import Dwell
from tenfold.tracking import HandState
from tenfold.ui import game, theme


class Results:
    def __init__(self, again: ModeRequest, total: int | None) -> None:
        """`again` asks for the game just played; `total` is what is held up as it ends."""
        self._choices = {1: again, 2: ModeRequest(Screen.MENU)}
        self._dwell = Dwell(config.RESULT_DWELL_S, self._choices, blocked=total)

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        chosen = self._dwell.update(state.total, now)
        return None if chosen is None else self._choices[chosen]

    def key(self, key: str, now: float) -> ModeRequest | None:
        number = {"1": 1, " ": 1, "2": 2}.get(key)
        return None if number is None else self._choices[number]

    def draw(
        self,
        canvas: np.ndarray,
        score: int | str,
        rows: Sequence[tuple[str, str]],
        *,
        cheer: bool,
        heading: str = "FINAL SCORE",
        heading_color: tuple[int, int, int] = theme.MUTED,
    ) -> None:
        held, progress = self._dwell.held, self._dwell.progress
        game.results(
            canvas,
            score,
            rows,
            held,
            progress,
            cheer=cheer,
            heading=heading,
            heading_color=heading_color,
        )
