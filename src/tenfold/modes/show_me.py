"""Show me: hold up the number asked for, as fast as you can."""

import random
from collections.abc import Callable

from tenfold import config
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.dwell import Dwell
from tenfold.modes.timed import TimedGame

SCORE_KEY = "show_me"  # the name of this game's best score in the settings


class ShowMe(TimedGame):
    def __init__(
        self,
        *,
        rng: random.Random,
        best: int,
        save_best: Callable[[int], None],
    ) -> None:
        super().__init__(
            limit=config.ROUND_LIMIT_S,
            again=ModeRequest(Screen.SHOW_ME),
            best=best,
            save_best=save_best,
        )
        self.target: int | None = None
        self._rng = rng

    def _ask(self, total: int | None) -> Dwell:
        """A number that is neither the last one nor already held up."""
        taken = (self.target, total)
        numbers = [n for n in range(1, config.MAX_TOTAL + 1) if n not in taken]
        self.target = self._rng.choice(numbers)
        # The number is not the total on screen now, so matching it always takes a change.
        return Dwell(config.MATCH_HOLD_S, (self.target,))

    def _words(self) -> str:
        return f"Show me {self.target}"
