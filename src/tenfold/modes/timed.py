"""Ten rounds against the clock: what "Show me" and the math quiz have in common."""

from collections.abc import Callable
from enum import Enum, auto

import numpy as np

from tenfold import config
from tenfold.modes.base import ModeRequest
from tenfold.modes.dwell import Dwell
from tenfold.modes.results import Results
from tenfold.tracking import HandState
from tenfold.ui import game, hud


class Phase(Enum):
    READY = auto()  # a moment before the first round
    ROUND = auto()  # something is asked for and the clock is running
    SCORED = auto()  # what that round earned
    OVER = auto()


class TimedGame:
    """Rounds answered by holding up fingers, scored by speed, then the results.

    The clock only runs while the game is being updated, so it waits while the picture is gone or
    the key list covers it.

    A game sets up each round in `_ask` and says what it asks for in `_words`. It may also change
    the names below and the other methods that start with an underscore.
    """

    round_name = "ROUND"
    hits_name = "Rounds hit"
    best_heading = "BEST"  # on the card during the game
    best_name = "Best score"  # on the results screen

    def __init__(
        self,
        *,
        limit: float,
        again: ModeRequest,
        best: int,
        save_best: Callable[[int], None],
    ) -> None:
        """`limit` is the time for one round; `again` asks for this game once more."""
        self.limit = limit
        self.best = best
        self.new_best = False
        self.phase = Phase.READY
        self.round = 1
        self.score = 0
        self.points = 0  # for the round just ended
        self.times: list[float] = []  # seconds taken in each round that was hit
        self._again = again
        self._save_best = save_best
        self._elapsed = 0.0  # seconds watched in this phase
        self._looked: float | None = None
        self._left = 1.0  # share of the time limit not yet used
        self._hold: Dwell | None = None  # the answer in the current round
        self._results: Results | None = None

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        if self._looked is not None:
            self._elapsed += min(now - self._looked, config.GAP_S)
        self._looked = now
        match self.phase:
            case Phase.READY if self._elapsed >= config.GET_READY_S:
                self._start(state.total)
            case Phase.ROUND:
                self._play(state.total, now)
            case Phase.SCORED if self._elapsed >= self._pause():
                if self.round < config.ROUNDS:
                    self.round += 1
                    self._start(state.total)
                else:
                    self.phase = Phase.OVER
                    self._results = Results(self._again, state.total)
            case Phase.OVER if self._results is not None:
                return self._results.update(state, now)
        return None

    def key(self, key: str, now: float) -> ModeRequest | None:
        if self._results is not None:
            return self._results.key(key, now)
        if key == " " and self.phase is Phase.READY:
            self._elapsed = config.GET_READY_S  # the first round comes with the next update
        return None

    def _ask(self, total: int | None) -> Dwell:
        """Set up the next round, given what is held up now. Returns how it is answered."""
        raise NotImplementedError

    def _words(self) -> str:
        """What the running round asks for."""
        raise NotImplementedError

    def _accept(self, chosen: int) -> bool:
        """Whether a total that has been held long enough answers the round."""
        return True

    def _missed(self, heading: str) -> tuple[str, str]:
        """The heading and words of a round that ran out of time."""
        return heading, "Time's up"

    def _pause(self) -> float:
        """How long what a round earned stays up."""
        return config.ROUND_RESULT_S

    def _draw_hold(self, canvas: np.ndarray, total: int | None) -> None:
        """Beside the total, while an answer is being held."""
        if self._hold is not None and self._hold.held is not None:
            game.hold_ring(canvas, self._hold.progress)

    def _start(self, total: int | None) -> None:
        self._hold = self._ask(total)
        self.phase, self._elapsed, self._left = Phase.ROUND, 0.0, 1.0

    def _play(self, total: int | None, now: float) -> None:
        assert self._hold is not None
        self._left = max(0.0, 1 - self._elapsed / self.limit)
        chosen = self._hold.update(total, now)
        if chosen is not None and self._accept(chosen):
            self.times.append(self._elapsed)
            self._end_round(config.HIT_POINTS + round(config.SPEED_POINTS * self._left))
        elif self._left <= 0:
            self._end_round(0)

    def _end_round(self, points: int) -> None:
        self.points = points
        self.score += points
        self.phase, self._elapsed = Phase.SCORED, 0.0
        if self.round == config.ROUNDS and self.score > self.best:  # finished games only
            self.best, self.new_best = self.score, True
            self._save_best(self.score)

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        if self._results is not None:
            average = f"{sum(self.times) / len(self.times):.1f} s" if self.times else "—"
            rows = [
                (self.hits_name, f"{len(self.times)} / {config.ROUNDS}"),
                ("Average time", average),
                ("New best!" if self.new_best else self.best_name, str(self.best)),
            ]
            self._results.draw(canvas, self.score, rows, cheer=self.new_best)
            return
        game.score_card(canvas, "SCORE", self.score, at_left=True)
        game.score_card(canvas, self.best_heading, self.best, at_left=False)
        heading = f"{self.round_name} {self.round} / {config.ROUNDS}"
        words, bar = "Get ready", None
        if self.phase is Phase.ROUND:
            words, bar = self._words(), self._left
        elif self.phase is Phase.SCORED:
            bar = self._left
            if self.points:
                words = f"+{self.points}"
            else:
                heading, words = self._missed(heading)
        hit = self.phase is Phase.SCORED and self.points > 0
        game.target_card(canvas, heading, words, bar=bar, good=hit)
        hud.total(canvas, state.total)
        if self.phase is Phase.ROUND:
            self._draw_hold(canvas, state.total)
        hud.key_hints(canvas, ("M menu",))
