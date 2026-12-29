"""Show me: hold up the number asked for, as fast as you can."""

import random
from collections.abc import Callable
from enum import Enum, auto

import numpy as np

from tenfold import config
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.dwell import Dwell
from tenfold.modes.results import Results
from tenfold.tracking import HandState
from tenfold.ui import game, hud

SCORE_KEY = "show_me"  # the name of this game's best score in the settings


class Phase(Enum):
    READY = auto()  # a moment before the first number
    ROUND = auto()  # a number is up and the clock is running
    SCORED = auto()  # what that round earned
    OVER = auto()


class ShowMe:
    """Ten rounds. The clock only runs while the game is being updated, so it waits while the
    picture is gone or the key list covers it.
    """

    def __init__(
        self,
        *,
        rng: random.Random,
        best: int,
        save_best: Callable[[int], None],
    ) -> None:
        self._rng = rng
        self._save_best = save_best
        self.best = best
        self.new_best = False
        self.phase = Phase.READY
        self.round = 1
        self.target: int | None = None
        self.score = 0
        self.points = 0  # for the round just ended
        self.times: list[float] = []  # seconds taken in each round that was hit
        self._elapsed = 0.0  # seconds watched in this phase
        self._looked: float | None = None
        self._left = 1.0  # share of the time limit not yet used
        self._hold: Dwell | None = None  # the match in the current round
        self._results: Results | None = None

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        if self._looked is not None:
            self._elapsed += min(now - self._looked, config.GAP_S)
        self._looked = now
        match self.phase:
            case Phase.READY if self._elapsed >= config.GET_READY_S:
                self._ask(state.total)
            case Phase.ROUND:
                self._play(state.total, now)
            case Phase.SCORED if self._elapsed >= config.ROUND_RESULT_S:
                if self.round < config.ROUNDS:
                    self.round += 1
                    self._ask(state.total)
                else:
                    self.phase = Phase.OVER
                    self._results = Results(Screen.SHOW_ME, state.total)
            case Phase.OVER if self._results is not None:
                return self._results.update(state, now)
        return None

    def key(self, key: str, now: float) -> ModeRequest | None:
        if self._results is not None:
            return self._results.key(key, now)
        if key == " " and self.phase is Phase.READY:
            self._elapsed = config.GET_READY_S  # the first number comes with the next update
        return None

    def _ask(self, total: int | None) -> None:
        """Start a round with a number that is neither the last one nor already held up."""
        taken = (self.target, total)
        numbers = [n for n in range(1, config.MAX_TOTAL + 1) if n not in taken]
        self.target = self._rng.choice(numbers)
        # The number is not the total on screen now, so matching it always takes a change.
        self._hold = Dwell(config.MATCH_HOLD_S, (self.target,))
        self.phase, self._elapsed, self._left = Phase.ROUND, 0.0, 1.0

    def _play(self, total: int | None, now: float) -> None:
        assert self._hold is not None
        self._left = max(0.0, 1 - self._elapsed / config.ROUND_LIMIT_S)
        if self._hold.update(total, now) is not None:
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
                ("Rounds hit", f"{len(self.times)} / {config.ROUNDS}"),
                ("Average time", average),
                ("New best!" if self.new_best else "Best score", str(self.best)),
            ]
            self._results.draw(canvas, self.score, rows, cheer=self.new_best)
            return
        game.score_card(canvas, "SCORE", self.score, at_left=True)
        game.score_card(canvas, "BEST", self.best, at_left=False)
        words, bar = "Get ready", None
        if self.phase is Phase.ROUND:
            words, bar = f"Show me {self.target}", self._left
        elif self.phase is Phase.SCORED:
            words, bar = f"+{self.points}" if self.points else "Time's up", self._left
        heading = f"ROUND {self.round} / {config.ROUNDS}"
        hit = self.phase is Phase.SCORED and self.points > 0
        game.target_card(canvas, heading, words, bar=bar, good=hit)
        hud.total(canvas, state.total)
        if self.phase is Phase.ROUND and self._hold is not None and self._hold.held is not None:
            game.hold_ring(canvas, self._hold.progress)
        hud.key_hints(canvas, ("M menu",))
