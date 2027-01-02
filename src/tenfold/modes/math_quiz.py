"""Math: work out the sum and hold up the answer."""

import functools
import itertools
import random
from collections.abc import Callable, Collection
from dataclasses import dataclass

import numpy as np

from tenfold import config
from tenfold.modes.back import Back
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.dwell import Dwell
from tenfold.modes.menu import CardMenu
from tenfold.modes.timed import TimedGame
from tenfold.tracking import HandState
from tenfold.ui import game, theme

MINUS = "\u2212"  # a true minus sign, as wide as the plus


@dataclass(frozen=True)
class Level:
    name: str
    terms: int  # how many numbers a question has
    largest: int  # the largest any of them can be
    limit: float  # seconds to answer
    score_key: str  # the name of this level's best score in the settings


EASY = Level("Easy", 2, 5, config.EASY_LIMIT_S, "math_easy")
HARD = Level("Hard", 3, config.MAX_TOTAL, config.HARD_LIMIT_S, "math_hard")
LEVELS = (EASY, HARD)  # in the order of their numbers
LEVEL_CARDS = (
    (EASY.name, f"Two numbers, {EASY.limit:.0f} seconds"),
    (HARD.name, f"Three numbers, {HARD.limit:.0f} seconds"),
)


@dataclass(frozen=True)
class Question:
    numbers: tuple[int, ...]
    signs: tuple[str, ...]  # "+" or MINUS, one between each two numbers

    @functools.cached_property
    def partials(self) -> tuple[int, ...]:
        """The result so far after each number, reading from the left."""
        rest = zip(self.signs, self.numbers[1:], strict=True)
        steps = (number if sign == "+" else -number for sign, number in rest)
        return tuple(itertools.accumulate(steps, initial=self.numbers[0]))

    @property
    def answer(self) -> int:
        return self.partials[-1]

    def __str__(self) -> str:
        rest = zip(self.signs, self.numbers[1:], strict=True)
        return " ".join([str(self.numbers[0]), *(f"{sign} {number}" for sign, number in rest)])


@functools.cache
def questions(level: Level) -> tuple[Question, ...]:
    """Every question a level may ask: the result never drops below zero on the way, and the
    answer can be shown on two hands.
    """
    every = (
        Question(numbers, signs)
        for numbers in itertools.product(range(level.largest + 1), repeat=level.terms)
        for signs in itertools.product(("+", MINUS), repeat=level.terms - 1)
    )
    return tuple(q for q in every if min(q.partials) >= 0 and q.answer <= config.MAX_TOTAL)


def next_question(rng: random.Random, level: Level, avoid: Collection[int | None]) -> Question:
    """A question whose answer is not one of `avoid`, each such question being as likely."""
    pool = questions(level)
    while True:  # only an answer or two are ruled out, so this soon ends
        question = rng.choice(pool)
        if question.answer not in avoid:
            return question


class MathLevels(CardMenu):
    """The first screen of the quiz: 1 for Easy, 2 for Hard."""

    def __init__(self, total: int | None, *, back: Back | None = None) -> None:
        requests = [ModeRequest(Screen.MATH, {"level": level}) for level in LEVELS]
        super().__init__(total, requests, seconds=config.LEVEL_DWELL_S, back=back)

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        game.menu(
            canvas,
            LEVEL_CARDS,
            self._dwell.held,
            self._dwell.progress,
            "To answer 0, show a closed fist.",
            title="Math",
            ask="Hold up 1 or 2 fingers to choose, or press 1 or 2",
            hints=("M menu", "Esc back", "Q quit"),
        )
        self.draw_back(canvas)


class MathQuiz(TimedGame):
    round_name = "QUESTION"
    hits_name = "Correct"

    def __init__(
        self,
        level: Level,
        *,
        rng: random.Random,
        best: int,
        save_best: Callable[[int], None],
    ) -> None:
        super().__init__(
            limit=level.limit,
            again=ModeRequest(Screen.MATH, {"level": level}),
            best=best,
            save_best=save_best,
        )
        self.level = level
        self.question: Question | None = None
        self.best_heading = f"{level.name.upper()} BEST"
        self.best_name = f"{level.name} best"
        self._rng = rng
        self._wrong: int | None = None  # the last total held that was not the answer

    def _ask(self, total: int | None) -> Dwell:
        """A question whose answer is neither the last one nor what is held up, so that answering
        takes a change of hands and no question comes twice in a row.
        """
        last = None if self.question is None else self.question.answer
        self.question = next_question(self._rng, self.level, (last, total))
        self._wrong = None
        # Every total can be held, so the ring does not give the answer away. A fist is 0; no
        # hand is not.
        return Dwell(config.ANSWER_HOLD_S, range(config.MAX_TOTAL + 1), blocked=total)

    def _words(self) -> str:
        return f"{self.question} = ?"

    def _accept(self, chosen: int) -> bool:
        assert self.question is not None
        if chosen == self.question.answer:
            return True
        self._wrong = chosen  # no penalty: the clock just runs on
        return False

    def _missed(self, heading: str) -> tuple[str, str]:
        assert self.question is not None
        return "TIME'S UP", f"{self.question} = {self.question.answer}"

    def _pause(self) -> float:
        return config.ROUND_RESULT_S if self.points else config.ANSWER_SHOWN_S

    def _draw_hold(self, canvas: np.ndarray, total: int | None) -> None:
        judged = self._hold is not None and self._hold.held is None
        if judged and total is not None and total == self._wrong:
            game.hold_ring(canvas, 0.0, "not quite", theme.MUTED)
        else:
            super()._draw_hold(canvas, total)
