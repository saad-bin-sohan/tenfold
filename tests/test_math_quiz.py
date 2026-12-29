"""The math quiz: its questions over many seeds, and whole games under a fake clock."""

import itertools
import random

import numpy as np
import pytest

from tenfold import config
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.math_quiz import EASY, HARD, MathLevels, MathQuiz, next_question, questions
from tenfold.modes.timed import Phase
from tenfold.ui import game, theme

MINUS = "\u2212"
# How many numbers a question has, the largest of them, and the seconds to answer.
RULES = {"Easy": (2, 5, 10.0), "Hard": (3, 10, 15.0)}
BOTH = pytest.mark.parametrize("level", [EASY, HARD], ids=["easy", "hard"])


def written(numbers, signs) -> str:
    return " ".join(
        [str(numbers[0])] + [f"{s} {n}" for s, n in zip(signs, numbers[1:], strict=True)]
    )


def work_out(question: str) -> list[int]:
    """The result after each number of a question as it is written, from the left."""
    first, *rest = question.split()
    results = [int(first)]
    for sign, number in zip(rest[::2], rest[1::2], strict=True):
        assert sign in ("+", MINUS)
        results.append(results[-1] + (int(number) if sign == "+" else -int(number)))
    return results


def check_rules(question: str, level) -> int:
    """Fail if the question breaks a rule of its level. Returns its answer."""
    count, largest, _ = RULES[level.name]
    numbers = [int(number) for number in question.split()[::2]]
    assert len(numbers) == count, question
    assert all(0 <= number <= largest for number in numbers), question
    results = work_out(question)
    assert min(results) >= 0, question  # never below zero, even on the way
    assert 0 <= results[-1] <= 10, question  # two hands can show the answer
    return results[-1]


class Table:
    """A game, its clock and the hands in front of it."""

    def __init__(self, showing, level=EASY, *, seed=1, best=0, frame=1 / 30) -> None:
        self.saved: list[int] = []
        self.game = MathQuiz(level, rng=random.Random(seed), best=best, save_best=self.saved.append)
        self.showing = showing
        self.frame = frame  # seconds between two updates
        self.now = 100.0
        self.total: int | None = None

    def step(self) -> ModeRequest | None:
        self.now += self.frame
        return self.game.update(self.showing(self.total), self.now)

    def run(self, seconds: float) -> ModeRequest | None:
        """Carry on for a while, or until the game asks for another screen."""
        for _ in range(round(seconds / self.frame)):
            if (request := self.step()) is not None:
                return request
        return None

    def until(self, phase: Phase, limit: float = 200.0) -> None:
        for _ in range(round(limit / self.frame)):
            if self.game.phase is phase:
                return
            self.step()
        pytest.fail(f"still {self.game.phase} after {limit} s")

    @property
    def answer(self) -> int:
        assert self.game.question is not None
        return check_rules(str(self.game.question), self.game.level)

    @property
    def wrong(self) -> int:
        return (self.answer + 1) % 11

    def play_round(self, answer_after: float | None) -> None:
        """Lower the hands, then show the answer after so many seconds, or never."""
        self.until(Phase.ROUND)
        shown_at, self.total = self.now, None
        while self.game.phase is Phase.ROUND:
            if answer_after is not None and self.now - shown_at >= answer_after - 1e-9:
                self.total = self.answer
            self.step()

    def texts(self, screen: list[str]) -> set[str]:
        screen.clear()
        self.game.draw(np.zeros((720, 1280, 3), np.uint8), self.showing(self.total), self.now)
        return set(screen)


def finished(showing, level=EASY, **options) -> Table:
    table = Table(showing, level, **options)
    for _ in range(config.ROUNDS):
        table.play_round(0.5)
    table.until(Phase.OVER)
    return table


def test_each_level_has_the_time_limit_of_its_rules():
    assert [(level.name, level.limit) for level in (EASY, HARD)] == [("Easy", 10), ("Hard", 15)]
    assert EASY.score_key != HARD.score_key


@BOTH
def test_a_level_can_ask_exactly_what_its_rules_allow(level):
    count, largest, _ = RULES[level.name]
    allowed = set()
    for numbers in itertools.product(range(largest + 1), repeat=count):
        for signs in itertools.product(("+", MINUS), repeat=count - 1):
            results = work_out(written(numbers, signs))
            if min(results) >= 0 and results[-1] <= 10:
                allowed.add(written(numbers, signs))
    pool = [str(question) for question in questions(level)]
    assert sorted(pool) == sorted(allowed)  # each of them once
    assert len(pool) == {"Easy": 57, "Hard": 1969}[level.name]


def test_examples_at_the_edges_of_the_rules():
    easy = {str(question) for question in questions(EASY)}
    hard = {str(question) for question in questions(HARD)}
    assert {"5 + 5", f"0 {MINUS} 0", f"5 {MINUS} 5"} <= easy
    assert not {f"3 {MINUS} 4", "6 + 1", "1 + 2 + 3"} & easy
    # On the way to the answer a result may pass 10, but not fall below 0.
    assert {f"6 + 5 {MINUS} 1", f"10 + 10 {MINUS} 10", f"10 {MINUS} 10 + 10"} <= hard
    assert not {f"8 {MINUS} 9 + 5", "7 + 4 + 0", f"5 {MINUS} 3 {MINUS} 3", "1 + 2"} & hard


@BOTH
def test_the_questions_over_many_seeds(level):
    answers, numbers, signs = set(), set(), set()
    for seed in range(5000):
        rng, hands = random.Random(seed), random.Random(seed + 1_000_000)
        last_question, last_answer = "", None
        for _ in range(10):
            held = hands.choice([None, *range(11)])
            question = str(next_question(rng, level, (last_answer, held)))
            answer = check_rules(question, level)
            assert question != last_question  # no immediate repeats
            assert answer not in (last_answer, held)
            last_question, last_answer = question, answer
            answers.add(answer)
            numbers.update(int(number) for number in question.split()[::2])
            signs.update(question.split()[1::2])
    assert answers == set(range(11))
    assert numbers == set(range(RULES[level.name][1] + 1))
    assert signs == {"+", MINUS}


@BOTH
def test_ten_questions_a_game_over_many_seeds(showing, level):
    for seed in range(200):
        table = Table(showing, level, seed=seed, frame=0.5)
        hands = random.Random(seed)
        asked: list[str] = []
        for _ in range(config.ROUNDS):
            table.total = hands.choice([None, *range(11)])  # up already as the next one is asked
            table.until(Phase.ROUND)
            assert table.answer != table.total
            asked.append(str(table.game.question))
            table.until(Phase.SCORED)  # the total never changes, so the time runs out
            assert table.game.points == 0
        table.until(Phase.OVER)
        assert table.game.round == len(asked) == 10
        assert all(a != b for a, b in itertools.pairwise(asked))


def test_the_same_seed_asks_the_same_questions(showing):
    def asked(seed: int) -> list[str]:
        table = Table(showing, HARD, seed=seed, frame=0.5)
        found = []
        for _ in range(config.ROUNDS):
            table.until(Phase.ROUND)
            found.append(str(table.game.question))
            table.until(Phase.SCORED)
        return found

    assert asked(5) == asked(5) != asked(6)


@BOTH
def test_a_whole_game(showing, level):
    table = Table(showing, level)
    quiz = table.game
    limit = RULES[level.name][2]
    waits = [0.3, 1.0, None, 2.5, 0.5, 4.0, None, 6.0, 0.2, 8.0]  # seconds before each answer
    earned = []
    for number, wait in enumerate(waits, start=1):
        table.until(Phase.ROUND)
        assert quiz.round == number
        table.play_round(wait)
        if wait is None:
            assert quiz.points == 0
        else:
            taken = quiz.times[-1]
            assert taken == pytest.approx(wait + 1.0, abs=3 * table.frame)  # a 1 s hold
            assert quiz.points == 100 + round(100 * (1 - taken / limit))
        earned.append(quiz.points)
    table.until(Phase.OVER)
    assert len(quiz.times) == 8
    assert quiz.score == sum(earned)
    assert table.saved == [quiz.score]
    assert (quiz.best, quiz.new_best) == (quiz.score, True)


@BOTH
@pytest.mark.parametrize(("spare", "hit"), [(1.2, True), (0.8, False)])
def test_the_hold_must_finish_inside_the_time_limit(showing, level, spare, hit):
    table = Table(showing, level)
    table.play_round(level.limit - spare)  # the hold takes a second of what is left
    assert bool(table.game.times) is hit
    assert (table.game.points > 100) is hit


def zero_table(showing) -> Table:
    """A game whose first answer is 0."""
    for seed in range(200):
        table = Table(showing, seed=seed, frame=0.1)
        table.until(Phase.ROUND)
        if table.answer == 0:
            return table
    pytest.fail("no game started with the answer 0")


def test_zero_is_answered_with_a_fist_and_not_with_no_hand(showing):
    table = zero_table(showing)
    table.total = None
    table.run(3.0)
    assert table.game.phase is Phase.ROUND
    table.total = 0
    table.run(0.9)
    assert table.game.phase is Phase.ROUND  # held for a second, as every answer is
    table.run(0.2)
    assert table.game.phase is Phase.SCORED
    assert table.game.points > 100


def test_wrong_totals_cost_nothing_but_time(showing, screen):
    table = Table(showing)
    table.until(Phase.ROUND)
    table.total = table.wrong
    table.run(0.5)
    assert "hold it..." in table.texts(screen)  # it fills for any total, giving nothing away
    table.run(1.0)
    shown = table.texts(screen)
    assert "not quite" in shown
    assert "hold it..." not in shown
    table.run(2.0)
    assert (table.game.phase, table.game.score, table.game.round) == (Phase.ROUND, 0, 1)
    table.total = table.answer
    assert "not quite" not in table.texts(screen)
    table.run(1.1)
    assert table.game.times == [pytest.approx(4.5, abs=4 * table.frame)]
    assert table.game.points == 100 + round(100 * (1 - table.game.times[0] / EASY.limit))


def test_a_wrong_total_held_again_fills_the_ring_again(showing, screen):
    table = Table(showing)
    table.until(Phase.ROUND)
    wrong = table.wrong
    for total in (wrong, None):
        table.total = total
        table.run(1.2)
    assert "not quite" not in table.texts(screen)  # the hands are down
    table.total = wrong
    table.run(0.5)
    shown = table.texts(screen)
    assert "hold it..." in shown
    assert "not quite" not in shown


def test_what_is_held_up_as_a_question_appears_must_change_first(showing, screen):
    table = Table(showing)
    table.until(Phase.ROUND)
    table.total = table.answer
    table.until(Phase.SCORED)
    held = table.total  # the last answer stays up
    table.until(Phase.ROUND)
    table.run(2.0)
    shown = table.texts(screen)
    assert not {"hold it...", "not quite"} & shown
    assert (table.game.phase, table.answer != held) == (Phase.ROUND, True)


@BOTH
def test_running_out_of_time_shows_the_answer(showing, screen, level):
    table = Table(showing, level, frame=0.05)
    table.until(Phase.ROUND)
    asked, question, answer = table.now, str(table.game.question), table.answer
    table.until(Phase.SCORED)
    assert table.now - asked == pytest.approx(RULES[level.name][2], abs=0.1)
    assert {"TIME'S UP", f"{question} = {answer}"} <= table.texts(screen)
    table.run(1.4)
    assert table.game.phase is Phase.SCORED  # for 1.5 s
    table.run(0.2)
    assert (table.game.phase, table.game.round) == (Phase.ROUND, 2)


def test_what_each_moment_shows(showing, screen):
    table = Table(showing)
    table.step()
    assert {"QUESTION 1 / 10", "Get ready", "SCORE", "EASY BEST", "M menu"} <= table.texts(screen)
    table.until(Phase.ROUND)
    assert f"{table.game.question} = ?" in table.texts(screen)
    table.total = table.answer
    table.until(Phase.SCORED)
    shown = table.texts(screen)
    assert f"+{table.game.points}" in shown
    assert "hold it..." not in shown
    table.total = None
    for _ in range(config.ROUNDS - 1):
        table.play_round(0.5)
    table.until(Phase.OVER)
    end = {"FINAL SCORE", "Correct", "10 / 10", "Average time", "New best!", "Play again"}
    assert end <= table.texts(screen)


def test_the_results_name_the_level(showing, screen):
    table = finished(showing, HARD, best=5000)
    assert {"Hard best", "5000", "10 / 10"} <= table.texts(screen)
    assert (table.saved, table.game.new_best) == ([], False)


def test_space_skips_the_wait_before_the_first_question(showing):
    table = Table(showing)
    table.step()
    assert table.game.phase is Phase.READY
    assert table.game.key(" ", table.now) is None
    table.step()
    assert table.game.phase is Phase.ROUND
    assert table.game.key("2", table.now) is None  # no choices during a game


@BOTH
def test_playing_again_keeps_the_level(showing, level):
    again = ModeRequest(Screen.MATH, {"level": level})
    table = finished(showing, level)
    assert [table.game.key(key, table.now) for key in ("1", " ")] == [again, again]
    assert table.game.key("2", table.now) == ModeRequest(Screen.MENU)
    table.total = None
    table.run(0.5)
    table.total = 1
    assert table.run(1.4) is None  # it takes 1.5 s
    assert table.run(0.2) == again


@pytest.mark.parametrize(("fingers", "level"), [(1, EASY), (2, HARD)])
def test_holding_up_fingers_chooses_the_level(showing, fingers, level):
    levels = MathLevels(3)  # the three that chose Math on the menu are still up
    requests = [levels.update(showing(fingers), tick / 10) for tick in range(30)]
    wanted = ModeRequest(Screen.MATH, {"level": level})
    assert [request for request in requests if request] == [wanted]
    assert requests.index(wanted) == 12  # after 1.2 s


def test_number_keys_choose_the_level():
    levels = MathLevels(None)
    assert [levels.key(key, 0.0) for key in "12"] == [
        ModeRequest(Screen.MATH, {"level": EASY}),
        ModeRequest(Screen.MATH, {"level": HARD}),
    ]
    assert all(levels.key(key, 0.0) is None for key in ("", "0", "3", " ", "x"))


@pytest.mark.parametrize(("opened_with", "held"), [(1, 1), (2, 2), (None, 3), (None, 0)])
def test_the_level_screen_does_not_choose_by_itself(showing, opened_with, held):
    levels = MathLevels(opened_with)
    assert not any(levels.update(showing(held), tick / 10) for tick in range(50))


def test_the_level_screen_names_both_levels(showing, screen):
    MathLevels(None).draw(np.zeros((720, 1280, 3), np.uint8), showing(None), 0.0)
    assert {"Math", "Easy", "Hard", "M menu", "Q quit"} <= set(screen)
    assert {"Two numbers, 10 seconds", "Three numbers, 15 seconds"} <= set(screen)
    assert "To answer 0, show a closed fist." in screen


@pytest.mark.parametrize("size", [(480, 640), (720, 1280)])
def test_the_longest_sum_stays_on_its_card(size):
    image = np.zeros((*size, 3), np.uint8)
    longest = max((f"{question} = ?" for question in questions(HARD)), key=len)
    game.target_card(image, "QUESTION 10 / 10", longest, bar=None, good=False)
    columns = np.nonzero((image == theme.TEXT).all(axis=2))[1]
    half = 230 * size[0] // 720
    assert size[1] // 2 - half < columns.min() <= columns.max() < size[1] // 2 + half
