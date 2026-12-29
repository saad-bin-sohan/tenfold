"""Whole games of "Show me", played under a fake clock with a seeded random generator."""

import random

import numpy as np
import pytest

from tenfold import config
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.show_me import ShowMe
from tenfold.modes.timed import Phase


class Table:
    """A game, its clock and the hands in front of it."""

    def __init__(self, showing, *, seed: int = 1, best: int = 0, frame: float = 1 / 30) -> None:
        self.saved: list[int] = []
        self.game = ShowMe(rng=random.Random(seed), best=best, save_best=self.saved.append)
        self.showing = showing
        self.frame = frame  # seconds between two updates
        self.now = 100.0
        self.total: int | None = None

    def step(self, seconds: float | None = None) -> ModeRequest | None:
        self.now += self.frame if seconds is None else seconds
        return self.game.update(self.showing(self.total), self.now)

    def run(self, seconds: float) -> ModeRequest | None:
        """Carry on for a while, or until the game asks for another screen."""
        for _ in range(round(seconds / self.frame)):
            if (request := self.step()) is not None:
                return request
        return None

    def until(self, phase: Phase, limit: float = 120.0) -> None:
        for _ in range(round(limit / self.frame)):
            if self.game.phase is phase:
                return
            self.step()
        pytest.fail(f"still {self.game.phase} after {limit} s")

    def play_round(self, answer_after: float | None) -> None:
        """Lower the hands, then show the number after so many seconds, or never."""
        self.until(Phase.ROUND)
        shown_at, self.total = self.now, None
        while self.game.phase is Phase.ROUND:
            if answer_after is not None and self.now - shown_at >= answer_after - 1e-9:
                self.total = self.game.target
            self.step()


def finished(showing, **options) -> Table:
    table = Table(showing, **options)
    for _ in range(config.ROUNDS):
        table.play_round(0.5)
    table.until(Phase.OVER)
    return table


def test_a_whole_game(showing):
    table = Table(showing)
    game = table.game
    waits = [0.3, 1.0, None, 2.5, 0.5, 4.0, None, 6.0, 0.2, 1.5]  # seconds before each answer
    earned = []
    for number, wait in enumerate(waits, start=1):
        previous = game.target
        table.until(Phase.ROUND)
        assert game.round == number
        assert game.target in range(1, 11)
        assert game.target not in (previous, table.total)  # the last answer is still up
        table.play_round(wait)
        if wait is None:
            assert game.points == 0
        else:
            taken = game.times[-1]
            assert taken == pytest.approx(wait + config.MATCH_HOLD_S, abs=3 * table.frame)
            assert game.points == 100 + round(100 * (1 - taken / config.ROUND_LIMIT_S))
        earned.append(game.points)
    table.until(Phase.OVER)
    assert len(game.times) == 8
    assert game.score == sum(earned)
    assert table.saved == [game.score]
    assert (game.best, game.new_best) == (game.score, True)


def test_the_same_seed_asks_for_the_same_numbers(showing):
    def numbers(seed: int) -> list[int | None]:
        table = Table(showing, seed=seed, frame=0.4)
        asked = []
        for _ in range(config.ROUNDS):
            table.until(Phase.ROUND)
            asked.append(table.game.target)
            table.until(Phase.SCORED)
        return asked

    assert numbers(5) == numbers(5) != numbers(6)


@pytest.mark.parametrize("held", [None, 3, 10])
def test_a_number_is_never_the_last_one_or_the_one_held_up(showing, held):
    for seed in range(10):
        table = Table(showing, seed=seed, frame=0.4)
        table.total = held
        previous = None
        for _ in range(config.ROUNDS):
            table.until(Phase.ROUND)
            assert table.game.target not in (previous, held)
            previous = table.game.target
            table.until(Phase.SCORED)  # never answered, so it runs out


@pytest.mark.parametrize(("wait", "hit"), [(7.0, True), (7.5, False)])
def test_the_hold_must_finish_inside_the_time_limit(showing, wait, hit):
    table = Table(showing)
    table.play_round(wait)
    assert bool(table.game.times) is hit
    assert (table.game.points > 100) is hit


def test_a_match_is_held_without_a_break(showing):
    table = Table(showing)
    table.until(Phase.ROUND)
    for _ in range(3):  # most of the hold, then a gap
        table.total = table.game.target
        table.run(0.7)
        table.total = None
        table.run(0.1)
    assert table.game.phase is Phase.ROUND
    assert not table.game.times


def test_the_clock_waits_while_nobody_is_watching(showing):
    table = Table(showing)
    table.until(Phase.ROUND)
    table.step(60.0)  # the key list was open, or the camera was gone
    assert table.game.phase is Phase.ROUND
    table.play_round(1.0)
    expected = config.GAP_S + 1.0 + config.MATCH_HOLD_S  # the minute counted as half a second
    assert table.game.times == [pytest.approx(expected, abs=3 * table.frame)]


def test_space_skips_the_wait_before_the_first_number(showing):
    table = Table(showing)
    table.step()
    assert table.game.phase is Phase.READY
    assert table.game.key(" ", table.now) is None
    table.step()
    assert table.game.phase is Phase.ROUND
    assert table.game.key("2", table.now) is None  # no choices during a game


@pytest.mark.parametrize(("fingers", "chosen"), [(1, Screen.SHOW_ME), (2, Screen.MENU)])
def test_the_end_screen_is_chosen_with_fingers(showing, fingers, chosen):
    table = finished(showing)
    table.total = None
    table.run(0.5)
    table.total = fingers
    assert table.run(1.4) is None  # it takes 1.5 s
    assert table.run(0.2) == ModeRequest(chosen)


def test_fingers_still_up_from_the_game_do_not_choose(showing):
    table = Table(showing)
    for _ in range(config.ROUNDS):
        table.play_round(0.5)
    table.total = 2  # held while the last points are up
    table.until(Phase.OVER)
    assert table.run(5.0) is None
    table.total = None
    table.run(0.1)
    table.total = 2
    assert table.run(1.7) == ModeRequest(Screen.MENU)


@pytest.mark.parametrize(
    ("key", "chosen"), [("1", Screen.SHOW_ME), (" ", Screen.SHOW_ME), ("2", Screen.MENU)]
)
def test_the_end_screen_keys(showing, key, chosen):
    table = finished(showing)
    assert table.game.key(key, table.now) == ModeRequest(chosen)


def test_a_lower_score_leaves_the_best_alone(showing):
    table = finished(showing, best=5000)
    assert (table.saved, table.game.best, table.game.new_best) == ([], 5000, False)


def test_missing_every_round_scores_nothing(showing, screen):
    table = Table(showing, frame=0.4)
    table.until(Phase.OVER)
    assert (table.game.score, table.game.times, table.saved) == (0, [], [])
    table.game.draw(np.zeros((720, 1280, 3), np.uint8), showing(None), table.now)
    assert {"0 / 10", "—", "Best score"} <= set(screen)


def test_what_each_moment_shows(showing, screen):
    table = Table(showing)
    canvas = np.zeros((720, 1280, 3), np.uint8)

    def look() -> set[str]:
        screen.clear()
        table.game.draw(canvas.copy(), showing(table.total), table.now)
        return set(screen)

    table.step()
    assert {"ROUND 1 / 10", "Get ready", "SCORE", "BEST", "M menu"} <= look()
    table.until(Phase.ROUND)
    assert f"Show me {table.game.target}" in look()
    assert "hold it..." not in look()
    table.total = table.game.target
    table.run(0.4)
    assert "hold it..." in look()
    table.until(Phase.SCORED)
    assert f"+{table.game.points}" in look()
    assert "hold it..." not in look()
    table.total = None
    table.until(Phase.ROUND)
    table.until(Phase.SCORED)
    assert "Time's up" in look()
    for _ in range(config.ROUNDS - 2):
        table.play_round(0.5)
    table.until(Phase.OVER)
    assert {"FINAL SCORE", "9 / 10", "Average time", "1.3 s", "New best!", "Play again"} <= look()
