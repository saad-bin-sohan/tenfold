"""Whole matches of Rock Paper Scissors, under a fake clock with a seeded random generator."""

import random
from collections import Counter

import numpy as np
import pytest

from tenfold import config, fingers
from tenfold.detector import HandObservation
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.rps import (
    BEATS,
    DRAWN,
    MOVES,
    Move,
    Outcome,
    Phase,
    RockPaperScissors,
    agreed_move,
    move_of,
)
from tenfold.tracking import HandState, TrackedHand
from tenfold.ui import game

# Which fingers are up, thumb to pinky.
ROCK, PAPER, SCISSORS, POINTING = "00000", "11111", "01100", "01000"
SHOWING = {Move.ROCK: ROCK, Move.PAPER: PAPER, Move.SCISSORS: SCISSORS}


def hands(*shapes: str) -> HandState:
    """One hand for each shape. Only the fingers mean anything."""
    nothing = HandObservation("Left", 1.0, np.zeros((21, 2)), np.zeros((21, 3)))
    found = []
    for number, shape in enumerate(shapes):
        thumb, index, middle, ring, pinky = (up == "1" for up in shape)
        raised = (thumb, index, middle, ring, pinky)
        found.append(TrackedHand(number, ("Left", "Right")[number], nothing, raised))
    return HandState(tuple(found))


class Table:
    """A game, its clock, its random source and the hands in front of it."""

    def __init__(
        self, *, seed: int = 1, wins: int = 0, losses: int = 0, frame: float = 1 / 30
    ) -> None:
        self.saved: list[tuple[int, int]] = []
        self.rng = random.Random(seed)
        self.game = RockPaperScissors(
            rng=self.rng, wins=wins, losses=losses, save_tally=lambda *t: self.saved.append(t)
        )
        self.frame = frame  # seconds between two updates
        self.now = 100.0
        self.shapes: tuple[str, ...] = (PAPER,)
        self.step()

    def step(self, seconds: float | None = None) -> ModeRequest | None:
        self.now += self.frame if seconds is None else seconds
        return self.game.update(hands(*self.shapes), self.now)

    def run(self, seconds: float) -> ModeRequest | None:
        """Carry on for a while, or until the game asks for another screen."""
        for _ in range(round(seconds / self.frame)):
            if (request := self.step()) is not None:
                return request
        return None

    def until(self, phase: Phase) -> None:
        for _ in range(round(30 / self.frame)):
            if self.game.phase is phase:
                return
            self.step()
        pytest.fail(f"still {self.game.phase} after 30 s")

    def countdown(self) -> Move:
        """Show a hand until the next countdown starts. Returns the computer's choice."""
        self.shapes = (PAPER,)
        self.until(Phase.COUNTDOWN)
        assert self.game.computer is not None
        return self.game.computer

    def play(self, *shapes: str) -> None:
        """One countdown, holding up `shapes` through it."""
        self.countdown()
        self.shapes = shapes
        self.until(Phase.WAIT)

    def finish_round(self, outcome: Outcome) -> None:
        """One countdown, answered so that it ends with `outcome`."""
        theirs = self.countdown()
        winner = next(move for move in MOVES if BEATS[move] is theirs)
        mine = {Outcome.WIN: winner, Outcome.TIE: theirs, Outcome.LOSS: BEATS[theirs]}[outcome]
        self.shapes = (SHOWING[mine],)
        self.until(Phase.WAIT)
        assert self.game.outcome is outcome

    def picture(self) -> np.ndarray:
        canvas = np.zeros((720, 1280, 3), np.uint8)
        self.game.draw(canvas, hands(*self.shapes), self.now)
        return canvas


def words(table: Table, screen: list[str]) -> set[str]:
    screen.clear()
    table.picture()
    return set(screen)


def decided(outcome: Outcome = Outcome.WIN, **options) -> Table:
    """A match just ended, with its last round still on screen."""
    table = Table(**options)
    for _ in range(config.RPS_WINS):
        table.finish_round(outcome)
    return table


@pytest.fixture
def revealed(monkeypatch) -> list[str]:
    """The word on the computer's card, each time that card is drawn."""
    shown: list[str] = []
    real_card = game.computer_card

    def note(image, points, raised, word):
        shown.append(word)
        real_card(image, points, raised, word)

    monkeypatch.setattr(game, "computer_card", note)
    return shown


# The computer's choice


@pytest.mark.parametrize("mine", MOVES)
def test_the_computers_choice_is_fixed_before_the_countdown_ends(mine, revealed):
    """The choice is there as "3" comes up, the random source is not touched again, and that
    choice is the one revealed, whatever the player goes on to show.
    """
    table = Table(seed=1)
    chosen = table.countdown()
    after_choosing = table.rng.getstate()
    assert chosen is random.Random(1).choice(MOVES)  # made before any hand could show a move

    table.shapes = (SHOWING[mine],)
    while table.game.phase is Phase.COUNTDOWN:
        assert table.game.computer is chosen
        table.picture()
        assert not revealed  # not shown while it could still be answered
        table.step()

    assert table.game.computer is chosen
    assert table.rng.getstate() == after_choosing  # nothing random since "3"
    table.picture()
    assert revealed == [chosen.value]


def test_the_computers_choices_are_the_same_whatever_the_player_does():
    def choices(*shapes: str) -> list[Move | None]:
        table = Table(seed=6)
        made = []
        for _ in range(config.RPS_WINS):  # no match ends before its third countdown
            table.countdown()
            table.shapes = shapes
            table.until(Phase.WAIT)
            made.append(table.game.computer)  # what the round was judged against
        return made

    from_the_seed = random.Random(6)
    expected = [from_the_seed.choice(MOVES) for _ in range(config.RPS_WINS)]
    assert len(set(expected)) == len(MOVES)  # one of each
    for shapes in [(ROCK,), (PAPER,), (SCISSORS,), (POINTING,), (), (ROCK, PAPER)]:
        assert choices(*shapes) == expected, shapes


def test_the_screen_gives_nothing_away_during_the_countdown():
    """Games that differ only in what the computer chose look the same until the reveal."""
    seeds = {random.Random(seed).choice(MOVES): seed for seed in range(20)}
    assert len(seeds) == len(MOVES)
    tables = [Table(seed=seed) for seed in seeds.values()]
    for table in tables:
        table.countdown()
    while tables[0].game.phase is Phase.COUNTDOWN:
        first, *others = [table.picture() for table in tables]
        assert all(np.array_equal(first, other) for other in others)
        for table in tables:
            table.step()
    first, *others = [table.picture() for table in tables]
    assert not any(np.array_equal(first, other) for other in others)


def test_each_move_is_chosen_about_a_third_of_the_time():
    table = Table(frame=0.1)
    picked = Counter()
    for _ in range(600):
        picked[table.countdown()] += 1
        table.shapes = ()  # nothing caught, so the match never ends
        table.until(Phase.WAIT)
    assert all(170 <= picked[move] <= 230 for move in MOVES), picked


# Reading the player's move


def test_a_move_is_read_from_four_fingers_and_never_the_thumb():
    moves = {"0000": Move.ROCK, "1111": Move.PAPER, "1100": Move.SCISSORS}
    for number in range(32):
        shape = format(number, "05b")
        assert move_of([up == "1" for up in shape]) is moves.get(shape[1:]), shape


@pytest.mark.parametrize(
    ("readings", "move"),
    [
        ("RRRRRRRR", Move.ROCK),
        ("SSSSSPPRR.", Move.SCISSORS),  # exactly half agree
        ("RRRRPPPSSS", None),  # fewer than half agree
        ("RRRRPPPP", None),  # two moves as common as each other
        ("RRR...", None),  # as common as no move
        ("RR.....", None),
        ("", None),
    ],
)
def test_the_move_must_be_shown_by_half_the_frames(readings, move):
    letters = {"R": Move.ROCK, "P": Move.PAPER, "S": Move.SCISSORS, ".": None}
    assert agreed_move([letters[letter] for letter in readings]) is move


def test_the_countdown_shows_each_word_for_0_7_seconds(screen):
    table = Table(frame=0.02)
    table.countdown()
    began = table.now
    came_up: dict[str, float] = {}
    while table.game.phase is Phase.COUNTDOWN:
        for word in words(table, screen) & {"3", "2", "1", "GO!"}:
            came_up.setdefault(word, table.now - began)
        table.step()
    assert came_up == pytest.approx({"3": 0, "2": 0.7, "1": 1.4, "GO!": 2.1}, abs=0.03)
    assert table.now - began == pytest.approx(2.8, abs=0.03)


@pytest.mark.parametrize(("start", "end"), [(0.25, 0.46), (0.44, 0.65)])
def test_the_move_is_read_from_a_quarter_to_two_thirds_of_a_second_after_go(start, end):
    """Rock for just over half of that span and paper otherwise: a span that reached any further
    would read paper, and one much shorter would too.
    """
    table = Table(frame=0.01)
    table.countdown()
    go = table.now + 3 * config.BEAT_S
    while table.game.phase is Phase.COUNTDOWN:
        since_go = table.now + table.frame - go  # at the next frame
        table.shapes = (ROCK,) if start - 0.005 < since_go < end + 0.005 else (PAPER,)
        table.step()
    assert table.game.player is Move.ROCK


def test_a_redraw_of_the_same_frame_is_not_read_again():
    table = Table()
    table.countdown()
    table.run(3 * config.BEAT_S + 0.2)  # just before the hand is read
    stalled = hands(ROCK)
    for _ in range(8):  # one frame of rock, drawn again and again
        table.now += table.frame
        table.game.update(stalled, table.now)
    table.until(Phase.WAIT)  # a few new frames of paper
    assert table.game.player is Move.PAPER


@pytest.mark.parametrize(
    "shapes", [(), (POINTING,), (ROCK, ROCK)], ids=["no hand", "unknown", "two hands"]
)
def test_a_round_without_a_clear_move_is_played_again(shapes, screen, revealed):
    table = Table()
    table.play(*shapes)
    assert (table.game.outcome, table.game.player) == (Outcome.MISSED, None)
    assert (table.game.score, table.game.computer_score, table.game.ties) == (0, 0, 0)
    assert "Didn't catch that" in words(table, screen)
    assert not revealed
    table.shapes = (PAPER,)
    table.run(config.NEXT_ROUND_S - 0.1)
    assert table.game.phase is Phase.WAIT
    table.run(0.2)
    assert table.game.phase is Phase.COUNTDOWN


# Rounds and matches


def test_the_first_round_waits_until_get_ready_is_over_and_a_hand_is_there(screen):
    table = Table()
    assert "Get ready" in words(table, screen)
    table.run(config.GET_READY_S - 0.1)
    assert table.game.phase is Phase.WAIT
    table.run(0.2)
    assert table.game.phase is Phase.COUNTDOWN


def test_two_hands_are_asked_to_be_one(screen):
    table = Table()
    table.shapes = (PAPER, PAPER)
    table.run(5.0)
    assert table.game.phase is Phase.WAIT
    assert {"Use one hand", "Show one hand"} <= words(table, screen)
    table.shapes = (PAPER,)
    table.step()
    assert table.game.phase is Phase.COUNTDOWN
    table.shapes = (PAPER, ROCK)
    table.step()
    assert "Use one hand" in words(table, screen)


@pytest.mark.parametrize(
    ("shapes", "shown"),
    [((), "—"), ((POINTING,), "?"), ((SCISSORS,), "Scissors")],
    ids=["no hand", "unknown", "scissors"],
)
def test_your_hand_is_named_while_it_waits_to_be_read(shapes, shown, screen):
    table = Table()
    table.shapes = shapes
    assert {"YOUR HAND", shown} <= words(table, screen)


def test_both_moves_stay_up_until_a_hand_is_back_for_the_next_round(screen, revealed):
    table = Table()
    table.finish_round(Outcome.WIN)
    mine, theirs = table.game.player, table.game.computer
    assert mine is not None
    assert theirs is not None
    assert {"You win!", "YOU", mine.value} <= words(table, screen)
    table.shapes = ()
    table.run(10.0)
    assert table.game.phase is Phase.WAIT
    assert {"Show one hand", mine.value} <= words(table, screen)
    assert revealed[-1] == theirs.value
    table.shapes = (ROCK,)
    table.step()
    assert table.game.phase is Phase.COUNTDOWN


def test_space_goes_on_without_the_pause():
    table = Table()
    table.game.key(" ", table.now)
    table.step()
    assert table.game.phase is Phase.COUNTDOWN


def test_a_countdown_nobody_watched_starts_again_with_the_same_choice(screen):
    table = Table()
    chosen = table.countdown()
    table.run(2.4)  # into "GO!"
    table.step(60.0)  # as after the key list, or a camera that stopped
    assert table.game.phase is Phase.COUNTDOWN
    assert "3" in words(table, screen)
    assert table.game.computer is chosen


def test_three_rounds_take_the_match_and_ties_do_not_count(screen):
    table = Table(wins=4, losses=2)
    for outcome in (Outcome.WIN, Outcome.TIE, Outcome.LOSS, Outcome.WIN, Outcome.TIE):
        table.finish_round(outcome)
    assert (table.game.score, table.game.computer_score, table.game.ties) == (2, 1, 2)
    assert table.saved == []
    table.finish_round(Outcome.WIN)
    assert table.saved == [(5, 2)]
    table.run(config.NEXT_ROUND_S - 0.1)
    assert table.game.phase is Phase.WAIT  # the last reveal stays up first
    table.run(0.2)
    assert table.game.phase is Phase.OVER
    expected = {"YOU WIN!", "3 \u2013 1", "Rounds tied", "Matches won", "5", "Play again", "Menu"}
    assert expected <= words(table, screen)


def test_a_lost_match_is_counted_and_its_results_need_no_hand(screen):
    table = decided(Outcome.LOSS)
    assert table.saved == [(0, 1)]
    table.shapes = ()
    table.run(config.NEXT_ROUND_S + 0.1)
    assert table.game.phase is Phase.OVER
    assert {"COMPUTER WINS", "0 \u2013 3", "Matches lost", "1"} <= words(table, screen)


@pytest.mark.parametrize(("shape", "chosen"), [(POINTING, Screen.RPS), (SCISSORS, Screen.MENU)])
def test_one_finger_plays_again_and_two_go_to_the_menu(shape, chosen):
    table = decided()
    table.shapes = ()
    table.until(Phase.OVER)
    table.shapes = (shape,)
    assert table.run(config.RESULT_DWELL_S - 0.1) is None
    assert table.run(0.2) == ModeRequest(chosen)


def test_a_hand_still_up_as_the_match_ends_chooses_nothing():
    table = decided()
    table.shapes = (SCISSORS,)  # two fingers, still up as the results appear
    assert table.run(8.0) is None
    table.shapes = ()
    table.step()
    table.shapes = (SCISSORS,)
    assert table.run(config.RESULT_DWELL_S + 0.1) == ModeRequest(Screen.MENU)


@pytest.mark.parametrize(
    ("key", "chosen"), [("1", Screen.RPS), (" ", Screen.RPS), ("2", Screen.MENU)]
)
def test_the_results_can_be_left_with_keys(key, chosen):
    table = decided()
    table.until(Phase.OVER)
    assert table.game.key(key, table.now) == ModeRequest(chosen)


# The computer's hand


@pytest.mark.parametrize("move", MOVES)
def test_the_computers_hand_shows_the_move_it_names(move):
    """The fixed points, judged by the rule that reads real hands, make the same move."""
    points, raised = DRAWN[move]
    assert points.shape == (21, 2)
    reach = fingers.ratios(np.column_stack((points, np.zeros(21))))
    assert all(ratio > 1.3 or ratio < 0.9 for ratio in reach)  # nowhere near the limit
    assert move_of([False, *(reach > config.FINGER_RAISED)]) is move
    assert move_of(raised) is move  # and those are the fingers lit
