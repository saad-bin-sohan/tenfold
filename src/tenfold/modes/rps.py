"""Rock Paper Scissors: show your move on "GO!" and be the first to win three rounds."""

import random
from collections import Counter
from collections.abc import Callable, Sequence
from enum import Enum, auto

import numpy as np

from tenfold import config
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.results import Results
from tenfold.tracking import HandState
from tenfold.ui import computer_hand, game, hud, theme


class Move(Enum):
    ROCK = "Rock"
    PAPER = "Paper"
    SCISSORS = "Scissors"


MOVES = tuple(Move)
BEATS = {Move.ROCK: Move.SCISSORS, Move.PAPER: Move.ROCK, Move.SCISSORS: Move.PAPER}
# By the index, middle, ring and pinky fingers. The thumb is ignored; anything else is no move.
SHAPES: dict[tuple[bool, ...], Move] = {
    (False, False, False, False): Move.ROCK,
    (True, True, True, True): Move.PAPER,
    (True, True, False, False): Move.SCISSORS,
}
DRAWN = {
    Move.ROCK: computer_hand.ROCK,
    Move.PAPER: computer_hand.PAPER,
    Move.SCISSORS: computer_hand.SCISSORS,
}
COUNTDOWN = ("3", "2", "1", "GO!")


class Phase(Enum):
    WAIT = auto()  # for the next round, with what the last one showed still up
    COUNTDOWN = auto()
    OVER = auto()  # the match is decided and its results are up


class Outcome(Enum):
    """How a countdown ended, in the words on screen."""

    WIN = "You win!"
    LOSS = "Computer wins"
    TIE = "Tie"
    MISSED = "Didn't catch that"


def move_of(raised: Sequence[bool]) -> Move | None:
    """The move a hand shows, from its fingers, thumb to pinky."""
    return SHAPES.get(tuple(raised[1:]))


def agreed_move(readings: Sequence[Move | None]) -> Move | None:
    """The most frequent reading, if it is a move, has no equal and is at least half of them all.

    None stands for a frame without one hand that shows a move.
    """
    ranked = Counter(readings).most_common(2)
    if not ranked or (len(ranked) > 1 and ranked[1][1] == ranked[0][1]):
        return None
    move, times = ranked[0]
    return move if 100 * times >= config.AGREEING_PERCENT * len(readings) else None


def _read(state: HandState) -> Move | None:
    return move_of(state.hands[0].raised) if len(state.hands) == 1 else None


class RockPaperScissors:
    """The computer chooses as a countdown starts; your hand is read just after "GO!".

    As in the other games, time only counts while the game is being updated, which is while the
    picture can be seen.
    """

    def __init__(
        self,
        *,
        rng: random.Random,
        wins: int,
        losses: int,
        save_tally: Callable[[int, int], None],
    ) -> None:
        """`wins` and `losses` count whole matches; `save_tally` gets both when one is decided."""
        self.wins, self.losses = wins, losses
        self.phase = Phase.WAIT
        self.score = 0  # rounds won in this match
        self.computer_score = 0
        self.ties = 0
        self.computer: Move | None = None  # chosen as each countdown starts
        self.player: Move | None = None  # set when a countdown catches a move
        self.outcome: Outcome | None = None  # of the last countdown
        self._rng = rng
        self._save_tally = save_tally
        self._pause = config.GET_READY_S
        self._elapsed = 0.0  # seconds watched in this phase
        self._looked: float | None = None
        self._readings: list[Move | None] = []
        self._last_read: HandState | None = None
        self._results: Results | None = None

    @property
    def decided(self) -> bool:
        return config.RPS_WINS in (self.score, self.computer_score)

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        gap = 0.0 if self._looked is None else now - self._looked
        self._looked = now
        self._elapsed += min(gap, config.GAP_S)
        match self.phase:
            case Phase.WAIT if self._elapsed >= self._pause:
                if self.decided:
                    self.phase = Phase.OVER
                    self._results = Results(ModeRequest(Screen.RPS), state.total)
                elif len(state.hands) == 1:
                    self._start_round()
            case Phase.COUNTDOWN if gap > config.GAP_S:
                # Nobody was watching, so count down again. The computer keeps its choice.
                self._elapsed, self._readings = 0.0, []
            case Phase.COUNTDOWN:
                self._watch(state)
            case Phase.OVER if self._results is not None:
                return self._results.update(state, now)
        return None

    def key(self, key: str, now: float) -> ModeRequest | None:
        if self._results is not None:
            return self._results.key(key, now)
        if key == " " and self.phase is Phase.WAIT:
            self._elapsed = self._pause  # no more waiting: the next update may go on
        return None

    def _start_round(self) -> None:
        # The computer chooses here, before the countdown shows and before any of the frames
        # that decide the player's move exist. Nothing later changes it.
        self.computer = self._rng.choice(MOVES)
        self.player = self.outcome = None
        self.phase, self._elapsed, self._readings = Phase.COUNTDOWN, 0.0, []

    def _watch(self, state: HandState) -> None:
        """Read the hand just after "GO!", and judge the round when "GO!" is over."""
        after_go = self._elapsed - COUNTDOWN.index("GO!") * config.BEAT_S
        reading = config.SAMPLE_FROM_S <= after_go <= config.SAMPLE_TO_S
        if reading and state is not self._last_read:  # a redraw is not another frame
            self._readings.append(_read(state))
            self._last_read = state
        if self._elapsed >= len(COUNTDOWN) * config.BEAT_S:
            self._judge()

    def _judge(self) -> None:
        self.phase, self._elapsed, self._pause = Phase.WAIT, 0.0, config.NEXT_ROUND_S
        self.player = agreed_move(self._readings)
        if self.player is None:
            self.outcome = Outcome.MISSED
            return
        assert self.computer is not None
        if self.player is self.computer:
            self.outcome, self.ties = Outcome.TIE, self.ties + 1
        elif BEATS[self.player] is self.computer:
            self.outcome, self.score = Outcome.WIN, self.score + 1
        else:
            self.outcome, self.computer_score = Outcome.LOSS, self.computer_score + 1
        if self.decided:  # saved at once, so that quitting on the last reveal keeps it
            if self.outcome is Outcome.WIN:
                self.wins += 1
            else:
                self.losses += 1
            self._save_tally(self.wins, self.losses)

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        if self._results is not None:
            self._draw_results(canvas, self._results)
            return
        if self.phase is Phase.COUNTDOWN:
            beat = min(int(self._elapsed / config.BEAT_S), len(COUNTDOWN) - 1)
            words = COUNTDOWN[beat]
        elif self._elapsed >= self._pause:
            words = "Show one hand"
        else:
            words = "Get ready" if self.outcome is None else self.outcome.value
        good = words in (COUNTDOWN[-1], Outcome.WIN.value)
        game.score_card(canvas, "YOU", self.score, at_left=True)
        game.score_card(canvas, "COMPUTER", self.computer_score, at_left=False)
        heading = f"FIRST TO {config.RPS_WINS}"
        game.target_card(canvas, heading, words, bar=None, good=good, height=150)
        if self.player is not None:  # the computer's move shows only once yours is in
            assert self.computer is not None
            game.computer_card(canvas, *DRAWN[self.computer], self.computer.value)
        if len(state.hands) > 1:
            game.move_card(canvas, "YOUR HAND", "Use one hand", theme.ACCENT)
        elif self.player is not None:
            game.move_card(canvas, "YOU", self.player.value)
        else:
            move = _read(state)
            shown = "—" if not state.hands else "?" if move is None else move.value
            game.move_card(canvas, "YOUR HAND", shown)
        hud.key_hints(canvas, ("M menu",))

    def _draw_results(self, canvas: np.ndarray, results: Results) -> None:
        won = self.score > self.computer_score
        rows = [
            ("Rounds tied", str(self.ties)),
            ("Matches won", str(self.wins)),
            ("Matches lost", str(self.losses)),
        ]
        results.draw(
            canvas,
            f"{self.score} \u2013 {self.computer_score}",
            rows,
            cheer=False,
            heading="YOU WIN!" if won else "COMPUTER WINS",
            heading_color=theme.ACCENT if won else theme.MUTED,
        )
