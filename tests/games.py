"""Tables for playing the games in tests: a game, a fake clock and the hands in front of it."""

from typing import Any

import pytest

from tenfold.modes.base import ModeRequest
from tenfold.modes.timed import Phase
from tenfold.tracking import HandState


class GameTable:
    """A game under a fake clock. The table of each game says what the camera sees."""

    game: Any

    def __init__(self, frame: float) -> None:
        self.frame = frame  # seconds between two updates
        self.now = 100.0

    def seen(self) -> HandState:
        raise NotImplementedError

    def step(self, seconds: float | None = None) -> ModeRequest | None:
        self.now += self.frame if seconds is None else seconds
        return self.game.update(self.seen(), self.now)

    def run(self, seconds: float) -> ModeRequest | None:
        """Carry on for a while, or until the game asks for another screen."""
        for _ in range(round(seconds / self.frame)):
            if (request := self.step()) is not None:
                return request
        return None

    def until(self, phase: object, limit: float = 200.0) -> None:
        for _ in range(round(limit / self.frame)):
            if self.game.phase is phase:
                return
            self.step()
        pytest.fail(f"still {self.game.phase} after {limit} s")


class NumberTable(GameTable):
    """For Show me and the math quiz, which are played by holding up a number."""

    def __init__(self, showing, frame: float) -> None:
        super().__init__(frame)
        self.saved: list[int] = []
        self.showing = showing
        self.total: int | None = None

    def seen(self) -> HandState:
        return self.showing(self.total)

    @property
    def wanted(self) -> int:
        """The number that is right just now."""
        raise NotImplementedError

    def play_round(self, answer_after: float | None) -> None:
        """Lower the hands, then show the right number after so many seconds, or never."""
        self.until(Phase.ROUND)
        shown_at, self.total = self.now, None
        while self.game.phase is Phase.ROUND:
            if answer_after is not None and self.now - shown_at >= answer_after - 1e-9:
                self.total = self.wanted
            self.step()
