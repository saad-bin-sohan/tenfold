"""Choosing with fingers: hold a total steady and it is chosen."""

import math
from collections.abc import Iterable

from tenfold import config

_SLACK = 1e-9  # so that "exactly the dwell time" is not lost to rounding


class Dwell:
    """Turns a total held long enough into one choice.

    `blocked` is a total that has to go away (another total, or no hands) before a hold of it can
    start, so that the fingers which opened a screen do not also choose on it. A chosen total is
    blocked in the same way, so nothing is ever chosen twice by one gesture.
    """

    def __init__(
        self, seconds: float, choices: Iterable[int], *, blocked: int | None = None
    ) -> None:
        self.seconds = seconds
        self.choices = frozenset(choices)
        self.held: int | None = None  # the choice being held now
        self.progress = 0.0  # how far its ring has filled, 0 to 1
        self._blocked = blocked
        self._since = 0.0
        self._looked = -math.inf

    def update(self, total: int | None, now: float) -> int | None:
        """Take the total on screen. Returns a choice once, when it has been held long enough."""
        interrupted = now - self._looked > config.GAP_S
        self._looked = now
        if total != self._blocked:
            self._blocked = None
        if total is None or total == self._blocked or total not in self.choices:
            self.held, self.progress = None, 0.0
            return None
        if total != self.held or interrupted:
            self.held, self._since = total, now
        waited = now - self._since
        if waited < self.seconds - _SLACK:
            self.progress = waited / self.seconds
            return None
        self.held, self.progress, self._blocked = None, 0.0, total
        return total
