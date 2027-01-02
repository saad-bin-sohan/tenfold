"""Which strings the moving fingertips cross, when, and how hard.

Time is passed in, and places are those of a 1280x720 picture as it appears on screen.
"""

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

from tenfold import config

_SLACK = 1e-9  # so that "exactly 90 ms" is not lost to rounding


@dataclass(frozen=True)
class Strings:
    ys: tuple[float, ...]  # top to bottom
    left: float
    right: float


GUITAR_STRINGS = Strings(
    tuple(
        config.GUITAR_STRING_TOP
        + string * (config.GUITAR_STRING_BOTTOM - config.GUITAR_STRING_TOP) / 5
        for string in range(6)
    ),
    left=0.0,
    right=config.GUITAR_STRING_END,
)


@dataclass(frozen=True)
class Tip:
    key: Hashable  # names the same fingertip from frame to frame
    x: float
    y: float
    plays: bool = True  # a folded finger is followed but strikes nothing


@dataclass(frozen=True)
class Strike:
    string: int  # 0 is the top one
    loudness: float  # up to 1
    delay: float  # seconds after the first strike of the same update
    new_stroke: bool


@dataclass
class _Seen:
    x: float
    y: float
    at: float  # when it moved here
    resting: set[int] = field(default_factory=set)  # strings to leave before striking again


class Strummer:
    def __init__(self, strings: Strings) -> None:
        self.strings = strings
        self._tips: dict[Hashable, _Seen] = {}
        self._struck: dict[int, tuple[float, bool, int]] = {}  # string: when, downward, stroke
        self._crossed_at = -math.inf  # when any string was last crossed
        self._stroke = 0

    def update(self, tips: Sequence[Tip], now: float) -> list[Strike]:
        """Take the fingertips of one frame. Returns the strings struck since the last one."""
        seen: dict[Hashable, _Seen] = {}
        crossed: list[tuple[float, int, float, bool]] = []  # time, string, loudness, downward
        for tip in tips:
            last = self._tips.get(tip.key)
            if last is None:
                seen[tip.key] = _Seen(tip.x, tip.y, now)
            elif (tip.x, tip.y) == (last.x, last.y):
                seen[tip.key] = last  # no news of it, so this position grows old
            else:
                seen[tip.key] = _Seen(tip.x, tip.y, now, last.resting)
                if tip.plays:
                    crossed += self._crossings(last, seen[tip.key])
        self._tips = seen  # a fingertip that has gone is forgotten
        for state in seen.values():
            state.resting = {
                string
                for string in state.resting
                if abs(state.y - self.strings.ys[string]) < config.STRING_REARM
            }
        return self._strikes(sorted(crossed))

    def _crossings(self, last: _Seen, tip: _Seen) -> list[tuple[float, int, float, bool]]:
        moved = math.hypot(tip.x - last.x, tip.y - last.y)
        took = tip.at - last.at
        if took > config.STRUM_FRESH_S + _SLACK:
            return []
        if not config.STRUM_MIN_MOVE <= moved <= config.STRUM_MAX_MOVE:
            return []
        speed = moved / max(took, 0.001)
        loudness = min(config.LOUDNESS_FLOOR + speed / config.LOUDNESS_SPEED, 1.0)
        crossings = []
        for string, y in enumerate(self.strings.ys):
            if not (last.y < y <= tip.y or tip.y <= y < last.y):
                continue
            share = (y - last.y) / (tip.y - last.y)  # how far along the way the string was
            if not self.strings.left <= last.x + share * (tip.x - last.x) <= self.strings.right:
                continue
            if string not in tip.resting:
                crossings.append((last.at + share * took, string, loudness, tip.y > last.y))
            tip.resting.add(string)
        return crossings

    def _strikes(self, crossed: list[tuple[float, int, float, bool]]) -> list[Strike]:
        strikes: list[Strike] = []
        first = 0.0
        for when, string, loudness, down in crossed:
            new_stroke = when - self._crossed_at >= config.STROKE_GAP_S - _SLACK
            self._stroke += new_stroke
            self._crossed_at = max(self._crossed_at, when)
            if (last := self._struck.get(string)) is not None:
                struck_at, struck_down, stroke = last
                if when - struck_at < config.STRING_RETRIGGER_S - _SLACK:
                    continue
                # The other fingertips of an open hand follow the first across each string.
                # Within a stroke that is still one strum, until the hand turns back.
                if stroke == self._stroke and struck_down == down:
                    continue
            if not strikes:
                first = when
            strikes.append(Strike(string, loudness, when - first, new_stroke))
            self._struck[string] = (when, down, self._stroke)
        return strikes
