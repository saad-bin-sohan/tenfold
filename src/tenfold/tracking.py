"""Follows hands from frame to frame and steadies the count.

Time is always passed in (seconds that only move forward), so all of this runs under a test clock.
"""

import itertools
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from tenfold import config, fingers, thumb
from tenfold.detector import HandObservation
from tenfold.fingers import Fingers

_SLACK = 1e-9  # so that "exactly 300 ms" is not lost to rounding


@dataclass(frozen=True)
class TrackedHand:
    track_id: int
    side: str  # "Left" | "Right"
    observation: HandObservation  # most recent
    raised: Fingers  # stabilised

    @property
    def count(self) -> int:
        return sum(self.raised)


@dataclass(frozen=True)
class HandState:
    hands: tuple[TrackedHand, ...] = ()  # at most two

    @property
    def total(self) -> int | None:
        """None when there is no hand, which is not the same as a closed one."""
        return sum(hand.count for hand in self.hands) if self.hands else None


def hysteresis(value: float, was_on: bool | None, *, first: float, on: float, off: float) -> bool:
    """On above `on`, off below `off`, else as before. A first reading is compared to `first`."""
    if was_on is None:
        return bool(value > first)
    return bool(value >= off if was_on else value > on)


class Stabiliser:
    """Flips a shown finger only when most of the recent readings agree.

    "Recent" is a span of time rather than a number of frames, so it feels the same at any frame
    rate. At very low rates the last two readings are still compared.
    """

    def __init__(self) -> None:
        self._readings: deque[tuple[float, Fingers]] = deque()
        self.shown: Fingers = (False, False, False, False, False)

    def update(self, reading: Fingers, span: float, now: float) -> None:
        readings = self._readings
        first = not readings
        readings.append((now, reading))
        while len(readings) > config.MIN_READINGS and now - readings[0][0] > span + _SLACK:
            readings.popleft()
        if first or span <= 0:  # nothing to compare with, or smoothing is off
            self.shown = reading
            return
        needed = config.STABLE_PERCENT * len(readings)
        thumb_up, index, middle, ring, pinky = (
            not shown if 100 * sum(past[i] != shown for _, past in readings) >= needed else shown
            for i, shown in enumerate(self.shown)
        )
        self.shown = (thumb_up, index, middle, ring, pinky)


@dataclass
class _Track:
    """One hand followed over time."""

    track_id: int
    observation: HandObservation
    first_seen: float
    side: str
    last_seen: float = 0.0
    counted: bool = False
    fingers_on: tuple[bool, ...] | None = None  # index to pinky, for hysteresis
    thumb_on: bool | None = None  # the network's answer, for hysteresis
    sides: deque[tuple[float, str]] = field(default_factory=deque)
    stabiliser: Stabiliser = field(default_factory=Stabiliser)

    def see(self, observation: HandObservation, span: float, now: float) -> None:
        self.observation, self.last_seen = observation, now
        self.counted = self.counted or now - self.first_seen >= config.CONFIRM_S - _SLACK
        self._vote(now)
        self.stabiliser.update(self._read(), span, now)

    def _vote(self, now: float) -> None:
        self.sides.append((now, self.observation.handedness))
        while now - self.sides[0][0] > config.SIDE_VOTE_S + _SLACK:
            self.sides.popleft()
        lefts = sum(side == "Left" for _, side in self.sides)
        if 2 * lefts != len(self.sides):  # a tie changes nothing
            self.side = "Left" if 2 * lefts > len(self.sides) else "Right"

    def _read(self) -> Fingers:
        """The fingers in the current observation, with hysteresis."""
        was = self.fingers_on or (None,) * 4
        index, middle, ring, pinky = (
            hysteresis(
                ratio,
                on,
                first=config.FINGER_RAISED,
                on=config.FINGER_ON,
                off=config.FINGER_OFF,
            )
            for ratio, on in zip(fingers.ratios(self.observation.world), was, strict=True)
        )
        self.fingers_on = (index, middle, ring, pinky)
        measured = thumb.features(self.observation.image_px)
        self.thumb_on = hysteresis(
            thumb.probability(measured),
            self.thumb_on,
            first=config.THUMB_RAISED,
            on=config.THUMB_ON,
            off=config.THUMB_OFF,
        )
        # The flat-hand rule is added on top, so it never sticks once the hand closes.
        up = self.thumb_on or thumb.flat_hand(measured, self.fingers_on)
        return (up, index, middle, ring, pinky)


def _match(
    tracks: Sequence[_Track], observations: Sequence[HandObservation], limit: float
) -> Sequence[_Track | None]:
    """For each observation, the track it continues, or None for a new hand.

    Wrists are matched as a whole, trying every pairing, so that one hand cannot take the track
    that fits the other much better. A hand left without a track costs as much as the longest
    move allowed.
    """

    def cost(pairing: tuple[_Track | None, ...]) -> float:
        total = 0.0
        for seen, track in zip(observations, pairing, strict=True):
            if track is None:
                total += limit
                continue
            moved = float(np.linalg.norm(seen.image_px[0] - track.observation.image_px[0]))
            if moved > limit:
                return math.inf
            total += moved
        return total

    choices = [*tracks, *[None] * len(observations)]
    return min(itertools.permutations(choices, len(observations)), key=cost)


class Tracker:
    def __init__(self, smoothing: str = config.DEFAULT_SMOOTHING) -> None:
        self.smoothing = smoothing  # a key of config.SMOOTHING_LEVELS
        self._tracks: list[_Track] = []
        self._ids = itertools.count()

    def update(
        self, observations: list[HandObservation], frame_width: int, now: float
    ) -> HandState:
        """Take in the hands found in one new frame."""
        self._tracks = [t for t in self._tracks if now - t.last_seen <= config.GRACE_S + _SLACK]
        span = config.SMOOTHING_LEVELS[self.smoothing]
        matches = _match(self._tracks, observations, config.MATCH_LIMIT * frame_width)
        for seen, track in zip(observations, matches, strict=True):
            if track is None:
                track = _Track(next(self._ids), seen, first_seen=now, side=seen.handedness)
                self._tracks.append(track)
            track.see(seen, span, now)
        return self._state()

    def reset(self) -> None:
        """Forget every hand, for when the picture stops."""
        self._tracks.clear()

    def _state(self) -> HandState:
        counted = [t for t in self._tracks if t.counted]
        # At most two hands count: those seen most recently, then those followed longest.
        counted.sort(key=lambda t: (-t.last_seen, t.track_id))
        shown = sorted(counted[: config.MAX_HANDS], key=lambda t: t.track_id)
        sides = [t.side for t in shown]
        if len(shown) == 2 and sides[0] == sides[1]:
            # The camera faces the user, so the user's left hand is on the picture's right.
            first_x, second_x = (t.observation.image_px[0, 0] for t in shown)
            sides = ["Left", "Right"] if first_x > second_x else ["Right", "Left"]
        return HandState(
            tuple(
                TrackedHand(t.track_id, side, t.observation, t.stabiliser.shown)
                for t, side in zip(shown, sides, strict=True)
            )
        )
