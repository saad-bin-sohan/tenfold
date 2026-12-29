"""The computer's three hands in Rock Paper Scissors, as fixed points to draw a skeleton from.

A hand is the same 21 landmarks the skeleton drawing takes: the wrist, then four points along
each finger, thumb to pinky, from its base to its tip. The palm faces the viewer, y grows
downwards, and only the proportions matter.
"""

from typing import NamedTuple

import numpy as np


class Hand(NamedTuple):
    points: np.ndarray  # (21, 2), read-only
    raised: tuple[bool, bool, bool, bool, bool]  # the fingers to light up, thumb to pinky


type _Finger = tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]

_WRIST = (100, 250)

# The thumb: out to the side, across the curled fingers, or holding the ring finger down.
_THUMB_OUT: _Finger = ((72, 232), (48, 207), (31, 181), (16, 157))
_THUMB_ACROSS: _Finger = ((72, 232), (49, 203), (60, 182), (92, 183))
_THUMB_TUCKED: _Finger = ((72, 232), (56, 201), (82, 186), (117, 176))

# The other fingers standing up, as in an open hand.
_INDEX_UP: _Finger = ((70, 150), (62, 105), (58, 75), (55, 47))
_MIDDLE_UP: _Finger = ((100, 142), (100, 93), (100, 61), (100, 30))
_RING_UP: _Finger = ((127, 148), (134, 102), (138, 72), (142, 44))
_PINKY_UP: _Finger = ((151, 164), (166, 130), (175, 107), (183, 84))

# Index and middle spread into a V.
_INDEX_V: _Finger = ((70, 150), (53, 108), (43, 80), (33, 52))
_MIDDLE_V: _Finger = ((100, 142), (108, 94), (113, 62), (118, 31))

# Curled into the palm: a little above the knuckle, then back down toward the wrist.
_INDEX_CURLED: _Finger = ((70, 150), (66, 121), (69, 141), (73, 163))
_MIDDLE_CURLED: _Finger = ((100, 142), (99, 110), (100, 132), (101, 157))
_RING_CURLED: _Finger = ((127, 148), (129, 118), (127, 139), (123, 162))
_PINKY_CURLED: _Finger = ((151, 164), (157, 137), (152, 156), (145, 175))


def _points(*fingers: _Finger) -> np.ndarray:
    points = np.array([_WRIST, *(joint for finger in fingers for joint in finger)], np.float64)
    points.setflags(write=False)
    return points


ROCK = Hand(
    _points(_THUMB_ACROSS, _INDEX_CURLED, _MIDDLE_CURLED, _RING_CURLED, _PINKY_CURLED),
    (False, False, False, False, False),
)
PAPER = Hand(
    _points(_THUMB_OUT, _INDEX_UP, _MIDDLE_UP, _RING_UP, _PINKY_UP),
    (True, True, True, True, True),
)
SCISSORS = Hand(
    _points(_THUMB_TUCKED, _INDEX_V, _MIDDLE_V, _RING_CURLED, _PINKY_CURLED),
    (False, True, True, False, False),
)
