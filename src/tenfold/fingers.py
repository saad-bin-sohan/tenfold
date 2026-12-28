"""Which fingers of one hand are raised, judged from a single frame.

Fingers are always listed thumb, index, middle, ring, pinky.
"""

import numpy as np

from tenfold import config, geometry, thumb

type Fingers = tuple[bool, bool, bool, bool, bool]

# The middle joint and the tip of index, middle, ring and pinky.
PIPS = [6, 10, 14, 18]
TIPS = [8, 12, 16, 20]


def ratios(world: np.ndarray) -> np.ndarray:
    """|tip - wrist| / |middle joint - wrist| for the four fingers, from the 3D landmarks.

    A straight finger reaches well past its middle joint; a folded one comes back toward the wrist.
    """
    to_tip = np.linalg.norm(world[TIPS] - world[0], axis=1)
    to_joint = np.linalg.norm(world[PIPS] - world[0], axis=1)
    return to_tip / np.maximum(to_joint, geometry.EPS)


def classify(image_px: np.ndarray, world: np.ndarray) -> Fingers:
    """One frame on its own, with no hysteresis or smoothing."""
    index, middle, ring, pinky = (bool(r > config.FINGER_RAISED) for r in ratios(world))
    measured = thumb.features(image_px)
    up = thumb.probability(measured) > config.THUMB_RAISED
    up = up or thumb.flat_hand(measured, (index, middle, ring, pinky))
    return (up, index, middle, ring, pinky)
