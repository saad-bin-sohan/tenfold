"""Whether a thumb is raised: nine measurements of the picture, judged by a small network.

The measurements ignore position, rotation, size, mirroring and which hand it is. Landmarks are
numbered as MediaPipe numbers them: the wrist is 0, then four per finger from thumb to pinky.
"""

import functools
import json
from collections.abc import Sequence

import numpy as np

from tenfold import config, geometry

# The knuckle line and the first bone of each finger next to the thumb.
NEAR_THUMB = ((5, 9), (9, 13), (13, 17), (5, 6), (9, 10), (13, 14))


def features(image_px: np.ndarray) -> np.ndarray:
    """The nine measurements, from the 21 landmarks in pixels."""
    p = image_px
    size = max(geometry.length(p[9] - p[0]), geometry.EPS)  # wrist to middle knuckle
    across = geometry.unit(p[5] - p[17])  # toward the thumb side
    up = geometry.unit(p[9] - p[0])
    bend = geometry.angle(p[2] - p[1], p[3] - p[2]) + geometry.angle(p[3] - p[2], p[4] - p[3])
    tip_to_pinky = geometry.length(p[4] - p[17])
    gap = min(geometry.segment_distance(p[4], p[a], p[b]) for a, b in NEAR_THUMB)
    return np.array(
        (
            tip_to_pinky / size,
            np.dot(p[4] - p[5], across) / size,
            np.dot(p[4] - p[5], up) / size,
            bend / 90,
            tip_to_pinky / max(geometry.length(p[3] - p[17]), geometry.EPS),
            gap / size,
            geometry.length(p[4] - p[5]) / size,
            geometry.length(p[4] - p[9]) / size,
            np.dot(p[3] - p[5], across) / size,
        )
    )


@functools.cache
def _weights() -> dict[str, np.ndarray]:
    stored = json.loads(config.THUMB_MODEL_PATH.read_text("utf-8"))
    return {name: np.array(value, float) for name, value in stored.items()}


def probability(measured: np.ndarray) -> float:
    """How likely it is that the thumb is raised, 0 to 1."""
    w = _weights()
    scaled = (measured - w["mu"]) / w["sd"]
    hidden = np.tanh(scaled @ w["w1"] + w["b1"])
    return float(1 / (1 + np.exp(-(hidden @ w["w2"] + w["b2"]))))


def flat_hand(measured: np.ndarray, others: Sequence[bool]) -> bool:
    """A straight thumb on its own side of an open hand counts, whatever the network says."""
    bend_degrees, sideways = measured[3] * 90, measured[1]
    return bool(all(others) and bend_degrees < config.FLAT_THUMB_MAX_BEND_DEG and sideways > 0)
