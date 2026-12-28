"""Small vector maths for the counting rules. A zero-length vector gives zero, never NaN."""

import numpy as np

EPS = 1e-9


def length(vector: np.ndarray) -> float:
    return float(np.linalg.norm(vector))


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(length(vector), EPS)


def angle(a: np.ndarray, b: np.ndarray) -> float:
    """The angle between two vectors in degrees, 0 to 180."""
    size = length(a) * length(b)
    if size < EPS:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / size, -1.0, 1.0))))


def segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """How far `point` is from the line segment from `a` to `b`."""
    along = b - a
    share = np.clip(np.dot(point - a, along) / max(float(np.dot(along, along)), EPS), 0.0, 1.0)
    return length(point - (a + share * along))
