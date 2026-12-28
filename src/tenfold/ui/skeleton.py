"""Hand skeletons with raised fingers picked out, and an optional Left or Right label."""

import itertools
from collections.abc import Sequence

import cv2
import numpy as np

from tenfold.ui import draw, theme

# Landmark numbers: the wrist is 0, then four points along each finger, thumb to pinky.
PALM = ((0, 5), (5, 9), (9, 13), (13, 17), (0, 17))
# Thumb to pinky, each ending at the tip. The thumb is drawn from the wrist.
FINGERS = ((0, 1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def draw_hand(
    image: np.ndarray,
    points: np.ndarray,
    label: str | None,
    *,
    raised: Sequence[bool],
    mirrored: bool,
) -> None:
    """Draw one hand on the picture being shown.

    `points` are the 21 landmarks in pixels of the unmirrored camera frame. With `mirrored`
    the picture is the flipped frame, so the points are flipped to match. `raised` says which
    fingers are up, thumb to pinky. `label` names the hand beside the wrist, if given.
    """
    if mirrored:
        points = points * (-1, 1) + (image.shape[1], 0)
    scale = image.shape[0] / 720

    def size(pixels: float) -> int:
        return max(1, round(pixels * scale))

    spots = [(round(x), round(y)) for x, y in points.tolist()]
    lit: list[tuple[int, int]] = []
    folded: list[tuple[int, int]] = []
    for finger, up in zip(FINGERS, raised, strict=True):
        (lit if up else folded).extend(itertools.pairwise(finger))
    # Raised fingers go last, so that nothing is drawn over them.
    layers = ((folded, theme.DIM, 4), (PALM, theme.BONE, 4), (lit, theme.ACCENT, 6))
    # A dark edge under the lines keeps the hand visible against any background.
    for bones, _, width in layers:
        for start, end in bones:
            cv2.line(image, spots[start], spots[end], theme.SHADOW, size(width + 3), cv2.LINE_AA)
    for bones, color, width in layers:
        for start, end in bones:
            cv2.line(image, spots[start], spots[end], color, size(width), cv2.LINE_AA)
    for number, spot in enumerate(spots):
        radius = 7 if number == 0 else 5
        cv2.circle(image, spot, size(radius + 1.5), theme.SHADOW, -1, cv2.LINE_AA)
        cv2.circle(image, spot, size(radius), theme.TEXT, -1, cv2.LINE_AA)
    for finger, up in zip(FINGERS, raised, strict=True):
        if up:
            cv2.circle(image, spots[finger[-1]], size(11), theme.ACCENT, size(3), cv2.LINE_AA)
    if label is not None:
        _label(image, points, label, scale)


def _label(image: np.ndarray, points: np.ndarray, label: str, scale: float) -> None:
    """Name the hand just past the wrist, on the side away from the fingers."""
    text_size, padding = round(22 * scale), round(14 * scale)
    width = draw.text_width(label, text_size, theme.BOLD) + 2 * padding
    height = round(36 * scale)
    away = points[0] - points[9]  # from the middle knuckle to the wrist
    length = np.linalg.norm(away)
    away = away / length if length > 0 else np.array((0.0, 1.0))
    reach = abs(away[0]) * width / 2 + abs(away[1]) * height / 2 + 16 * scale
    x, y = points[0] + away * reach
    left = round(min(max(x - width / 2, 0), image.shape[1] - width))
    top = round(min(max(y - height / 2, 0), image.shape[0] - height))
    draw.panel(image, left, top, width, height, radius=round(10 * scale))
    draw.text(
        image,
        label,
        left + width // 2,
        top + round(26 * scale),
        text_size,
        weight=theme.BOLD,
        center=True,
    )
