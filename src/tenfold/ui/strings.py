"""Strings across the picture. A struck one shakes and settles."""

from collections.abc import Sequence

import cv2
import numpy as np

from tenfold import config
from tenfold.music.strum import Strings
from tenfold.ui import draw, theme

# From the top string: red, orange, yellow, mint, blue, violet (as blue, green, red).
COLORS = (
    (92, 92, 245),
    (60, 150, 250),
    (70, 215, 250),
    theme.ACCENT,
    (240, 175, 70),
    (230, 110, 190),
)
_SHIFT = 4  # points are given in sixteenths of a pixel, which keeps the curves smooth


def strings(image: np.ndarray, layout: Strings, swings: Sequence[float], now: float) -> None:
    """Draw the strings. `swings` is how far each one moves now, in layout pixels."""
    across = image.shape[1] / config.LAYOUT_WIDTH
    down = image.shape[0] / config.LAYOUT_HEIGHT
    px = draw.sizes(image)
    thick, edge = max(1, px(4)), max(2, px(7))
    xs = np.linspace(layout.left, layout.right, 251)
    along = (xs - layout.left) / (layout.right - layout.left)
    held = np.sin(np.pi * along)  # the ends of a string stay where they are
    for number, (y, swing) in enumerate(zip(layout.ys, swings, strict=True)):
        waves = 4 + 0.6 * number
        phase = 2 * np.pi * (waves * along - config.VIBRATION_HZ * now) + number
        points = np.stack([xs * across, (y + swing * held * np.sin(phase)) * down], axis=1)
        path = [np.round(points * 2**_SHIFT).astype(np.int32)]
        color = COLORS[number % len(COLORS)]
        cv2.polylines(image, path, False, theme.SHADOW, edge, cv2.LINE_AA, _SHIFT)
        cv2.polylines(image, path, False, color, thick, cv2.LINE_AA, _SHIFT)
