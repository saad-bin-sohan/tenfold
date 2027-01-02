"""Strings across the picture. A struck one shakes, glows and settles."""

import math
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
POINTS = 101  # along a moving string
_SHIFT = 4  # points are given in sixteenths of a pixel, which keeps the curves smooth

GLOW_WIDTH = 18  # the line that is blurred into a glow, in layout pixels
GLOW_BLUR = 8  # how softly
GLOW_REACH = 40  # how far round the strings the glow is worked out
GLOW_SHRINK = 4  # it is worked out this many times smaller: a blur loses nothing by it


def strings(image: np.ndarray, layout: Strings, swings: Sequence[float], now: float) -> None:
    """Draw the strings. `swings` is how far each one moves now, in layout pixels."""
    across = image.shape[1] / config.LAYOUT_WIDTH
    down = image.shape[0] / config.LAYOUT_HEIGHT
    px = draw.sizes(image)
    thick, edge = max(1, px(4)), max(2, px(7))
    paths = []
    for number, (y, swing) in enumerate(zip(layout.ys, swings, strict=True)):
        along = np.linspace(0, 1, POINTS if swing else 2)  # a still string is one straight line
        xs = layout.left + along * (layout.right - layout.left)
        held = np.sin(np.pi * along)  # the ends of a string stay where they are
        waves = 4 + 0.6 * number
        phase = 2 * np.pi * (waves * along - config.VIBRATION_HZ * now) + number
        paths.append(np.stack([xs * across, (y + swing * held * np.sin(phase)) * down], axis=1))
    if any(swings):
        _glow(image, layout, paths, swings)
    for number, points in enumerate(paths):
        path = [np.round(points * 2**_SHIFT).astype(np.int32)]
        color = COLORS[number % len(COLORS)]
        cv2.polylines(image, path, False, theme.SHADOW, edge, cv2.LINE_AA, _SHIFT)
        cv2.polylines(image, path, False, color, thick, cv2.LINE_AA, _SHIFT)


def _glow(
    image: np.ndarray, layout: Strings, paths: Sequence[np.ndarray], swings: Sequence[float]
) -> None:
    """A soft light round each moving string. Only the band the strings are in is touched."""
    across = image.shape[1] / config.LAYOUT_WIDTH
    down = image.shape[0] / config.LAYOUT_HEIGHT
    left = max(math.floor((layout.left - GLOW_REACH) * across), 0)
    right = min(math.ceil((layout.right + GLOW_REACH) * across), image.shape[1])
    top = max(math.floor((layout.ys[0] - GLOW_REACH) * down), 0)
    bottom = min(math.ceil((layout.ys[-1] + GLOW_REACH) * down), image.shape[0])
    band = image[top:bottom, left:right]
    size = (band.shape[1], band.shape[0])
    small = (max(1, size[0] // GLOW_SHRINK), max(1, size[1] // GLOW_SHRINK))
    shrink = np.array((small[0] / size[0], small[1] / size[1]))
    light = np.zeros((small[1], small[0], 3), np.uint8)  # the colours, weighted by `cover`
    cover = np.zeros((small[1], small[0]), np.uint8)
    thick = max(1, round(GLOW_WIDTH * down / GLOW_SHRINK))
    for number, (points, swing) in enumerate(zip(paths, swings, strict=True)):
        if not swing:
            continue
        strength = min(swing / config.VIBRATION_PX, 1.0) ** 0.5
        # Half the points and no smoothed edges: the blur hides both, and they are much quicker.
        path = [np.round((points[::2] - (left, top)) * shrink * 2**_SHIFT).astype(np.int32)]
        color = tuple(round(part * strength) for part in COLORS[number % len(COLORS)])
        cv2.polylines(light, path, False, color, thick, cv2.LINE_8, _SHIFT)
        cv2.polylines(cover, path, False, round(255 * strength), thick, cv2.LINE_8, _SHIFT)
    soft = GLOW_BLUR * down / GLOW_SHRINK
    light = cv2.resize(cv2.GaussianBlur(light, (0, 0), soft), size)
    clear = 255 - cv2.resize(cv2.GaussianBlur(cover, (0, 0), soft), size)
    dimmed = cv2.multiply(band, cv2.merge((clear, clear, clear)), scale=1 / 255)
    band[:] = cv2.add(dimmed, light)
