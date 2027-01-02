"""The panels of the instrument screens: its name, the chords and a few words of help.

Sizes suit a 1280x720 picture and scale with it.
"""

from collections.abc import Callable, Sequence

import numpy as np

from tenfold import config
from tenfold.ui import draw, theme

WARNING = (60, 150, 250)  # orange, as blue, green, red


def _sizes(image: np.ndarray) -> Callable[[float], int]:
    scale = min(image.shape[0] / 720, image.shape[1] / 1280)  # a narrow picture shrinks it all
    return lambda pixels: round(pixels * scale)


def _legible(image: np.ndarray, string: str, x: int, y: int, size: int) -> None:
    """Centred text with a shadow, to be read over any camera picture."""
    draw.text(image, string, x + 2, y + 2, size, color=theme.SHADOW, center=True)
    draw.text(image, string, x, y, size, center=True)


def title_card(image: np.ndarray, title: str, subtitle: str) -> None:
    px = _sizes(image)
    draw.panel(image, px(16), px(16), px(300), px(74), radius=px(14))
    draw.text(image, title, px(36), px(47), px(30), weight=theme.BOLD)
    draw.text(image, subtitle, px(36), px(76), px(19), color=theme.MUTED)


def chord_cards(image: np.ndarray, cards: Sequence[tuple[str, str]], current: str) -> None:
    """A card for each chord and how to pick it, along the top, with the current one lit."""
    px = _sizes(image)
    for number, (name, how) in enumerate(cards):
        left, top, width, height = px(372 + 148 * number), px(16), px(136), px(96)
        draw.panel(image, left, top, width, height, radius=px(12))
        chosen = name == current
        if chosen:
            edge = max(2, px(4))
            draw.outline(
                image,
                left,
                top,
                width,
                height,
                radius=px(12),
                color=theme.ACCENT,
                thickness=edge,
            )
        middle = left + width // 2
        color = theme.ACCENT if chosen else theme.TEXT
        y = top + px(50)
        draw.text(image, name, middle, y, px(44), color=color, weight=theme.BOLD, center=True)
        draw.text(image, how, middle, top + px(80), px(18), color=theme.MUTED, center=True)


def hand_hints(image: np.ndarray, *, strum_hand: str, mirrored: bool) -> None:
    """Which hand does what, written where each one appears. `strum_hand` is Left or Right."""
    px = _sizes(image)
    chord_hand = next(hand for hand in config.HANDS if hand != strum_hand)
    chord_x, strum_x = 173, 982
    if (chord_hand == "Left") != mirrored:  # the chord hand shows on the right
        chord_x, strum_x = config.LAYOUT_WIDTH - chord_x, config.LAYOUT_WIDTH - strum_x
    words = f"{chord_hand.lower()} hand picks the chord"
    _legible(image, words, px(chord_x), px(160), px(19))
    _legible(image, f"{strum_hand.lower()} hand strums", px(strum_x), px(250), px(19))


def notice(image: np.ndarray, string: str) -> None:
    """Something is wrong, under the title card."""
    px = _sizes(image)
    width = draw.text_width(string, px(20), theme.BOLD) + px(40)
    draw.panel(image, px(16), px(100), width, px(42), radius=px(12))
    draw.text(image, string, px(36), px(128), px(20), color=WARNING, weight=theme.BOLD)
