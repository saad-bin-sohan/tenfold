"""The Back button in the bottom-right corner."""

import numpy as np

from tenfold.ui import draw, theme


def area(width: int, height: int) -> tuple[int, int, int, int]:
    """Left, top, width and height of the button: 144 by 72 on a 1280x720 picture."""
    scale = height / 720
    wide, high = round(144 * scale), round(72 * scale)
    return width - wide - round(16 * scale), height - high - round(24 * scale), wide, high


def button(image: np.ndarray, progress: float) -> None:
    """The button. While a hand is held on it, a ring fills."""
    left, top, wide, high = area(image.shape[1], image.shape[0])
    px = draw.sizes(image)
    draw.panel(image, left, top, wide, high, radius=px(16))
    middle = left + wide // 2
    if progress <= 0:
        draw.text(image, "Back", middle, top + px(40), px(26), weight=theme.BOLD, center=True)
        y = top + px(60)
        draw.text(image, "hold a hand here", middle, y, px(14), color=theme.MUTED, center=True)
        return
    edge = max(2, px(3))
    draw.outline(image, left, top, wide, high, radius=px(16), color=theme.ACCENT, thickness=edge)
    center = (middle, top + high // 2)
    draw.ring(image, center, px(28), progress, max(2, px(5)))
    y = center[1] + px(5)
    draw.text(image, "Back", middle, y, px(16), color=theme.ACCENT, weight=theme.BOLD, center=True)
