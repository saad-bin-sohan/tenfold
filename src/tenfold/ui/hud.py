"""Status screens and overlays. Sizes suit a 720-pixel-tall picture and scale with it."""

from collections import deque
from collections.abc import Sequence

import numpy as np

from tenfold import config
from tenfold.ui import draw, theme


def status_screen(title: str, lines: Sequence[str], hint: str) -> np.ndarray:
    """A full picture for the times when there is no camera image."""
    width, height = config.FRAME_WIDTH, config.FRAME_HEIGHT
    image = np.full((height, width, 3), theme.BACKGROUND, np.uint8)
    middle, y = width // 2, height * 2 // 5
    image[y - 80 : y - 74, middle - 28 : middle + 28] = theme.ACCENT
    draw.text(image, title, middle, y, 42, weight=theme.BOLD, center=True)
    y += 58
    for line in lines:
        for part in draw.wrap(line, 24, width * 4 // 5) or [""]:
            draw.text(image, part, middle, y, 24, color=theme.MUTED, center=True)
            y += 36
    draw.text(image, hint, middle, height - 44, 20, color=theme.MUTED, center=True)
    return image


def total(image: np.ndarray, value: int | None) -> None:
    """The number of raised fingers, large, at the bottom. A dash when no hand is there."""
    scale = image.shape[0] / 720
    width, height = round(220 * scale), round(150 * scale)
    middle, top = image.shape[1] // 2, image.shape[0] - round(50 * scale) - height
    draw.panel(image, middle - width // 2, top, width, height, radius=round(20 * scale))
    number = "—" if value is None else str(value)
    draw.text(
        image,
        number,
        middle,
        top + round(112 * scale),
        round(124 * scale),
        weight=theme.BOLD,
        center=True,
    )
    draw.text(
        image,
        "TOTAL",
        middle,
        top + round(136 * scale),
        round(18 * scale),
        color=theme.MUTED,
        weight=theme.BOLD,
        center=True,
    )


def message(image: np.ndarray, string: str) -> None:
    """A short notice at the top of the picture."""
    scale = image.shape[0] / 720
    size, height = round(24 * scale), round(52 * scale)
    width = draw.text_width(string, size) + round(48 * scale)
    middle, top = image.shape[1] // 2, round(24 * scale)
    draw.panel(image, middle - width // 2, top, width, height)
    draw.text(image, string, middle, top + round(34 * scale), size, center=True)


def debug_panel(image: np.ndarray, lines: Sequence[str]) -> None:
    scale = image.shape[0] / 720
    size, step, edge = round(18 * scale), round(28 * scale), round(16 * scale)
    width = max(draw.text_width(line, size) for line in lines) + 2 * edge
    draw.panel(image, edge, edge, width, step * len(lines) + edge)
    for row, line in enumerate(lines):
        draw.text(image, line, 2 * edge, edge + step * (row + 1), size)


class FpsMeter:
    """New pictures per second, over the last second."""

    def __init__(self) -> None:
        self._times: deque[float] = deque()

    def tick(self, now: float) -> None:
        self._times.append(now)

    def value(self, now: float) -> float:
        while self._times and now - self._times[0] > config.FPS_SPAN_S:
            self._times.popleft()
        if len(self._times) < 2 or self._times[-1] <= self._times[0]:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])
