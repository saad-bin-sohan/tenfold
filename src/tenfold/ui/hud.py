"""The count screen, the status screens and the overlays.

Sizes suit a 720-pixel-tall picture and scale with it.
"""

from collections import deque
from collections.abc import Sequence

import cv2
import numpy as np

from tenfold import config
from tenfold.tracking import HandState
from tenfold.ui import draw, theme

KEY_HINTS = ("M menu", "S skeleton", "P photo", "F full screen", "Q quit")
HELP = (
    ("1-5", "Choose a card or option"),
    ("Space", "Start or play again"),
    ("M", "Start menu"),
    ("Esc", "Up one level"),
    ("S", "Skeleton view on or off"),
    ("V", "Mirror on or off"),
    ("C", "Next camera"),
    ("F", "Full screen on or off"),
    ("P", "Save a photo"),
    ("R", "Report a wrong count"),
    ("[ ]", "Less or more smoothing"),
    ("- =", "Volume down or up"),
    ("G", "Steel or nylon strings"),
    ("L", "Swap the strumming hand"),
    ("D", "Debug details"),
    ("H", "Close this help"),
    ("Q", "Quit"),
)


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


def count_screen(image: np.ndarray, state: HandState, *, mirrored: bool, fps: float) -> None:
    """Everything Count mode draws over the camera picture and the skeletons."""
    hands = {hand.side: hand for hand in state.hands}
    for side in ("Left", "Right"):
        hand = hands.get(side)
        # Each card sits on the side of the picture where that hand appears.
        at_left = (side == "Left") == mirrored
        hand_card(image, side, None if hand is None else hand.raised, at_left=at_left)
    total(image, state.total)
    key_hints(image)
    if fps > 0:
        frame_rate(image, fps)


def hand_card(
    image: np.ndarray, side: str, raised: Sequence[bool] | None, *, at_left: bool
) -> None:
    """One hand's count and a dot for each finger. `raised` is None when the hand is not there."""
    px = draw.sizes(image)
    width, top = px(251), px(24)
    left = px(24) if at_left else image.shape[1] - px(24) - width
    draw.panel(image, left, top, width, px(168), radius=px(19))
    muted, bold = theme.MUTED, theme.BOLD
    draw.text(image, side.upper(), left + px(23), top + px(40), px(22), color=muted, weight=bold)
    number = "—" if raised is None else str(sum(raised))
    end = left + width - px(26)
    x = end - draw.text_width(number, px(52), theme.BOLD)
    draw.text(image, number, x, top + px(52), px(52), weight=theme.BOLD)
    for finger, name in enumerate("TIMRP"):
        center = (left + px(46 + 40 * finger), top + px(94))
        if raised is not None and raised[finger]:
            cv2.circle(image, center, px(14), theme.ACCENT, -1, cv2.LINE_AA)
        else:
            cv2.circle(image, center, px(13), theme.DIM, max(1, px(2)), cv2.LINE_AA)
        x, y = center[0], top + px(132)
        draw.text(image, name, x, y, px(16), color=muted, weight=bold, center=True)


def total(image: np.ndarray, value: int | None) -> None:
    """The number of raised fingers, large, at the bottom. A dash when no hand is there."""
    px = draw.sizes(image)
    width, height = px(220), px(150)
    middle, top = image.shape[1] // 2, image.shape[0] - px(50) - height
    draw.panel(image, middle - width // 2, top, width, height, radius=px(32))
    number = "—" if value is None else str(value)
    draw.text(image, number, middle, top + px(114), px(120), weight=theme.BOLD, center=True)
    draw.text(
        image,
        "TOTAL",
        middle,
        top + px(140),
        px(16),
        color=theme.MUTED,
        weight=theme.BOLD,
        center=True,
    )


def key_hints(image: np.ndarray, hints: Sequence[str] = KEY_HINTS) -> None:
    px = draw.sizes(image)
    x, y = px(24), image.shape[0] - px(24)
    for hint in hints:
        draw.text(image, hint, x, y, px(18), color=theme.MUTED, weight=theme.MEDIUM)
        x += draw.text_width(hint, px(18), theme.MEDIUM) + px(13)


def frame_rate(image: np.ndarray, fps: float) -> None:
    px = draw.sizes(image)
    label = f"{round(fps)} FPS"
    x = image.shape[1] - px(24) - draw.text_width(label, px(18), theme.MEDIUM)
    y = image.shape[0] - px(24)
    draw.text(image, label, x, y, px(18), color=theme.MUTED, weight=theme.MEDIUM)


def _top_panel(image: np.ndarray, width: int, height: int) -> int:
    """A panel at the top of the picture. Returns where it starts, down the picture."""
    px = draw.sizes(image)
    left = image.shape[1] // 2 - px(width) // 2
    draw.panel(image, left, px(24), px(width), px(height), radius=px(20))
    return px(24)


def help_panel(image: np.ndarray) -> None:
    px = draw.sizes(image)
    width, height = px(440), px(30) * len(HELP) + px(92)
    left, top = (image.shape[1] - width) // 2, px(24)  # clear of the total below
    draw.panel(image, left, top, width, height, radius=px(20))
    middle = image.shape[1] // 2
    draw.text(image, "Keys", middle, top + px(46), px(30), weight=theme.BOLD, center=True)
    y = top + px(88)
    for key, action in HELP:
        draw.text(
            image,
            key,
            left + px(80),
            y,
            px(22),
            color=theme.ACCENT,
            weight=theme.BOLD,
            center=True,
        )
        draw.text(image, action, left + px(132), y, px(22))
        y += px(30)


def report_panel(image: np.ndarray, typed: str, shown: int | None) -> None:
    """Asks for the right total while the picture stands still."""
    px = draw.sizes(image)
    top, middle = _top_panel(image, 680, 192), image.shape[1] // 2
    ask = "Type the correct total, then Enter (Esc cancels)"
    draw.text(image, ask, middle, top + px(44), px(24), center=True)
    draw.text(
        image,
        typed or "_",
        middle,
        top + px(118),
        px(64),
        color=theme.ACCENT,
        weight=theme.BOLD,
        center=True,
    )
    wait = f"{config.REPORT_DELAY_S:.0f}-second countdown"
    note = f"Counted {shown}. Not your pose? Press R for a {wait}."
    draw.text(image, note, middle, top + px(164), px(18), color=theme.MUTED, center=True)


def countdown(image: np.ndarray, seconds: int) -> None:
    px = draw.sizes(image)
    top, middle = _top_panel(image, 420, 112), image.shape[1] // 2
    title = f"Hold your pose: {seconds}"
    draw.text(image, title, middle, top + px(56), px(40), weight=theme.BOLD, center=True)
    draw.text(image, "Esc cancels", middle, top + px(90), px(18), color=theme.MUTED, center=True)


def message(image: np.ndarray, string: str, *, top: int = 24) -> None:
    """A short notice at the top of the picture."""
    px = draw.sizes(image)
    width = draw.text_width(string, px(24)) + px(48)
    middle, top = image.shape[1] // 2, px(top)
    draw.panel(image, middle - width // 2, top, width, px(52))
    draw.text(image, string, middle, top + px(34), px(24), center=True)


def debug_panel(image: np.ndarray, lines: Sequence[str], *, top: int = 16) -> None:
    px = draw.sizes(image)
    size, step, edge = px(18), px(28), px(16)
    width = max(draw.text_width(line, size) for line in lines) + 2 * edge
    draw.panel(image, edge, px(top), width, step * len(lines) + edge)
    for row, line in enumerate(lines):
        draw.text(image, line, 2 * edge, px(top) + step * (row + 1), size)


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
