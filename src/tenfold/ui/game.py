"""What the menu and the games draw over the camera picture.

Sizes suit a 1280x720 picture and scale with it.
"""

from collections.abc import Sequence

import cv2
import numpy as np

from tenfold.ui import draw, hud, skeleton, theme

MENU_SHADE = 0.6  # how far the picture is darkened behind the menu
RESULTS_SHADE = 0.55
COMPUTER_HAND_SCALE = 0.9  # pixels per unit of its points, on a 720-pixel-tall picture


def dim(image: np.ndarray, amount: float) -> None:
    """Darken the whole picture, so that what is drawn next stands out."""
    dark = np.full_like(image, theme.BACKGROUND)
    image[:] = cv2.addWeighted(image, 1 - amount, dark, amount, 0)


def choice_card(
    image: np.ndarray,
    left: int,
    top: int,
    width: int,
    height: int,
    *,
    number: int,
    title: str,
    subtitle: str,
    subtitle_size: int,
    progress: float | None,
) -> None:
    """A numbered card. While its number is held up, `progress` fills the ring round it."""
    held, corner = progress is not None, height // 16
    draw.panel(image, left, top, width, height, radius=corner)
    if held:
        edge = max(2, height // 80)
        draw.outline(
            image, left, top, width, height, radius=corner, color=theme.ACCENT, thickness=edge
        )
    middle, radius = left + width // 2, height * 19 // 100
    center = (middle, top + height * 36 // 100)
    draw.ring(image, center, radius, progress or 0.0, max(2, height // 40))
    size = radius * 105 // 100
    color = theme.ACCENT if held else theme.TEXT
    y = center[1] + size * 36 // 100
    draw.text(image, str(number), middle, y, size, color=color, weight=theme.BOLD, center=True)
    room = width - height // 8
    size = draw.fitted(title, height * 105 // 1000, room, theme.BOLD)
    y = top + height * 73 // 100
    draw.text(image, title, middle, y, size, weight=theme.BOLD, center=True)
    size = draw.fitted(subtitle, subtitle_size, room, theme.MEDIUM)
    y = top + height * 87 // 100
    draw.text(image, subtitle, middle, y, size, color=theme.MUTED, weight=theme.MEDIUM, center=True)


def menu(
    image: np.ndarray,
    cards: Sequence[tuple[str, str]],
    held: int | None,
    progress: float,
    tip: str,
    *,
    title: str = "Tenfold",
    ask: str = "",
    hints: Sequence[str] = ("Q quit",),
) -> None:
    """A title and numbered cards. `held` is the number being held up, if it is one."""
    dim(image, MENU_SHADE)
    scale = min(image.shape[0] / 720, image.shape[1] / 1280)  # a narrow picture shrinks it all

    def px(pixels: float) -> int:
        return round(pixels * scale)

    middle, down = image.shape[1] // 2, (image.shape[0] - px(720)) // 2
    draw.text(image, title, middle, down + px(190), px(74), weight=theme.BOLD, center=True)
    ask = ask or f"Hold up fingers to choose, or press 1-{len(cards)}"
    draw.text(image, ask, middle, down + px(241), px(24), color=theme.MUTED, center=True)
    gap, count = px(24), len(cards)
    width = min(px(271), (px(1232) - (count - 1) * gap) // count)  # five cards are narrower
    left = middle - (count * (width + gap) - gap) // 2
    for number, (name, subtitle) in enumerate(cards, start=1):
        choice_card(
            image,
            left,
            down + px(300),
            width,
            px(251),
            number=number,
            title=name,
            subtitle=subtitle,
            subtitle_size=px(18),
            progress=progress if number == held else None,
        )
        left += width + gap
    if tip:
        draw.text(image, tip, middle, down + px(612), px(18), color=theme.MUTED, center=True)
    hud.key_hints(image, hints)


def score_card(image: np.ndarray, label: str, value: int, *, at_left: bool) -> None:
    """The score in the top-left corner, or the best score, quieter, in the top-right."""
    px = draw.sizes(image)
    width, top = px(200), px(24)
    left = px(24) if at_left else image.shape[1] - px(24) - width
    draw.panel(image, left, top, width, px(97), radius=px(16))
    x, y = left + px(23), top + px(34)
    draw.text(image, label, x, y, px(19), color=theme.MUTED, weight=theme.BOLD)
    number = str(value)
    x = left + width - px(24) - draw.text_width(number, px(40), theme.BOLD)
    color = theme.TEXT if at_left else theme.MUTED
    draw.text(image, number, x, top + px(76), px(40), color=color, weight=theme.BOLD)


def target_card(
    image: np.ndarray,
    heading: str,
    words: str,
    *,
    bar: float | None,
    good: bool,
    height: int = 192,
) -> None:
    """The round, what it asks for and the time left (`bar`, 1 down to 0)."""
    px = draw.sizes(image)
    width, top, middle = px(460), px(24), image.shape[1] // 2
    left = middle - width // 2
    draw.panel(image, left, top, width, px(height), radius=px(20))
    muted, bold = theme.MUTED, theme.BOLD
    y = top + px(42)
    draw.text(image, heading, middle, y, px(20), color=muted, weight=bold, center=True)
    color = theme.ACCENT if good else theme.TEXT
    y = top + px(113)
    size = draw.fitted(words, px(68), width - px(48), bold)  # a long sum is written smaller
    draw.text(image, words, middle, y, size, color=color, weight=bold, center=True)
    if bar is None:
        return
    start, end, y = left + px(40), left + width - px(40), top + px(152)
    cv2.line(image, (start, y), (end, y), theme.TRACK, px(12), cv2.LINE_AA)
    if bar > 0:
        reach = start + round((end - start) * bar)
        cv2.line(image, (start, y), (reach, y), theme.ACCENT, px(12), cv2.LINE_AA)


def hold_ring(
    image: np.ndarray,
    progress: float,
    words: str = "hold it...",
    color: tuple[int, int, int] = theme.ACCENT,
) -> None:
    """Beside the total: fills while a number is being held, with a word underneath."""
    px = draw.sizes(image)
    center = (image.shape[1] // 2 + px(169), image.shape[0] - px(125))
    draw.ring(image, center, px(36), progress, px(8))
    x, y = center[0], center[1] + px(59)
    draw.text(image, words, x, y, px(19), color=color, weight=theme.BOLD, center=True)


def computer_card(image: np.ndarray, points: np.ndarray, raised: Sequence[bool], word: str) -> None:
    """The computer's move, in the middle of the picture: its hand, and the word for it."""
    px = draw.sizes(image)
    width, top, middle = px(300), px(190), image.shape[1] // 2
    draw.panel(image, middle - width // 2, top, width, px(324), radius=px(20))
    draw.text(
        image,
        "COMPUTER",
        middle,
        top + px(36),
        px(20),
        color=theme.MUTED,
        weight=theme.BOLD,
        center=True,
    )
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    scale = COMPUTER_HAND_SCALE * image.shape[0] / 720
    placed = (points - centre) * scale + (middle, top + px(160))
    skeleton.draw_hand(image, placed, None, raised=raised, mirrored=False)
    draw.text(image, word, middle, top + px(304), px(44), weight=theme.BOLD, center=True)


def move_card(
    image: np.ndarray, label: str, words: str, color: tuple[int, int, int] = theme.TEXT
) -> None:
    """Your hand's move, at the bottom where the other screens show the total."""
    px = draw.sizes(image)
    width, height = px(300), px(130)
    middle, top = image.shape[1] // 2, image.shape[0] - px(50) - height
    draw.panel(image, middle - width // 2, top, width, height, radius=px(28))
    size = draw.fitted(words, px(56), width - px(40), theme.BOLD)
    draw.text(image, words, middle, top + px(80), size, color=color, weight=theme.BOLD, center=True)
    draw.text(
        image,
        label,
        middle,
        top + px(114),
        px(16),
        color=theme.MUTED,
        weight=theme.BOLD,
        center=True,
    )


def results(
    image: np.ndarray,
    score: int | str,
    rows: Sequence[tuple[str, str]],
    held: int | None,
    progress: float,
    *,
    cheer: bool,
    heading: str = "FINAL SCORE",
    heading_color: tuple[int, int, int] = theme.MUTED,
) -> None:
    """The end of a game and its two choices. `cheer` picks out the last row, a new best."""
    dim(image, RESULTS_SHADE)
    px = draw.sizes(image)
    muted, bold = theme.MUTED, theme.BOLD
    width, top, middle = px(560), px(40), image.shape[1] // 2
    left = middle - width // 2
    draw.panel(image, left, top, width, px(352), radius=px(24))
    y = top + px(50)
    draw.text(image, heading, middle, y, px(20), color=heading_color, weight=bold, center=True)
    draw.text(image, str(score), middle, top + px(158), px(104), weight=bold, center=True)
    y = top + px(216)
    for row, (label, value) in enumerate(rows):
        picked = cheer and row == len(rows) - 1
        color = theme.ACCENT if picked else muted
        draw.text(image, label, left + px(70), y, px(26), color=color, weight=theme.MEDIUM)
        x = left + width - px(70) - draw.text_width(value, px(26), bold)
        color = theme.ACCENT if picked else theme.TEXT
        draw.text(image, value, x, y, px(26), color=color, weight=bold)
        y += px(46)
    card, gap = px(260), px(24)
    x = middle - card - gap // 2
    choices = (("Play again", "or press Space"), ("Menu", "or press M"))
    for number, (title, subtitle) in enumerate(choices, start=1):
        choice_card(
            image,
            x,
            px(412),
            card,
            px(204),
            number=number,
            title=title,
            subtitle=subtitle,
            subtitle_size=px(17),
            progress=progress if number == held else None,
        )
        x += card + gap
    ask = "Hold up 1 or 2 fingers to choose"
    draw.text(image, ask, middle, px(654), px(20), color=muted, center=True)
    hud.key_hints(image, ("M menu",))
