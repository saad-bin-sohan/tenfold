"""Text and translucent panels."""

import cv2
import numpy as np

from tenfold.ui import theme

_NO_LIMIT = (1 << 15, 1 << 15)  # measuring needs an image size; this one never wraps


def text_width(string: str, size: int, weight: int = theme.REGULAR) -> int:
    return cv2.getTextSize(_NO_LIMIT, string, (0, size), theme.FONT, size, weight)[2]


def text(
    image: np.ndarray,
    string: str,
    x: int,
    y: int,
    size: int,
    *,
    color: tuple[int, int, int] = theme.TEXT,
    weight: int = theme.REGULAR,
    center: bool = False,
) -> None:
    """Draw one line with its baseline at y, starting at x or centred on it."""
    if center:
        x -= text_width(string, size, weight) // 2
    cv2.putText(image, string, (x, y), color, theme.FONT, size, weight)


def wrap(string: str, size: int, width: int, weight: int = theme.REGULAR) -> list[str]:
    lines: list[str] = []
    for word in string.split():
        joined = f"{lines[-1]} {word}" if lines else word
        if lines and text_width(joined, size, weight) <= width:
            lines[-1] = joined
        else:
            lines.append(word)
    return lines


def panel(image: np.ndarray, x: int, y: int, width: int, height: int, *, radius: int = 14) -> None:
    """A translucent rounded rectangle. Only its own region is blended."""
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + width, image.shape[1]), min(y + height, image.shape[0])
    if left >= right or top >= bottom:
        return
    mask = np.zeros((height, width), np.uint8)
    r = min(radius, (width - 1) // 2, (height - 1) // 2)
    cv2.rectangle(mask, (r, 0), (width - 1 - r, height - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (width - 1, height - 1 - r), 255, -1)
    for center_x in (r, width - 1 - r):
        for center_y in (r, height - 1 - r):
            cv2.circle(mask, (center_x, center_y), r, 255, -1, cv2.LINE_AA)
    weight = mask[top - y : bottom - y, left - x : right - x, None] * np.float32(
        theme.PANEL_ALPHA / 255
    )
    region = image[top:bottom, left:right]
    blended = region * (1 - weight) + np.array(theme.PANEL, np.float32) * weight
    region[:] = (blended + 0.5).astype(np.uint8)
