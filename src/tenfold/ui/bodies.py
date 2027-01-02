"""The wood of the instruments: body, sound hole, bridge and neck, drawn behind the strings.

Each is painted once for a size of picture and then only blended onto it. Places are those of
the 1280x720 layout for a right-handed player, and colours are (blue, green, red).
"""

import functools
from dataclasses import dataclass, replace

import cv2
import numpy as np

from tenfold import config

OPACITY = 0.9  # the picture behind shows through a little
EDGE = 4  # width of the line round a body
HOLE = (33, 37, 43)
NECK = (42, 55, 75)
FRET = (132, 147, 162)
BRIDGE = (38, 47, 59)


@dataclass(frozen=True)
class Shape:
    neck: tuple[int, int, int]  # where it ends, its top and its bottom
    frets: tuple[int, int]  # the first one and the gap between them
    upper: tuple[int, int, int, int]  # the two rounded halves of the body:
    lower: tuple[int, int, int, int]  # centre x and y, half width, half height
    hole: tuple[int, int, int]  # centre x and y, radius
    bridge: tuple[int, int, int, int]  # left, top, right, bottom
    wood: tuple[int, int, int]
    edge: tuple[int, int, int]
    inlay: tuple[int, int, int]  # the ring round the hole


STEEL = Shape(
    neck=(600, 356, 544),
    frets=(70, 78),
    upper=(660, 450, 160, 150),
    lower=(860, 450, 215, 188),
    hole=(760, 450, 100),
    bridge=(985, 350, 1015, 550),
    wood=(61, 102, 151),
    edge=(37, 61, 95),
    inlay=(109, 168, 195),
)
SHAPES = {
    "steel": STEEL,
    # The paler top and dark ring of a classical guitar.
    "nylon": replace(STEEL, wood=(86, 146, 196), edge=(42, 76, 116), inlay=(40, 58, 116)),
    "ukulele": Shape(
        neck=(710, 378, 522),
        frets=(60, 66),
        upper=(770, 450, 115, 108),
        lower=(905, 450, 148, 135),
        hole=(835, 450, 62),
        bridge=(985, 378, 1012, 522),
        wood=(50, 86, 160),
        edge=(28, 48, 96),
        inlay=(142, 196, 222),
    ),
}


def draw(image: np.ndarray, name: str, *, mirrored: bool) -> None:
    """Put the instrument called `name` on the picture."""
    region, paint, clear = _painted(name, mirrored, image.shape[1], image.shape[0])
    image[region] = cv2.add(cv2.multiply(image[region], clear, scale=1 / 255), paint)


@functools.lru_cache(maxsize=6)  # three instruments, either way round
def _painted(
    name: str, mirrored: bool, width: int, height: int
) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
    """The part of the picture it covers, its colours there, and how much shows through."""
    shape = SHAPES[name]
    paint = np.zeros((height, width, 3), np.uint8)
    cover = np.zeros((height, width), np.uint8)
    across, down = width / config.LAYOUT_WIDTH, height / config.LAYOUT_HEIGHT

    def at(x: int, y: int) -> tuple[int, int]:
        return round((config.LAYOUT_WIDTH - x if mirrored else x) * across), round(y * down)

    def oval(x: int, y: int, half_wide: int, half_high: int, color: tuple[int, int, int]) -> None:
        axes = (round(half_wide * across), round(half_high * down))
        for layer, value in ((paint, color), (cover, 255)):
            cv2.ellipse(layer, at(x, y), axes, 0, 0, 360, value, -1, cv2.LINE_AA)

    def box(left: int, top: int, right: int, bottom: int, color: tuple[int, int, int]) -> None:
        for layer, value in ((paint, color), (cover, 255)):
            cv2.rectangle(layer, at(left, top), at(right, bottom), value, -1, cv2.LINE_AA)

    halves = (shape.upper, shape.lower)
    for x, y, half_wide, half_high in halves:  # both edges first, so no line crosses the body
        oval(x, y, half_wide + EDGE, half_high + EDGE, shape.edge)
    for x, y, half_wide, half_high in halves:
        oval(x, y, half_wide, half_high, shape.wood)
    x, y, radius = shape.hole
    for extra, color in ((16, shape.inlay), (8, shape.wood), (0, HOLE)):
        oval(x, y, radius + extra, radius + extra, color)
    box(*shape.bridge, BRIDGE)
    end, top, bottom = shape.neck
    box(0, top, end, bottom, NECK)
    first, gap = shape.frets
    for fret in range(first, end - 20, gap):
        box(fret - 2, top, fret + 2, bottom, FRET)

    rows, columns = np.nonzero(cover)
    region = (slice(rows.min(), rows.max() + 1), slice(columns.min(), columns.max() + 1))
    # Drawn over black, the colours are already weighted by how much each pixel is covered.
    colors = cv2.convertScaleAbs(paint[region], alpha=OPACITY)
    clear = 255 - cv2.convertScaleAbs(cover[region], alpha=OPACITY)
    return region, colors, cv2.merge((clear, clear, clear))
