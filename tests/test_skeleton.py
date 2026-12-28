import json
from pathlib import Path

import numpy as np
import pytest

from tenfold.ui import draw, skeleton, theme

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "golden_hands.json").read_text("utf-8"))


def blank() -> np.ndarray:
    return np.full((720, 1280, 3), theme.BACKGROUND, np.uint8)


FOLDED = (False,) * 5


def upright_hand() -> np.ndarray:
    """21 points with the wrist at (300, 500) and the fingers above it."""
    points = [(300, 500)]
    for x in (200, 260, 300, 340, 380):
        points += [(x, y) for y in (400, 360, 320, 280)]
    return np.array(points, float)


def test_every_real_hand_is_drawn_at_its_landmarks():
    for case in GOLDEN["cases"]:
        image = blank()
        points = np.array(case["image_px"])
        raised = case["expected_fingers"]
        skeleton.draw_hand(image, points, "Left", raised=raised, mirrored=False)
        for x, y in points.round().astype(int):
            assert (image[y, x] != theme.BACKGROUND).any(), case["id"]


@pytest.mark.parametrize(("mirrored", "wrist_x"), [(False, 300), (True, 980)])
def test_mirrored_picture_gets_a_mirrored_skeleton(mirrored, wrist_x):
    image = blank()
    skeleton.draw_hand(image, upright_hand(), "Left", raised=FOLDED, mirrored=mirrored)
    assert tuple(image[500, wrist_x]) == theme.TEXT
    assert tuple(image[500, 1280 - wrist_x]) == theme.BACKGROUND


@pytest.mark.parametrize("fingers_up", [True, False])
def test_label_is_on_the_far_side_of_the_wrist_from_the_fingers(monkeypatch, fingers_up):
    written = []

    def record(image, label, x, y, size, **style):
        written.append((label, y))

    monkeypatch.setattr(draw, "text", record)
    points = upright_hand()
    if not fingers_up:
        points[:, 1] = 1000 - points[:, 1]  # turned over, with the wrist still at y = 500
    skeleton.draw_hand(blank(), points, "Right", raised=FOLDED, mirrored=False)
    [(label, y)] = written
    assert label == "Right"
    assert (y > 500) is fingers_up


def test_label_stays_inside_the_picture(monkeypatch):
    panels = []
    monkeypatch.setattr(draw, "panel", lambda image, *box, **k: panels.append(box))
    low = upright_hand() + np.array((-295, 219))
    skeleton.draw_hand(blank(), low, "Left", raised=FOLDED, mirrored=False)
    [(left, top, _, height)] = panels
    assert left >= 0
    assert top + height <= 720


@pytest.mark.parametrize("finger", range(5))
def test_only_raised_fingers_are_lit_and_ringed(finger):
    image = blank()
    raised = tuple(i == finger for i in range(5))
    skeleton.draw_hand(image, upright_hand(), "Left", raised=raised, mirrored=False)
    for i, x in enumerate((200, 260, 300, 340, 380)):  # one column per finger
        up = i == finger
        assert tuple(image[340, x]) == (theme.ACCENT if up else theme.DIM)
        assert tuple(image[280 - 11, x]) == (theme.ACCENT if up else theme.BACKGROUND)
    # The thumb's first bone, from the wrist, goes with the thumb.
    assert tuple(image[450, 250]) == (theme.ACCENT if finger == 0 else theme.DIM)
