import json
from pathlib import Path

import numpy as np
import pytest

from tenfold import fingers, geometry, thumb

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "golden_hands.json").read_text("utf-8"))
CASES = GOLDEN["cases"]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_real_hand(case):
    image_px = np.array(case["image_px"], float)
    expected = tuple(bool(state) for state in case["expected_fingers"])
    assert fingers.classify(image_px, np.array(case["world_m"], float)) == expected
    probability = thumb.probability(thumb.features(image_px))
    assert probability == pytest.approx(case["thumb_probability"], abs=0.001)


def turned(degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    return np.array(((np.cos(a), -np.sin(a)), (np.sin(a), np.cos(a))))


@pytest.mark.parametrize(
    ("matrix", "shift"),
    [(turned(37), 0), (turned(180), 0), (np.eye(2) * 2.5, 0), (np.diag((-1, 1)), 1280), (1, 300)],
    ids=["turned", "upside down", "larger", "mirrored", "moved"],
)
def test_thumb_measurements_do_not_depend_on_how_the_hand_lies(matrix, shift):
    for case in CASES:
        points = np.array(case["image_px"], float)
        changed = points @ np.atleast_2d(matrix * np.eye(2)).T + shift
        np.testing.assert_allclose(thumb.features(changed), thumb.features(points), atol=1e-6)


@pytest.mark.parametrize(
    ("bend_degrees", "sideways", "others", "counts"),
    [
        (20, 0.5, (True, True, True, True), True),
        (20, 0.5, (True, True, True, False), False),  # not an open hand
        (75, 0.5, (True, True, True, True), False),  # thumb bent
        (20, -0.1, (True, True, True, True), False),  # thumb across the palm
    ],
)
def test_flat_hand_rule(bend_degrees, sideways, others, counts):
    measured = np.zeros(9)
    measured[1], measured[3] = sideways, bend_degrees / 90
    assert thumb.flat_hand(measured, others) is counts


@pytest.mark.parametrize(("reach", "up"), [(1.19, False), (1.21, True)])
def test_finger_is_raised_when_the_tip_reaches_far_enough_past_the_joint(reach, up):
    world = np.zeros((21, 3))
    world[fingers.PIPS] = (0, -0.05, 0)
    world[fingers.TIPS] = (0, -0.05 * reach, 0)
    assert fingers.classify(np.array(CASES[0]["image_px"], float), world)[1:] == (up,) * 4


def test_a_collapsed_hand_gives_numbers_not_errors():
    points = np.zeros((21, 2))
    assert np.isfinite(thumb.features(points)).all()
    assert geometry.angle(points[0], points[1]) == 0.0
    assert not any(fingers.classify(points, np.zeros((21, 3))))
