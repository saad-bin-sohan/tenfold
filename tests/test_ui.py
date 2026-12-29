import numpy as np
import pytest

from tenfold.detector import HandObservation
from tenfold.fingers import Fingers
from tenfold.tracking import HandState, TrackedHand
from tenfold.ui import draw, hud, theme


def test_panel_blends_only_its_own_region():
    image = np.full((100, 100, 3), 200, np.uint8)
    draw.panel(image, 10, 10, 40, 30)
    assert (image[25, 30] < 100).all()
    assert (image[10, 10] == 200).all()  # rounded corner
    image[10:40, 10:50] = 200
    assert (image == 200).all()


def test_panel_that_runs_off_the_picture():
    image = np.zeros((50, 50, 3), np.uint8)
    draw.panel(image, 30, -10, 40, 30)
    assert image[:20, 30:].any()
    assert not image[20:].any()
    assert not image[:, :30].any()
    draw.panel(image, 80, 80, 10, 10)


def test_text_and_wrapping():
    image = np.zeros((60, 200, 3), np.uint8)
    draw.text(image, "Tenfold", 100, 40, 30, center=True)
    assert image[:, 100:].any()
    assert image[:, :100].any()
    assert draw.wrap("one two three", 20, 10_000) == ["one two three"]
    assert draw.wrap("one two three", 20, 1) == ["one", "two", "three"]


def test_frame_rate():
    meter = hud.FpsMeter()
    for number in range(61):
        meter.tick(number / 30)
    assert round(meter.value(2.0)) == 30
    assert meter.value(10.0) == 0.0


@pytest.mark.parametrize(("value", "written"), [(None, "—"), (0, "0"), (10, "10")])
def test_total_is_written_at_the_bottom_centre(monkeypatch, value, written):
    texts: list[str] = []
    real_text = draw.text

    def record(image, string, *args, **style):
        texts.append(string)
        real_text(image, string, *args, **style)

    monkeypatch.setattr(draw, "text", record)
    image = np.zeros((720, 1280, 3), np.uint8)
    hud.total(image, value)
    rows, columns = np.nonzero(image.any(axis=2))
    assert written in texts
    assert rows.min() > 500
    assert 500 < columns.min() < columns.max() < 780


def written(monkeypatch) -> list[tuple[str, int, int]]:
    """Each string drawn, with where it was put."""
    places: list[tuple[str, int, int]] = []

    def note(image, string, x, y, size, **style):
        places.append((string, x, y))

    monkeypatch.setattr(draw, "text", note)
    return places


def left_hand(raised: Fingers) -> HandState:
    observation = HandObservation("Left", 1.0, np.zeros((21, 2)), np.zeros((21, 3)))
    return HandState((TrackedHand(0, "Left", observation, raised),))


@pytest.mark.parametrize("mirrored", [True, False])
def test_each_card_stays_on_its_hands_side_of_the_picture(monkeypatch, mirrored):
    places = written(monkeypatch)
    image = np.zeros((720, 1280, 3), np.uint8)
    state = left_hand((True, True, True, False, False))
    hud.count_screen(image, state, mirrored=mirrored, fps=29.6)
    strings = [string for string, _, _ in places]
    [left] = [x for string, x, _ in places if string == "LEFT"]
    [right] = [x for string, x, _ in places if string == "RIGHT"]
    assert (left < 320) is mirrored
    assert (right > 960) is mirrored

    def in_card(value: str, label: int) -> bool:
        return any(s == value and y < 168 and 0 < x - label < 251 for s, x, y in places)

    assert in_card("3", left)  # the count is in the left hand's card
    assert in_card("—", right)  # and the absent hand has a dash, not 0
    assert {"M menu", "S skeleton", "P photo", "F full screen", "Q quit", "30 FPS"} <= set(strings)


def test_dots_are_filled_for_raised_fingers_only():
    image = np.zeros((720, 1280, 3), np.uint8)
    hud.hand_card(image, "Left", (True, False, True, False, True), at_left=True)
    centres = [tuple(image[118, 70 + 40 * finger]) for finger in range(5)]
    assert [colour == theme.ACCENT for colour in centres] == [True, False, True, False, True]


@pytest.mark.parametrize("size", [(480, 640), (720, 1280)])
def test_overlays_fit_any_picture(size):
    image = np.zeros((*size, 3), np.uint8)
    hud.count_screen(image, left_hand((True, True, True, True, True)), mirrored=True, fps=30)
    hud.help_panel(image)
    hud.report_prompt(image, "10", 9)
    hud.countdown(image, 3)
    assert image.any()
