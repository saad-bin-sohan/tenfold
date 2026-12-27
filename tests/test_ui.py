import numpy as np

from tenfold.ui import draw, hud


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
