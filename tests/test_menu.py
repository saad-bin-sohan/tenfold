import numpy as np
import pytest

from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.menu import CARDS, MAC_TIP, Menu
from tenfold.ui import game, theme

SCREENS = (Screen.COUNT, Screen.SHOW_ME, Screen.MATH, Screen.RPS)


@pytest.mark.parametrize(("fingers", "chosen"), list(enumerate(SCREENS, start=1)))
def test_holding_up_fingers_chooses_that_card(showing, fingers, chosen):
    menu = Menu(None)
    requests = [menu.update(showing(fingers), tick / 10) for tick in range(30)]
    assert [request for request in requests if request] == [ModeRequest(chosen)]
    assert requests.index(ModeRequest(chosen)) == 12  # after 1.2 s


def test_number_keys_choose_a_card_and_other_keys_do_not():
    menu = Menu(None)
    assert [menu.key(key, 0.0) for key in "1234"] == [ModeRequest(screen) for screen in SCREENS]
    assert all(menu.key(key, 0.0) is None for key in ("", "0", "5", " ", "x", "12"))


def test_fingers_still_up_as_the_menu_opens_do_not_choose(showing):
    menu = Menu(2)
    assert not any(menu.update(showing(2), tick / 10) for tick in range(50))


@pytest.mark.parametrize("tip", ["", MAC_TIP])
def test_the_menu_names_every_card(showing, screen, tip):
    Menu(None, tip=tip).draw(np.zeros((720, 1280, 3), np.uint8), showing(None), 0.0)
    titles = {title for title, _ in CARDS.values()}
    assert {"Tenfold", "Hold up fingers to choose, or press 1-4", "Q quit", *titles} <= set(screen)
    assert (MAC_TIP in screen) is bool(tip)


def test_only_the_held_card_gets_the_accent_edge(showing):
    menu = Menu(None)
    for tick in range(7):
        menu.update(showing(2), tick / 10)
    canvas = np.zeros((720, 1280, 3), np.uint8)
    menu.draw(canvas, showing(2), 0.6)
    left_edges = [tuple(canvas[425, 62 + 295 * card]) == theme.ACCENT for card in range(4)]
    assert left_edges == [False, True, False, False]


@pytest.mark.parametrize("held", [1, 4])
def test_the_menu_fits_a_narrow_picture(held):
    canvas = np.zeros((480, 640, 3), np.uint8)
    game.menu(canvas, list(CARDS.values()), held, 0.5, MAC_TIP)
    columns = np.nonzero((canvas == theme.ACCENT).all(axis=2))[1]
    assert 0 < columns.min() <= columns.max() < 639
