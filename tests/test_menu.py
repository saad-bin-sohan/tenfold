import numpy as np
import pytest

from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.math_quiz import EASY
from tenfold.modes.menu import MAC_TIP, PAGES, Menu, parent, title
from tenfold.ui import game, theme

TREE = {
    Screen.MENU: [Screen.COUNT, Screen.GAMES, Screen.MUSIC],
    Screen.GAMES: [Screen.SHOW_ME, Screen.MATH, Screen.RPS],
    Screen.MUSIC: [Screen.GUITAR, Screen.UKULELE, Screen.PIANO, Screen.DRUMS, Screen.SONGS],
}
CHOICES = [(page, n, screen) for page, cards in TREE.items() for n, screen in enumerate(cards, 1)]


def cards(page: Screen) -> list[tuple[str, str]]:
    return [(card.title, card.subtitle) for card in PAGES[page][1]]


def test_each_screen_knows_the_one_above_it():
    assert parent(ModeRequest(Screen.MENU)) is None
    for page, below in TREE.items():
        for screen in below:
            assert parent(ModeRequest(screen)) == ModeRequest(page)
    quiz = ModeRequest(Screen.MATH, {"level": EASY})
    assert parent(quiz) == ModeRequest(Screen.MATH)  # back to the choice of level
    guitar = ModeRequest(Screen.GUITAR, {"strings": "nylon"})
    assert parent(guitar) == ModeRequest(Screen.GUITAR)  # back to the choice of strings
    assert title(Screen.PIANO) == "Finger piano"


@pytest.mark.parametrize(("page", "fingers", "chosen"), CHOICES)
def test_holding_up_fingers_chooses_that_card(showing, page, fingers, chosen):
    menu = Menu(None, page=page)
    requests = [menu.update(showing(fingers), tick / 10) for tick in range(30)]
    assert [request for request in requests if request] == [ModeRequest(chosen)]
    assert requests.index(ModeRequest(chosen)) == 12  # after 1.2 s


@pytest.mark.parametrize("page", list(TREE))
def test_number_keys_choose_a_card_and_other_keys_do_not(page):
    menu = Menu(None, page=page)
    numbers = "12345"[: len(TREE[page])]
    assert [menu.key(key, 0.0) for key in numbers] == [ModeRequest(s) for s in TREE[page]]
    others = ("", "0", str(len(TREE[page]) + 1), " ", "x", "12")
    assert all(menu.key(key, 0.0) is None for key in others)


def test_fingers_still_up_as_the_menu_opens_do_not_choose(showing):
    menu = Menu(2)
    assert not any(menu.update(showing(2), tick / 10) for tick in range(50))


@pytest.mark.parametrize("page", list(TREE))
@pytest.mark.parametrize("tip", ["", MAC_TIP])
def test_a_menu_names_every_card(showing, screen, page, tip):
    Menu(None, page=page, tip=tip).draw(np.zeros((720, 1280, 3), np.uint8), showing(None), 0.0)
    titles = {name for name, _ in cards(page)}
    ask = f"Hold up fingers to choose, or press 1-{len(TREE[page])}"
    assert {PAGES[page][0], ask, "Q quit", *titles} <= set(screen)
    assert (MAC_TIP in screen) is bool(tip)


def test_only_the_held_card_gets_the_accent_edge(showing):
    menu = Menu(None)
    for tick in range(7):
        menu.update(showing(2), tick / 10)
    canvas = np.zeros((720, 1280, 3), np.uint8)
    menu.draw(canvas, showing(2), 0.6)
    left_edges = [tuple(canvas[425, 210 + 295 * card]) == theme.ACCENT for card in range(3)]
    assert left_edges == [False, True, False]


@pytest.mark.parametrize("page", list(TREE))
@pytest.mark.parametrize("size", [(720, 1280), (480, 640)])
def test_every_menu_fits_wide_and_narrow_pictures(page, size):
    for held in (1, len(TREE[page])):
        canvas = np.zeros((*size, 3), np.uint8)
        game.menu(canvas, cards(page), held, 0.5, MAC_TIP)
        columns = np.nonzero((canvas == theme.ACCENT).all(axis=2))[1]
        assert 0 < columns.min() <= columns.max() < size[1] - 1
