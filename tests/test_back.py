"""The Back button: a fingertip or the wrist held on it goes up a level."""

import numpy as np
import pytest

from tenfold.detector import HandObservation
from tenfold.modes.back import Back
from tenfold.modes.base import ModeRequest, Screen, View
from tenfold.modes.menu import Menu
from tenfold.tracking import HandState, TrackedHand
from tenfold.ui import back as art

UP = ModeRequest(Screen.MENU)
VIEW = View(1280, 720, mirrored=True)
BUTTON = (1190, 660)  # on screen, inside the button
AWAY = (300, 300)


def hands(point: int, spot, *, view=VIEW, fingers="00000") -> HandState:
    """A hand with one landmark at `spot` on screen and the rest far from the button."""
    on_screen = np.tile(AWAY, (21, 1)).astype(float)
    on_screen[point] = spot
    if view.mirrored:
        on_screen[:, 0] = view.width - on_screen[:, 0]
    seen = HandObservation("Right", 0.9, on_screen, np.zeros((21, 3)))
    thumb, index, middle, ring, pinky = (finger == "1" for finger in fingers)
    return HandState((TrackedHand(0, "Right", seen, (thumb, index, middle, ring, pinky)),))


def run(target, states: list[HandState], *, start: float = 0.0) -> list[ModeRequest | None]:
    return [target.update(state, start + tick / 10) for tick, state in enumerate(states)]


def button(view=VIEW) -> Back:
    return Back(UP, lambda: view)


def test_the_button_sits_in_the_bottom_right_corner():
    assert art.area(1280, 720) == (1120, 624, 144, 72)
    left, top, width, height = art.area(640, 480)
    assert left + width < 640
    assert top + height < 480


@pytest.mark.parametrize("point", [0, 8, 12])
def test_the_wrist_or_the_index_or_middle_tip_held_for_1_2_s_goes_up_once(point):
    requests = run(button(), [HandState()] + [hands(point, BUTTON)] * 30)
    assert [request for request in requests if request] == [UP]
    assert requests.index(UP) == 13  # 1.2 s after the first frame on it


@pytest.mark.parametrize("point", [4, 16, 20])
def test_other_fingertips_do_not_press_it(point):
    assert not any(run(button(), [HandState()] + [hands(point, BUTTON)] * 30))


def test_places_are_those_seen_on_screen():
    plain = View(1280, 720, mirrored=False)
    assert any(run(button(plain), [HandState()] + [hands(8, BUTTON, view=plain)] * 20))
    wrong_side = hands(8, (1280 - BUTTON[0], BUTTON[1]))
    assert not any(run(button(), [HandState()] + [wrong_side] * 20))


def test_a_hand_already_on_it_as_the_screen_opens_must_leave_first():
    back = button()
    assert not any(run(back, [hands(8, BUTTON)] * 30))
    assert any(run(back, [hands(8, AWAY)] + [hands(8, BUTTON)] * 20, start=3.0))


def test_leaving_the_button_starts_the_hold_again():
    on, off = hands(8, BUTTON), hands(8, AWAY)
    assert not any(run(button(), [off] + [on] * 10 + [off] + [on] * 10))


def test_on_a_menu_the_fingers_of_a_hand_on_back_choose_no_card():
    menu = Menu(None, page=Screen.GAMES, back=button())
    pointing = hands(8, BUTTON, fingers="01000")  # its one finger would choose card 1
    requests = run(menu, [HandState()] + [pointing] * 30)
    assert [request for request in requests if request] == [UP]


def test_the_ring_fills_while_it_is_held(screen):
    back = button()
    run(back, [HandState()] + [hands(8, BUTTON)] * 7)
    canvas = np.zeros((720, 1280, 3), np.uint8)
    back.draw(canvas)
    assert "Back" in screen
    assert "hold a hand here" not in screen
