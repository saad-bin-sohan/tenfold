import json
from pathlib import Path

import numpy as np
import pytest

from tenfold import fingers, thumb
from tenfold.detector import HandObservation
from tenfold.tracking import HandState, Tracker

WIDTH = 1280
FRAME = 1 / 30
FOUR = (2.0, 2.0, 2.0, 2.0)  # how far each tip reaches past its joint: index to pinky
THREE = (2.0, 2.0, 2.0, 0.8)


def hand(
    x: float = 640, label: str = "Right", reach=FOUR, *, straight_thumb: bool = False
) -> HandObservation:
    """A made-up hand with its wrist at (x, 500). The thumb is bent unless asked otherwise."""
    points = np.array([(x - 60 + 8 * i, 300 + 5 * (i % 4)) for i in range(21)], float)
    points[0] = (x, 500)
    points[[5, 17]] = (x - 40, 400), (x + 40, 400)
    xs = (-30, -60, -90, -120) if straight_thumb else (-30, -60, -30, -60)
    points[1:5] = [(x + dx, 480 - 10 * i) for i, dx in enumerate(xs)]
    world = np.zeros((21, 3))
    world[fingers.PIPS] = (0, -0.05, 0)
    world[fingers.TIPS] = [(0, -0.05 * r, 0) for r in reach]
    return HandObservation(label, 0.9, points, world)


@pytest.fixture(autouse=True)
def thumb_says(monkeypatch):
    """Set the network's answer for the made-up hands: folded unless a test changes it."""
    answer = {"p": 0.0}
    monkeypatch.setattr(thumb, "probability", lambda measured: answer["p"])
    return answer


class Clocked:
    """A tracker fed at a steady frame rate on a clock the test controls."""

    def __init__(self, smoothing: str = "balanced", fps: float = 30) -> None:
        self.tracker = Tracker(smoothing)
        self.step = 1 / fps
        self.frames = 0

    @property
    def now(self) -> float:
        return self.frames * self.step

    def see(self, *hands: HandObservation) -> HandState:
        state = self.tracker.update(list(hands), WIDTH, self.now)
        self.frames += 1
        return state

    def hold(self, seconds: float, *hands: HandObservation) -> HandState:
        for _ in range(round(seconds / self.step)):
            state = self.see(*hands)
        return state


def test_a_new_hand_counts_after_100_ms():
    tracker = Tracker()
    assert tracker.update([hand()], WIDTH, 0.0).total is None
    assert tracker.update([hand()], WIDTH, 0.099).total is None
    assert tracker.update([hand()], WIDTH, 0.1).total == 4


def test_a_single_false_detection_is_never_counted():
    tracker = Tracker()
    tracker.update([hand()], WIDTH, 0.0)
    assert all(tracker.update([], WIDTH, t).total is None for t in (0.05, 0.1, 0.2, 0.5))


def test_a_closed_hand_is_zero_and_no_hand_is_none():
    clock = Clocked()
    assert clock.hold(0.2).total is None
    assert clock.hold(0.2, hand(reach=(0.8,) * 4)).total == 0


def test_a_missing_hand_keeps_its_count_for_300_ms():
    tracker = Tracker()
    tracker.update([hand()], WIDTH, 0.0)
    tracker.update([hand()], WIDTH, 0.1)
    assert [tracker.update([], WIDTH, t).total for t in (0.2, 0.4)] == [4, 4]
    assert tracker.update([], WIDTH, 0.401).total is None


def test_a_hand_found_again_in_time_is_the_same_hand():
    clock = Clocked()
    [before] = clock.hold(0.5, hand()).hands
    clock.hold(0.2)
    [after] = clock.see(hand(700)).hands
    assert after.track_id == before.track_id


def test_two_hands_moving_together_do_not_swap():
    clock = Clocked()
    state = clock.hold(0.5, hand(100, "Left"), hand(300, "Right", THREE))
    ids = [h.track_id for h in state.hands]
    # The first hand is now nearer to where the second was (90) than to where it was (110).
    state = clock.see(hand(400, "Right", THREE), hand(210, "Left"))
    assert [h.track_id for h in state.hands] == ids
    assert [h.observation.image_px[0, 0] for h in state.hands] == [210, 400]


@pytest.mark.parametrize(("moved", "same"), [(320, True), (321, False)])
def test_a_wrist_may_move_a_quarter_of_the_picture_between_frames(moved, same):
    clock = Clocked()
    [before] = clock.hold(0.5, hand(300)).hands
    [after] = clock.hold(0.5, hand(300 + moved)).hands
    assert (after.track_id == before.track_id) is same


def test_side_is_the_majority_over_the_last_second():
    clock = Clocked()
    clock.hold(1.2, hand(label="Left"))
    assert clock.hold(0.4, hand(label="Right")).hands[0].side == "Left"
    assert clock.hold(0.2, hand(label="Right")).hands[0].side == "Right"


@pytest.mark.parametrize("label", ["Left", "Right"])
def test_two_hands_with_one_label_are_told_apart_by_position(label):
    state = Clocked().hold(0.5, hand(200, label), hand(900, label))
    # The camera faces the user: their left hand is on the right of the unmirrored picture.
    assert {h.observation.image_px[0, 0]: h.side for h in state.hands} == {
        200: "Right",
        900: "Left",
    }


def test_different_labels_are_believed_even_with_crossed_arms():
    state = Clocked().hold(0.5, hand(200, "Left"), hand(900, "Right"))
    assert [h.side for h in state.hands] == ["Left", "Right"]


def test_total_and_hand_counts_agree():
    state = Clocked().hold(0.5, hand(200, "Left"), hand(900, "Right", THREE))
    assert [h.count for h in state.hands] == [4, 3]
    assert state.total == 7


def test_only_two_hands_count_and_those_in_view_come_first():
    clock = Clocked()
    clock.hold(0.5, hand(100), hand(500))
    state = clock.hold(0.2, hand(900, reach=THREE), hand(1250, reach=THREE))
    assert [h.observation.image_px[0, 0] for h in state.hands] == [900, 1250]
    assert state.total == 6


def test_reset_forgets_every_hand():
    clock = Clocked()
    clock.hold(0.5, hand())
    clock.tracker.reset()
    assert clock.see(hand()).total is None


def index_is_up(clock: Clocked, reach: float) -> bool:
    return clock.see(hand(reach=(reach, 0.8, 0.8, 0.8))).hands[0].raised[1]


def test_a_finger_turns_on_and_off_at_different_points():
    clock = Clocked("off")
    clock.hold(0.2, hand(reach=(1.21, 0.8, 0.8, 0.8)))  # a new hand is judged against 1.20
    readings = [1.19, 1.17, 1.21, 1.23, 1.19]
    assert [index_is_up(clock, r) for r in readings] == [True, False, False, True, True]


def test_the_thumb_turns_on_and_off_at_different_points(thumb_says):
    clock = Clocked("off")
    thumb_says["p"] = 0.55  # a new hand is judged against 0.5
    clock.hold(0.2, hand())
    shown = []
    for thumb_says["p"] in (0.45, 0.39, 0.55, 0.61, 0.45):
        shown.append(clock.see(hand()).hands[0].raised[0])
    assert shown == [True, False, False, True, True]


def test_the_flat_hand_thumb_is_dropped_as_soon_as_the_hand_closes(thumb_says):
    thumb_says["p"] = 0.45  # not enough for the network on its own
    clock = Clocked("off")
    assert clock.hold(0.2, hand(straight_thumb=True)).total == 5
    assert clock.see(hand(reach=THREE, straight_thumb=True)).total == 3


@pytest.mark.parametrize(
    ("smoothing", "frames"), [("off", 1), ("light", 3), ("balanced", 5), ("strong", 10)]
)
def test_more_smoothing_takes_more_agreeing_frames(smoothing, frames):
    clock = Clocked(smoothing)
    clock.hold(1, hand())
    totals = [clock.see(hand(reach=THREE)).total for _ in range(frames)]
    assert totals == [4] * (frames - 1) + [3]


def test_one_odd_reading_does_not_show():
    clock = Clocked()
    clock.hold(1, hand())
    totals = [clock.see(hand(reach=THREE)).total]
    totals += [clock.see(hand()).total for _ in range(10)]
    assert set(totals) == {4}


def test_a_flickering_finger_does_not_flicker_on_screen():
    clock = Clocked()
    clock.hold(1, hand())
    assert {clock.see(hand(reach=FOUR if i % 2 else THREE)).total for i in range(60)} == {4}


@pytest.mark.parametrize("fps", [10, 30, 60])
def test_smoothing_goes_by_time_not_by_frames(fps):
    clock = Clocked(fps=fps)
    clock.hold(1, hand())
    changed_at = clock.now
    while clock.see(hand(reach=THREE)).total == 4:
        pass
    assert 0.1 <= clock.now - clock.step - changed_at <= 0.2 + 1e-9


def test_at_a_low_frame_rate_two_readings_still_have_to_agree():
    clock = Clocked(fps=4)  # readings further apart than the 200 ms being compared
    clock.hold(1, hand())
    assert [clock.see(hand(reach=THREE)).total for _ in range(2)] == [4, 3]


def test_real_hands_held_still_are_shown_as_labelled(monkeypatch):
    monkeypatch.undo()  # the real network
    fixtures = Path(__file__).parent / "fixtures"
    golden = json.loads((fixtures / "golden_hands.json").read_text("utf-8"))
    for case in golden["cases"]:
        seen = HandObservation(
            "Right", 0.9, np.array(case["image_px"], float), np.array(case["world_m"], float)
        )
        state = Clocked().hold(0.5, seen)
        assert state.total == case["count"], case["id"]
        assert list(state.hands[0].raised) == [bool(s) for s in case["expected_fingers"]]
