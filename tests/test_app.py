import itertools
import json
import random
import sys
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import FakeAudio, FakeBank

from tenfold import config, macos, reports, storage
from tenfold.app import App, Window, screen_text
from tenfold.camera import Camera, CameraController, CameraError, Status
from tenfold.detector import HandObservation
from tenfold.modes.base import Screen
from tenfold.modes.math_quiz import EASY, next_question
from tenfold.modes.rps import BEATS, MOVES, Move
from tenfold.ui import hud, theme


class FakeWindow:
    def __init__(self) -> None:
        self.keys: list[int] = []
        self.shown: list[np.ndarray] = []
        self.fullscreen: list[bool] = []
        self.open = True
        self.closed = False

    def show(self, image):
        self.shown.append(image)

    def read_key(self):
        return self.keys.pop(0) if self.keys else -1

    def is_open(self):
        return self.open

    def set_fullscreen(self, on):
        self.fullscreen.append(on)

    def close(self):
        self.closed = True


class FakeDetector:
    """Always finds one open hand, with its wrist at (1000, 500) in the camera frame."""

    def __init__(self) -> None:
        points = np.array([(1000, 500)] + [(900 + 10 * i, 300) for i in range(20)], float)
        world = np.zeros((21, 3))
        world[[6, 10, 14, 18]] = (0, -0.05, 0)  # middle joints
        world[[8, 12, 16, 20]] = (0, -0.10, 0)  # tips, twice as far from the wrist
        self.hand = HandObservation("Left", 0.9, points, world)
        self.times: list[int] = []
        self.closed = False

    def detect(self, frame_bgr, timestamp_ms):
        self.times.append(timestamp_ms)
        return [self.hand]

    def close(self):
        self.closed = True


class Harness:
    def __init__(self, opener, *names: str, **options) -> None:
        found = [Camera(i, name) for i, name in enumerate(names or ("MacBook Air Camera",))]
        self.now = 0.0
        self.opener = opener
        self.window = FakeWindow()
        self.camera = CameraController(lambda: found, opener)
        options.setdefault("start", Screen.COUNT)  # most tests are about counting
        self.app = App(self.camera, self.window, clock=lambda: self.now, **options)
        self.camera.start(self.now)

    def step(self, seconds: float = 0.05) -> bool:
        self.now += seconds
        return self.app.step()

    def press(self, key: str) -> bool:
        self.window.keys.append(ord(key))
        return self.step()

    def live(self, frame: np.ndarray | None = None) -> np.ndarray:
        """Get past opening, deliver one frame and return what is then on screen."""
        self.step(0.5)
        self.opener.sources[-1].push(self.now, frame)
        self.step()
        self.step()
        return self.window.shown[-1]

    def hold(self, frame: np.ndarray | None = None) -> np.ndarray:
        """Like `live`, then enough further frames for a hand to count."""
        self.live(frame)
        for _ in range(3):
            self.opener.sources[-1].push(self.now, None if frame is None else frame.copy())
            self.step()
        return self.window.shown[-1]


def half_white() -> np.ndarray:
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, :640] = 255
    return frame


@pytest.mark.parametrize(("mirror", "bright_column"), [(True, 1200), (False, 80)])
def test_picture_is_mirrored_unless_turned_off(opener, mirror, bright_column):
    shown = Harness(opener, mirror=mirror).live(half_white())
    assert shown[600, bright_column].tolist() == [255, 255, 255]
    assert shown[600, 1280 - bright_column].tolist() == [0, 0, 0]


def test_v_toggles_the_mirror(opener):
    harness = Harness(opener)
    harness.live(half_white())
    harness.press("V")  # upper case works too
    harness.step()
    assert harness.window.shown[-1][600, 80].tolist() == [255, 255, 255]


def test_f_toggles_full_screen(opener):
    harness = Harness(opener)
    harness.press("f")
    harness.press("f")
    assert harness.window.fullscreen == [True, False]


def test_q_quits_and_so_does_closing_the_window(opener):
    assert not Harness(opener).press("q")
    harness = Harness(opener)
    harness.window.open = False
    assert not harness.step()


@pytest.mark.parametrize("minimised", [False, True])
def test_window_is_closed_once_it_was_visible_and_no_longer_is(monkeypatch, minimised):
    class MacFix:
        def is_minimized(self):
            return minimised

    visible = iter([-1, 1, 0])
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: next(visible))
    monkeypatch.setattr(macos, "adjust_window", lambda title: MacFix())
    monkeypatch.setattr(sys, "platform", "darwin")
    window = Window("Tenfold")
    assert window.is_open()  # not reported visible yet
    assert window.is_open()
    assert window.is_open() is minimised


def test_run_opens_the_camera_and_releases_everything_on_quit(opener):
    harness = Harness(opener)
    ticks = itertools.count()
    app = App(harness.camera, harness.window, clock=lambda: next(ticks) / 10)
    harness.window.keys = [-1] * 5 + [ord("q")]
    app.run()
    assert opener.opened == ["MacBook Air Camera"]
    assert opener.sources[0].closed
    assert harness.window.closed


def test_messages_name_the_camera_and_then_go_away(opener):
    harness = Harness(opener)
    with_message = harness.live()
    between_the_cards = (slice(0, 200), slice(400, 880))
    assert with_message[between_the_cards].any()  # "Camera: ..." at the top of a black frame
    harness.step(2.5)
    assert not harness.window.shown[-1][between_the_cards].any()


def test_d_shows_the_debug_overlay(opener):
    harness = Harness(opener)
    harness.live()
    harness.step(2.5)  # the message has gone
    below_left_card = (slice(210, 400), slice(0, 300))
    assert not harness.window.shown[-1][below_left_card].any()
    harness.press("d")
    harness.step()
    assert harness.camera.status is Status.LIVE
    assert harness.window.shown[-1][below_left_card].any()


def test_c_switches_to_the_next_camera(opener):
    harness = Harness(opener, "MacBook Air Camera", "Sam’s iPhone Camera")
    harness.live()
    harness.press("c")
    harness.live()
    assert opener.opened == ["MacBook Air Camera", "Sam’s iPhone Camera"]
    assert harness.camera.status is Status.LIVE


def test_keeps_running_on_the_error_screen(opener):
    opener.errors = [CameraError("MacBook Air Camera: could not open", denied=True)]
    harness = Harness(opener)
    assert harness.step(0.5)
    assert harness.step()
    assert harness.camera.status is Status.FAILED
    assert harness.window.shown[-1].shape == (720, 1280, 3)


def test_looks_for_hands_once_in_each_new_frame(opener):
    detector = FakeDetector()
    harness = Harness(opener, detector=detector)
    harness.live()
    harness.step(0.5)  # redrawn without a new frame
    harness.press("v")
    assert len(detector.times) == 1
    opener.sources[-1].push(harness.now)
    harness.step()
    assert len(detector.times) == 2
    assert detector.times[1] > detector.times[0]


@pytest.mark.parametrize(("mirror", "wrist_x"), [(True, 280), (False, 1000)])
def test_skeleton_is_drawn_where_the_hand_appears(opener, mirror, wrist_x):
    shown = Harness(opener, detector=FakeDetector(), mirror=mirror).hold()
    assert tuple(shown[500, wrist_x]) == theme.TEXT
    assert tuple(shown[500, 1280 - wrist_x]) == (0, 0, 0)


def test_s_hides_the_camera_picture_but_not_the_skeleton(opener):
    harness = Harness(opener, detector=FakeDetector(), mirror=False)
    harness.hold(half_white())
    harness.press("s")
    harness.step()
    shown = harness.window.shown[-1]
    assert tuple(shown[600, 80]) == theme.BACKGROUND  # was white
    assert tuple(shown[500, 1000]) == theme.TEXT
    harness.press("s")
    harness.step()
    assert harness.window.shown[-1][600, 80].tolist() == [255, 255, 255]


def test_debug_overlay_shows_how_long_detection_takes(opener, monkeypatch):
    panels: list[list[str]] = []
    monkeypatch.setattr(hud, "debug_panel", lambda image, lines, **where: panels.append(lines))
    harness = Harness(opener, detector=FakeDetector(), debug=True)
    harness.live()
    assert any(line.startswith("inference ") and line.endswith(" ms") for line in panels[-1])


def test_total_is_a_dash_until_a_hand_has_been_seen_for_a_moment(opener, monkeypatch):
    totals: list[int | None] = []
    monkeypatch.setattr(hud, "total", lambda image, value: totals.append(value))
    harness = Harness(opener, detector=FakeDetector())
    harness.live()
    assert totals[-1] is None
    harness.hold()
    assert totals[-1] == 5


def test_no_total_without_a_camera_picture(opener, monkeypatch):
    totals: list[int | None] = []
    monkeypatch.setattr(hud, "total", lambda image, value: totals.append(value))
    Harness(opener).step()
    assert totals == []


def test_bracket_keys_change_the_smoothing(opener, monkeypatch):
    messages: list[str] = []
    monkeypatch.setattr(hud, "message", lambda image, string, **style: messages.append(string))
    harness = Harness(opener)
    harness.live()
    for key in "]][[[[":
        harness.press(key)
        harness.step()
    levels = [m.removeprefix("Smoothing: ") for m in messages if m.startswith("Smoothing")]
    assert list(dict.fromkeys(levels)) == ["strong", "balanced", "light", "off"]
    assert levels[-1] == "off"  # stays at the last level


@pytest.mark.parametrize(
    ("status", "platform", "expected"),
    [
        (Status.WAITING, "darwin", "Allow camera access, then wait"),
        (Status.STOPPED, "darwin", "Camera stopped. Press C to try another"),
        (Status.FAILED, "darwin", "Privacy & Security › Camera"),
        (Status.FAILED, "win32", "let desktop apps use it"),
    ],
)
def test_screen_text(status, platform, expected):
    title, lines, hint = screen_text(status, "Webcam", "the reason", platform)
    assert expected in " ".join([title, *lines])
    assert "quit" in hint


def record(monkeypatch, name: str) -> list:
    """Replace a drawing function in `hud` and collect what it was asked to draw."""
    calls: list = []
    monkeypatch.setattr(hud, name, lambda image, *args, **style: calls.append(args))
    return calls


def saved_picture(path) -> np.ndarray:
    picture = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert picture is not None
    return picture


def test_debug_overlay_lists_each_finger_and_names_the_hand(opener, monkeypatch):
    panels: list[list[str]] = []
    monkeypatch.setattr(hud, "debug_panel", lambda image, lines, **where: panels.append(lines))
    harness = Harness(opener, detector=FakeDetector(), debug=True)
    harness.hold()
    assert panels[-1][-1].startswith("Left  T ")
    assert "I 2.00  M 2.00  R 2.00  P 2.00" in panels[-1][-1]
    assert "smoothing balanced" in panels[-1]


@pytest.mark.parametrize("closing_key", ["h", chr(27)])
def test_h_shows_the_key_list_until_pressed_again(opener, monkeypatch, closing_key):
    shown = record(monkeypatch, "help_panel")
    harness = Harness(opener)
    harness.live()
    harness.press("h")
    harness.step()
    assert shown
    harness.press(closing_key)
    shown.clear()
    harness.step(0.5)
    assert not shown


def test_p_saves_the_view_without_passing_messages(opener, monkeypatch, tmp_path):
    messages = []
    real_message = hud.message

    def note(image, string, **style):
        messages.append(string)
        real_message(image, string)

    monkeypatch.setattr(hud, "message", note)
    harness = Harness(opener, photo_folder=tmp_path / "photos")
    shown = harness.live(half_white())
    assert shown[30, 800].tolist() != [255, 255, 255]  # "Camera: ..." is on screen
    harness.press("p")
    harness.step()
    [path] = (tmp_path / "photos").glob("tenfold-*.png")
    picture = saved_picture(path)
    assert picture.shape == (720, 1280, 3)
    assert picture[30, 800].tolist() == [255, 255, 255]  # and is not in the photo
    assert messages[-1] == "Saved"


def test_p_says_so_when_the_photo_cannot_be_saved(opener, monkeypatch, tmp_path):
    messages = record(monkeypatch, "message")
    (tmp_path / "taken").write_text("a file where the folder should be")
    harness = Harness(opener, photo_folder=tmp_path / "taken")
    harness.live()
    harness.press("p")
    harness.step()
    assert messages[-1] == ("Couldn't save the photo",)


def reporting(opener, tmp_path, **options) -> tuple[Harness, FakeDetector]:
    detector = FakeDetector()
    harness = Harness(opener, detector=detector, report_folder=tmp_path / "reports", **options)
    harness.hold()
    return harness, detector


def type_keys(harness: Harness, keys: str) -> None:
    for key in keys:
        harness.press(key)


def saved_reports(tmp_path) -> list[dict]:
    return [json.loads(p.read_text("utf-8")) for p in (tmp_path / "reports").glob("*.json")]


def test_r_holds_the_picture_and_saves_the_typed_total(opener, monkeypatch, tmp_path):
    asked = record(monkeypatch, "report_panel")
    harness, detector = reporting(opener, tmp_path)
    harness.press("r")
    looked = len(detector.times)
    opener.sources[-1].push(harness.now)
    harness.step(0.5)
    assert len(detector.times) == looked  # new frames are ignored while typing
    assert asked[-1] == ("", 5)
    type_keys(harness, "7\b4\r")  # type 7, delete it, type 4, Enter
    [report] = saved_reports(tmp_path)
    assert (report["expected_total"], report["shown_total"]) == (4, 5)
    assert report["frame_size"] == [1280, 720]
    assert report["smoothing"] == "balanced"
    assert reports.raw_total(report) == 5
    [hand] = report["hands"]
    assert (hand["side"], hand["handedness_score"]) == ("Left", 0.9)
    assert (len(hand["image_px"]), len(hand["world_m"]), len(hand["features"])) == (21, 21, 9)
    assert hand["raw"] == hand["stable"] == [True] * 5
    opener.sources[-1].push(harness.now)
    harness.step()
    assert len(detector.times) == looked + 1  # live again


def test_typed_totals_stop_at_ten_and_need_a_digit(opener, monkeypatch, tmp_path):
    asked = record(monkeypatch, "report_panel")
    harness, _ = reporting(opener, tmp_path)
    type_keys(harness, "r\r")  # Enter with nothing typed
    harness.step()
    assert asked[-1] == ("", 5)
    type_keys(harness, "105")  # 105 is too many, so the 5 is ignored
    harness.step()
    assert asked[-1] == ("10", 5)
    assert not saved_reports(tmp_path)


def test_other_keys_wait_while_typing_and_esc_cancels(opener, monkeypatch, tmp_path):
    messages = record(monkeypatch, "message")
    harness, _ = reporting(opener, tmp_path)
    type_keys(harness, "rvfs3\x1b")
    harness.step()
    assert harness.app.mirror
    assert not harness.window.fullscreen
    assert not harness.app.skeleton_only
    assert messages[-1] == ("Report cancelled",)
    assert not saved_reports(tmp_path)
    assert harness.press("r")
    assert not harness.press("q")  # quitting always works


def test_r_again_takes_the_report_after_a_pause(opener, monkeypatch, tmp_path):
    counting_down = record(monkeypatch, "countdown")
    asked = record(monkeypatch, "report_panel")
    harness, detector = reporting(opener, tmp_path)
    type_keys(harness, "rr")
    started = harness.now
    looked = len(detector.times)
    asked.clear()
    for _ in range(40):  # four seconds of live picture
        opener.sources[-1].push(harness.now)
        harness.step(0.1)
        if asked:
            break
    assert len(detector.times) > looked + 20
    assert 2.5 < harness.now - started < 3.5
    assert (counting_down[0], counting_down[-1]) == ((3,), (1,))
    type_keys(harness, "5\r")
    assert saved_reports(tmp_path)[0]["expected_total"] == 5


def test_esc_stops_the_countdown(opener, monkeypatch, tmp_path):
    asked = record(monkeypatch, "report_panel")
    harness, _ = reporting(opener, tmp_path)
    type_keys(harness, "rr\x1b")
    asked.clear()
    opener.sources[-1].push(harness.now)
    harness.step(4.0)
    assert not asked


def test_no_report_without_a_hand(opener, monkeypatch, tmp_path):
    messages = record(monkeypatch, "message")
    asked = record(monkeypatch, "report_panel")
    harness = Harness(opener, report_folder=tmp_path / "reports")
    harness.live()
    harness.press("r")
    harness.step()
    assert messages[-1] == ("No hand to report",)
    assert not asked


def test_settings_are_saved_as_they_change(opener, tmp_path):
    file = tmp_path / "settings.json"
    harness = Harness(opener, "MacBook Air Camera", "Desk Camera", settings_file=file)
    harness.live()
    assert not file.exists()  # picking a camera by itself is not a choice to remember
    type_keys(harness, "v]c")
    harness.live()
    saved = storage.load_settings(file)
    assert (saved.mirror, saved.smoothing, saved.camera) == (False, "strong", "Desk Camera")


def test_saved_smoothing_is_used(opener, monkeypatch):
    messages = record(monkeypatch, "message")
    harness = Harness(opener, settings=storage.Settings(smoothing="off"))
    harness.live()
    harness.press("]")
    harness.step()
    assert messages[-1] == ("Smoothing: light",)


def test_a_video_is_not_remembered_as_the_camera(opener, tmp_path):
    file = tmp_path / "settings.json"
    harness = Harness(opener, "a.mp4", "b.mp4", settings_file=file, remember_camera=False)
    harness.live()
    harness.press("c")
    harness.live()
    assert opener.opened == ["a.mp4", "b.mp4"]
    assert not file.exists()


GOLDEN = Path(__file__).parent / "fixtures" / "golden_hands.json"


class Poses:
    """Finds hands holding up `total` fingers, or one with exactly the `fingers` given, made from
    real landmarks.
    """

    def __init__(self) -> None:
        cases = json.loads(GOLDEN.read_text("utf-8"))["cases"]
        self.by_count = {sum(case["expected_fingers"]): case for case in cases}
        self.by_fingers = {tuple(case["expected_fingers"]): case for case in cases}
        self.total: int | None = None
        self.fingers: tuple[int, ...] | None = None  # thumb to pinky; overrides `total`

    def detect(self, frame_bgr, timestamp_ms):
        if self.fingers is not None:
            return [self._hand(self.by_fingers[self.fingers], "Left", 900)]
        if self.total is None:
            return []
        counts = [self.total] if self.total <= 5 else [5, self.total - 5]
        # The camera faces the user, so their left hand is on the picture's right.
        places = (("Left", 900), ("Right", 300))
        cases = [self.by_count[count] for count in counts]
        return [self._hand(case, *place) for case, place in zip(cases, places, strict=False)]

    def _hand(self, case: dict, side: str, wrist_x: int) -> HandObservation:
        points = np.array(case["image_px"], float)
        points += np.array((wrist_x, 500.0)) - points[0]
        return HandObservation(side, 0.9, points, np.array(case["world_m"], float))

    def close(self):
        pass


def play(harness: Harness, seconds: float) -> None:
    """Let the app run with a new picture ten times a second."""
    for _ in range(round(seconds * 10)):
        harness.opener.sources[-1].push(harness.now)
        harness.step(0.1)


def look(harness: Harness, screen: list[str]) -> set[str]:
    """What is written on screen now."""
    screen.clear()
    harness.step(0.3)
    return set(screen)


def hold_up(
    harness: Harness,
    player: Poses,
    screen: list[str],
    total: int | None,
    until: str,
    *,
    ending: bool = False,
) -> str:
    """Hold up `total` until something on screen starts (or ends) with `until`, and return it."""
    player.total = total
    for _ in range(150):
        screen.clear()
        play(harness, 0.1)
        for string in screen:
            if string.endswith(until) if ending else string.startswith(until):
                return string
    pytest.fail(f"never saw {until!r}")


def test_the_app_opens_on_the_menu(opener, screen):
    harness = Harness(opener)
    harness.app = App(harness.camera, harness.window, clock=lambda: harness.now)
    harness.live()
    assert {"Tenfold", "Count", "Games", "Music"} <= look(harness, screen)


def test_keys_move_between_the_screens(opener, screen):
    harness = Harness(opener, start=Screen.MENU, bank=FakeBank())
    harness.live()

    def after(key: str) -> set[str]:
        harness.opener.sources[-1].push(harness.now)  # or the camera counts as stopped
        harness.press(key)
        return look(harness, screen)

    assert {"TOTAL", "LEFT", "RIGHT", "M menu"} <= after("1")
    assert "Tenfold" in after("m")
    assert {"Games", "Show me", "Math", "Rock Paper Scissors", "Back"} <= after("2")
    assert "Get ready" in after("1")
    assert "Match the number" in after(chr(27))  # Esc goes up one level
    assert {"Math", "Easy", "Hard"} <= after("2")
    assert "Get ready" in after("1")
    assert {"Easy", "Hard"} <= after(chr(27))
    assert "Match the number" in after(chr(27))
    assert {"FIRST TO 3", "Get ready", "YOU", "COMPUTER", "M menu"} <= after("3")
    assert "Tenfold" in after("m")  # M goes all the way
    assert {"Music", "Guitar", "Air drums", "Songs", "Back"} <= after("3")
    assert {"Guitar", "Steel strings", "Nylon strings", "Back"} <= after("1")
    assert {"Acoustic guitar", "Nylon strings • Free play", "right hand strums"} <= after("2")
    assert "Steel strings" in after(chr(27))  # back to the choice of strings
    assert {"Guitar", "Ukulele"} <= after(chr(27))
    assert {"Ukulele", "Four strings • Free play", "mute", "Back"} <= after("2")
    assert "Play with your hands" not in screen
    assert {"Guitar", "Ukulele"} <= after(chr(27))
    assert "Play with your hands" in after(chr(27))  # the start menu
    assert "Play with your hands" in after(chr(27))  # which is the top


@pytest.mark.parametrize(
    ("key", "name"), [("3", "Finger piano"), ("4", "Air drums"), ("5", "Songs")]
)
def test_instruments_still_to_come_say_so(opener, screen, key, name):
    harness = Harness(opener, start=Screen.MUSIC)
    harness.live()
    harness.press(key)
    assert {f"{name} is coming soon", "Strum chords"} <= look(harness, screen)


def test_esc_closes_the_key_list_before_it_leaves_the_screen(opener, screen):
    harness = Harness(opener)  # Count mode
    harness.live()
    harness.press("h")
    harness.press(chr(27))
    assert "TOTAL" in look(harness, screen)
    harness.press(chr(27))
    assert "Tenfold" in look(harness, screen)


def test_a_screens_own_keys_wait_for_a_picture(opener, screen):
    harness = Harness(opener, start=Screen.MENU)
    harness.press("2")  # the camera is still opening
    harness.live()
    assert "Tenfold" in look(harness, screen)


def test_r_does_nothing_outside_count_mode(opener, monkeypatch, tmp_path):
    asked = record(monkeypatch, "report_panel")
    harness = Harness(opener, detector=FakeDetector(), start=Screen.MENU, report_folder=tmp_path)
    harness.hold()
    harness.press("r")
    harness.step()
    assert not asked


def test_leaving_count_mode_drops_a_report_that_is_counting_down(opener, monkeypatch, tmp_path):
    asked = record(monkeypatch, "report_panel")
    harness, _ = reporting(opener, tmp_path)
    type_keys(harness, "rr")  # ask, then take it again after a countdown
    asked.clear()
    harness.press("m")
    harness.step(5.0)
    assert not asked


def test_nothing_is_chosen_behind_the_key_list(opener, screen):
    player = Poses()
    harness = Harness(opener, detector=player, start=Screen.MENU)
    harness.live()
    player.total = 2
    harness.press("h")
    play(harness, 4.0)
    assert "Match the number" not in screen
    harness.press("h")
    play(harness, 2.0)
    assert "Match the number" in screen


def test_a_whole_game_through_the_app_and_the_best_score_is_kept(opener, screen, tmp_path):
    player = Poses()
    file = tmp_path / "settings.json"
    harness = Harness(
        opener, detector=player, start=Screen.MENU, settings_file=file, rng=random.Random(7)
    )
    harness.live()
    held = partial(hold_up, harness, player, screen)

    held(2, "Match the number")  # two fingers choose Games on the menu
    held(1, "Get ready")  # and one finger chooses "Show me"
    for number in range(1, 11):
        asked = held(None, "Show me ")
        assert f"ROUND {number} / 10" in screen
        held(int(asked.removeprefix("Show me ")), "+")
    held(None, "FINAL SCORE")
    assert "10 / 10" in screen
    held(2, "Tenfold")  # and two fingers go back to the menu
    best = storage.load_settings(file).best_scores["show_me"]
    assert best > 1500

    restarted = Harness(opener, start=Screen.MENU, settings=storage.load_settings(file))
    restarted.live()
    restarted.press("2")
    restarted.press("1")
    assert str(best) in look(restarted, screen)


def solve(sum_shown: str) -> int:
    """The answer to a sum as the screen writes it, like "4 + 3 = ?"."""
    first, *rest = sum_shown.removesuffix(" = ?").split()
    result = int(first)
    for sign, number in zip(rest[::2], rest[1::2], strict=True):
        result += int(number) if sign == "+" else -int(number)
    return result


def easy_answers(seed: int) -> list[int]:
    """The answers an Easy game asks for, when the hands are down between questions."""
    rng = random.Random(seed)
    answers: list[int] = []
    for _ in range(10):
        last = answers[-1] if answers else None
        answers.append(next_question(rng, EASY, (last, None)).answer)
    return answers


def test_a_whole_math_game_through_the_app_with_a_fist_for_zero(opener, screen, tmp_path):
    seed = next(seed for seed in range(100) if 0 in easy_answers(seed))
    player = Poses()
    file = tmp_path / "settings.json"
    harness = Harness(
        opener, detector=player, start=Screen.MENU, settings_file=file, rng=random.Random(seed)
    )
    harness.live()
    held = partial(hold_up, harness, player, screen)

    held(2, "Match the number")  # two fingers choose Games on the menu
    player.total = None  # the same fingers choose again only after a change
    play(harness, 0.5)
    held(2, "Three numbers")  # two fingers choose Math, which asks for a level
    held(1, "Get ready")  # and one finger chooses Easy
    answers = []
    for number in range(1, 11):
        sum_shown = held(None, " = ?", ending=True)
        assert f"QUESTION {number} / 10" in screen
        answers.append(solve(sum_shown))
        held(answers[-1], "+")
    assert answers == easy_answers(seed)
    assert 0 in answers
    held(None, "FINAL SCORE")
    assert {"10 / 10", "New best!"} <= set(screen)
    held(1, "Get ready")  # one finger plays the same level again
    assert "EASY BEST" in screen

    saved = storage.load_settings(file)
    assert list(saved.best_scores) == ["math_easy"]
    assert saved.best_scores["math_easy"] > 1500
    restarted = Harness(opener, start=Screen.MENU, settings=saved)
    restarted.live()
    for key in "221":
        restarted.press(key)
    assert {"EASY BEST", str(saved.best_scores["math_easy"])} <= look(restarted, screen)
    restarted.press("m")
    for key in "222":
        restarted.press(key)
    assert {"HARD BEST", "0"} <= look(restarted, screen)  # each level has its own


THROWS = {Move.ROCK: (0, 0, 0, 0, 0), Move.PAPER: (1, 1, 1, 1, 1), Move.SCISSORS: (0, 1, 1, 0, 0)}


def test_two_matches_of_rock_paper_scissors_through_the_app_keep_the_tally(
    opener, screen, tmp_path
):
    player = Poses()
    file = tmp_path / "settings.json"
    harness = Harness(
        opener, detector=player, start=Screen.MENU, settings_file=file, rng=random.Random(11)
    )
    harness.live()
    held = partial(hold_up, harness, player, screen)
    computer = random.Random(11)  # foretells the app's computer, to choose how each round ends

    def throw(*, win: bool) -> None:
        theirs = computer.choice(MOVES)
        winner = next(move for move in MOVES if BEATS[move] is theirs)
        for _ in range(80):  # the next countdown starts by itself while a hand is there
            screen.clear()
            play(harness, 0.1)
            if "3" in screen:
                break
        else:
            pytest.fail("no countdown")
        player.fingers = THROWS[winner if win else BEATS[theirs]]
        result = "You win!" if win else "Computer wins"
        for _ in range(60):
            screen.clear()
            play(harness, 0.1)
            if result in screen:
                return
        pytest.fail(f"never saw {result!r}")

    held(2, "Match the number")  # two fingers choose Games on the menu
    held(3, "FIRST TO 3")  # and three choose Rock Paper Scissors
    for _ in range(3):
        throw(win=True)
    assert storage.load_settings(file).rps_tally == {"wins": 1, "losses": 0}
    player.fingers = None
    held(None, "YOU WIN!")
    held(1, "Get ready")  # one finger plays again
    for _ in range(3):
        throw(win=False)
    player.fingers = None
    held(None, "COMPUTER WINS")
    assert {"0 \u2013 3", "Matches won", "Matches lost"} <= set(screen)
    held(2, "Tenfold")  # two fingers go back to the menu
    assert storage.load_settings(file).rps_tally == {"wins": 1, "losses": 1}


class Reaching:
    """Finds a pointing hand with its fingertip at a chosen spot of the mirrored screen, and a
    hand holding up two fingers for the chord, each made from real landmarks.
    """

    def __init__(self) -> None:
        cases = json.loads(GOLDEN.read_text("utf-8"))["cases"]
        self.by_fingers = {tuple(case["expected_fingers"]): case for case in cases}
        self.fingertip: tuple[float, float] | None = None
        self.chord_hand = False

    def _hand(self, fingers, side: str, point: int, spot) -> HandObservation:
        case = self.by_fingers[fingers]
        points = np.array(case["image_px"], float)
        points += np.array((1280 - spot[0], spot[1])) - points[point]  # mirrored on screen
        return HandObservation(side, 0.9, points, np.array(case["world_m"], float))

    def detect(self, frame_bgr, timestamp_ms):
        hands = []
        if self.fingertip is not None:
            hands.append(self._hand((0, 1, 0, 0, 0), "Right", 8, self.fingertip))
        if self.chord_hand:
            hands.append(self._hand((0, 1, 1, 0, 0), "Left", 0, (200, 420)))
        return hands

    def close(self):
        pass


def test_strumming_through_the_app_plays_the_chord_of_the_other_hand(opener):
    player, audio, bank = Reaching(), FakeAudio(), FakeBank()
    harness = Harness(opener, detector=player, start=Screen.MENU, audio=audio, bank=bank)
    harness.live()
    harness.press("3")
    harness.press("1")
    harness.press("1")  # steel strings
    assert audio.started

    player.chord_hand = True
    player.fingertip = (700, 330)  # above the strings
    play(harness, 0.5)
    for y in range(360, 571, 30):  # the fingertip comes down across them
        player.fingertip = (700, y)
        play(harness, 0.1)

    assert [int(sound[0]) for sound, *_ in audio.played] == [43, 47, 50, 55, 59, 67]  # G
    assert [group for *_, group in audio.played] == [("string", n) for n in range(6)]
    # 300 layout pixels a second, and STRING_GAIN of the loudness that makes
    assert audio.played[0][1] == pytest.approx(config.STRING_GAIN * (0.3 + 300 / 2500))


def test_holding_a_fingertip_on_back_goes_up_one_level_at_a_time(opener, screen):
    player = Reaching()
    harness = Harness(opener, detector=player, start=Screen.UKULELE, bank=FakeBank())
    harness.live()
    player.fingertip = (1190, 660)
    play(harness, 1.0)
    assert "Strum chords" not in screen
    play(harness, 0.7)
    assert "Strum chords" in screen  # the Music menu
    screen.clear()
    play(harness, 2.0)
    assert "Play with your hands" not in screen  # still there: the hand has not left Back
    player.fingertip = (640, 100)
    play(harness, 0.5)
    player.fingertip = (1190, 660)
    play(harness, 2.0)
    assert "Play with your hands" in screen


def test_the_debug_overlay_shows_the_sound_output(opener, screen):
    harness = Harness(opener, start=Screen.UKULELE, audio=FakeAudio(), bank=FakeBank())
    harness.live()
    harness.press("d")
    assert "sound as the fake tells it" in look(harness, screen)


def test_minus_and_equals_change_the_volume_and_keep_it(opener, screen, tmp_path):
    file = tmp_path / "settings.json"
    audio = FakeAudio()
    harness = Harness(
        opener, audio=audio, settings=storage.Settings(volume=0.9), settings_file=file
    )
    assert audio.volumes == [0.9]  # the saved level is in force from the start
    harness.live()
    harness.press("=")
    assert "Volume 100%" in look(harness, screen)
    harness.press("+")  # there is no louder
    harness.press("-")
    harness.press("_")
    assert audio.volumes == [0.9, 1.0, 1.0, 0.9, 0.8]
    assert "Volume 80%" in look(harness, screen)
    assert storage.load_settings(file).volume == 0.8
    for _ in range(12):
        harness.press("-")
    assert (audio.volumes[-1], storage.load_settings(file).volume) == (0.0, 0.0)


def test_the_strings_and_strumming_hand_are_kept_for_next_time(opener, screen, tmp_path):
    file = tmp_path / "settings.json"
    options = {"start": Screen.MUSIC, "bank": FakeBank(), "settings_file": file}
    harness = Harness(opener, **options)
    harness.live()
    harness.press("1")
    harness.press("1")  # steel strings
    harness.press("g")
    harness.press("l")
    saved = storage.load_settings(file)
    assert (saved.guitar, saved.strum_hand) == ("nylon", "Left")
    harness.press(chr(27))
    harness.press("1")
    assert storage.load_settings(file).guitar == "steel"  # the choice is saved too

    again = Harness(opener, settings=storage.load_settings(file), **options)
    again.live()
    again.press("2")  # the ukulele
    again.opener.sources[-1].push(again.now)
    assert "left hand strums" in look(again, screen)


def test_the_hands_are_drawn_in_front_of_the_instrument(opener):
    # The fake hand's wrist shows at (1000, 500), where the guitar's body is.
    options = {"detector": FakeDetector(), "audio": FakeAudio(), "bank": FakeBank()}
    harness = Harness(opener, start=Screen.MUSIC, mirror=False, **options)
    harness.hold()
    harness.press("1")
    harness.press("1")
    harness.opener.sources[-1].push(harness.now)
    harness.step()
    shown = harness.window.shown[-1]
    assert tuple(shown[500, 1000]) == theme.TEXT  # the wrist, not wood
    assert shown[580, 760].any()  # the body below the hand, on a black picture


def test_the_output_is_closed_on_quit(opener):
    audio = FakeAudio()
    harness = Harness(opener, audio=audio)
    harness.window.keys.append(ord("q"))
    harness.app.run()
    assert audio.closed
