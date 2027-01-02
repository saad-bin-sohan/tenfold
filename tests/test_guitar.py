"""The Guitar screen, with made-up hands and a stand-in for the sound."""

import numpy as np
import pytest
from conftest import FakeAudio, FakeBank

from tenfold import config
from tenfold.detector import HandObservation
from tenfold.modes.back import Back
from tenfold.modes.base import ModeRequest, Screen, View
from tenfold.modes.strings import Guitar, fingertips
from tenfold.music import chords
from tenfold.tracking import HandState, TrackedHand
from tenfold.ui import theme

VIEW = View(1280, 720, mirrored=True)
UP = ModeRequest(Screen.MUSIC)


def hand(side: str, fingers: str, x: float = 600, y: float = 100, *, view=VIEW) -> TrackedHand:
    """A hand with every landmark at one place on screen. `fingers`: thumb to pinky."""
    seen_at = view.width - x if view.mirrored else x
    points = np.tile((seen_at, y), (21, 1)).astype(float)
    seen = HandObservation(side, 1.0, points, np.zeros((21, 3)))
    thumb, index, middle, ring, pinky = (finger == "1" for finger in fingers)
    raised = (thumb, index, middle, ring, pinky)
    return TrackedHand(0 if side == "Left" else 1, side, seen, raised)


def fist_for(count: int) -> str:
    return ("1" * count).ljust(5, "0")


class Table:
    """The screen under a clock, with its stand-ins."""

    def __init__(self, view: View = VIEW) -> None:
        self.audio, self.bank, self.view = FakeAudio(), FakeBank(), view
        back = Back(UP, lambda: view)
        self.guitar = Guitar(audio=self.audio, bank=self.bank, view=lambda: view, back=back)
        self.now = 10.0

    def see(self, *hands: TrackedHand) -> ModeRequest | None:
        self.now += 1 / 30
        return self.guitar.update(HandState(hands), self.now)

    def strum(self, *, fingers: str = "01000", x: float = 600, up: bool = False) -> None:
        """Bring the right hand across all the strings in one frame."""
        ys = (550, 350) if up else (350, 550)
        self.now += 1.0
        for y in ys:
            self.see(hand("Right", fingers, x, y, view=self.view))

    def notes(self) -> list[int]:
        notes = [int(sound[0]) for sound, *_ in self.audio.played]
        self.audio.played.clear()
        return notes


def test_opening_the_screen_starts_the_sound_and_prepares_c_first():
    table = Table()
    assert table.audio.started
    every = {note for name in chords.BY_FINGERS[1:] for note in chords.GUITAR[name]}
    assert set(table.bank.prepared) == every - {None}
    assert table.bank.prepared[:5] == [48, 52, 55, 60, 64]
    assert table.guitar.chord == "C"


def test_the_left_hand_picks_the_chord_and_keeps_it_when_gone():
    table = Table()
    for count, chord in [(2, "G"), (3, "Am"), (4, "F"), (5, "Dm"), (1, "C"), (0, "mute")]:
        table.see(hand("Left", fist_for(count)))
        assert table.guitar.chord == chord
    table.see(hand("Left", "01100"))
    table.see()
    assert table.guitar.chord == "G"


@pytest.mark.parametrize(("count", "chord"), [(1, "C"), (2, "G"), (3, "Am"), (5, "Dm")])
def test_a_strum_plays_the_strings_of_the_chord_in_order(count, chord):
    table = Table()
    table.see(hand("Left", fist_for(count)))
    table.strum()
    expected = [note for note in chords.GUITAR[chord] if note is not None]
    gains = [gain for _, gain, _, _ in table.audio.played]
    delays = [delay for _, _, delay, _ in table.audio.played]
    strings = [n for _, _, _, (_, n) in table.audio.played]
    assert table.notes() == expected
    assert delays == sorted(delays)
    assert strings == [n for n, note in enumerate(chords.GUITAR[chord]) if note is not None]
    assert all(gain == pytest.approx(config.STRING_GAIN) for gain in gains)  # a fast one


def test_an_upward_strum_plays_the_high_string_first():
    table = Table()
    table.strum(up=True)
    assert table.notes() == [64, 60, 55, 52, 48]


def test_a_chord_that_leaves_strings_out_stops_what_still_rings_on_them():
    table = Table()
    table.see(hand("Left", fist_for(2)))  # G plays all six
    table.strum()
    table.audio.damped.clear()
    table.see(hand("Left", fist_for(5)))  # Dm leaves out the two lowest
    table.strum()
    assert [group for group, _ in table.audio.damped] == [("string", 0), ("string", 1)]
    assert table.guitar.swings(table.now + 0.05)[:2] == [0.0, 0.0]


def test_muting_damps_the_strings_and_keeps_them_silent():
    table = Table()
    table.strum()
    table.notes()
    table.audio.damped.clear()
    table.see(hand("Left", "00000"))
    table.see(hand("Left", "00000"))
    assert table.audio.damped == [(("string", n), config.MUTE_FADE_S) for n in range(6)]
    assert table.guitar.swings(table.now) == [0.0] * 6
    table.strum()
    assert table.notes() == []
    table.see(hand("Left", "01000"))
    table.strum()
    assert table.notes() == [48, 52, 55, 60, 64]


def test_only_the_right_hand_strums_and_only_with_raised_fingers():
    table = Table()
    for y in (350, 550, 350):
        table.see(hand("Left", "11111", y=y))
    assert table.notes() == []
    table.strum(fingers="00000")  # a fist passes through
    assert table.notes() == []
    table.strum(fingers="00001")
    assert table.notes() == [50, 57, 62, 65]  # Dm, as the left hand's five fingers chose


def test_fingertips_are_scaled_from_any_picture_to_the_layout():
    view = View(640, 480, mirrored=True)
    tips = fingertips(hand("Right", "01000", 320, 240, view=view), view)
    assert [(tip.x, tip.y) for tip in tips] == [(640.0, 360.0)] * 5
    assert [tip.plays for tip in tips] == [False, True, False, False, False]
    table = Table(view)
    for y in (350 * 480 / 720, 550 * 480 / 720):
        table.see(hand("Right", "01000", 300, y, view=view))
    assert len(table.notes()) == 5


def test_a_struck_string_swings_and_settles():
    table = Table()
    table.strum()
    at_once = table.guitar.swings(table.now + 0.05)
    assert at_once[0] == 0  # C leaves the top string out
    assert all(0.8 * config.VIBRATION_PX < swing <= config.VIBRATION_PX for swing in at_once[1:])
    later = table.guitar.swings(table.now + 0.65)
    assert later[3] == pytest.approx(at_once[3] / np.e, rel=0.05)
    assert table.guitar.swings(table.now + 5) == [0.0] * 6


def test_the_screen_shows_the_chords_and_which_one_is_picked(screen):
    table = Table()
    table.see(hand("Left", "11100"))
    canvas = np.zeros((720, 1280, 3), np.uint8)
    table.guitar.draw(canvas, HandState(), table.now)
    names = {"C", "G", "Am", "F", "Dm", "mute", "1 finger", "5 fingers", "fist"}
    words = {"Acoustic guitar", "Back", "left hand picks the chord", "right hand strums"}
    assert names | words <= set(screen)
    assert "No sound output" not in screen
    lit = [tuple(canvas[64, 372 + 148 * card]) == theme.ACCENT for card in range(6)]
    assert lit == [False, False, True, False, False, False]


def test_the_screen_says_when_there_is_no_sound(screen):
    table = Table()
    table.audio.working = False
    table.guitar.draw(np.zeros((480, 640, 3), np.uint8), HandState(), table.now)
    assert "No sound output" in screen


def test_back_leads_to_the_music_menu():
    table = Table()
    table.see()
    requests = [table.see(hand("Right", "00000", 1190, 660)) for _ in range(45)]
    assert [request for request in requests if request] == [UP]
