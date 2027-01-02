"""The Guitar and Ukulele screens, with made-up hands and a stand-in for the sound."""

from functools import partial

import numpy as np
import pytest
from conftest import FakeAudio, FakeBank

from tenfold import config
from tenfold.detector import HandObservation
from tenfold.modes.back import Back
from tenfold.modes.base import Layered, ModeRequest, Screen, View
from tenfold.modes.pickers import GuitarPicker
from tenfold.modes.strings import NYLON_GUITAR, STEEL_GUITAR, UKULELE, Fretted, fingertips
from tenfold.music import chords
from tenfold.music.strum import GUITAR_STRINGS, UKULELE_STRINGS
from tenfold.tracking import HandState, TrackedHand
from tenfold.ui import bodies, theme
from tenfold.ui import strings as art

VIEW = View(1280, 720, mirrored=True)
UP = ModeRequest(Screen.MUSIC)
INSTRUMENTS = [STEEL_GUITAR, NYLON_GUITAR, UKULELE]
TIPS = [4, 8, 12, 16, 20]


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

    def __init__(self, instrument=STEEL_GUITAR, *, view: View = VIEW, strum_hand="Right") -> None:
        self.audio, self.bank, self.view = FakeAudio(), FakeBank(), view
        self.saved: list[str] = []
        self.mode = Fretted(
            instrument,
            audio=self.audio,
            bank=self.bank,
            view=lambda: view,
            back=Back(UP, lambda: view),
            strum_hand=strum_hand,
            save_guitar=self.saved.append,
            save_strum_hand=self.saved.append,
        )
        self.now = 10.0

    def see(self, *hands: TrackedHand) -> ModeRequest | None:
        self.now += 1 / 30
        return self.mode.update(HandState(hands), self.now)

    def strum(
        self, *, fingers: str = "01000", x: float = 600, up: bool = False, side: str = "Right"
    ) -> None:
        """Bring a hand across all the strings in one frame."""
        ys = (551, 349) if up else (350, 550)
        self.now += 1.0
        for y in ys:
            self.see(hand(side, fingers, x, y, view=self.view))

    def notes(self) -> list[int]:
        notes = [int(sound[0]) for sound, *_ in self.audio.played]
        self.audio.played.clear()
        return notes


def every_note(voicings) -> set[int]:
    return {note for name in chords.BY_FINGERS[1:] for note in voicings[name] if note is not None}


@pytest.mark.parametrize("instrument", INSTRUMENTS, ids=lambda kind: kind.name)
def test_opening_a_screen_starts_the_sound_and_prepares_its_notes_with_c_first(instrument):
    table = Table(instrument)
    assert table.audio.started
    prepared = table.bank.prepared[instrument.name]
    assert {midi for midi, _ in prepared} == every_note(instrument.voicings)
    first = [note for note in instrument.voicings["C"] if note is not None]
    assert [midi for midi, _ in prepared[: len(first)]] == first
    assert table.mode.chord == "C"


@pytest.mark.parametrize("instrument", INSTRUMENTS, ids=lambda kind: kind.name)
def test_each_instrument_sounds_as_itself_and_was_prepared_for(instrument):
    table = Table(instrument)
    for count in range(1, 6):
        table.see(hand("Left", fist_for(count)))
        table.strum()
    assert {kind for kind, _, _ in table.bank.asked} == {instrument.name}
    asked = {(midi, twin) for _, midi, twin in table.bank.asked}
    assert asked <= set(table.bank.prepared[instrument.name])  # nothing is rendered mid-strum


def test_the_left_hand_picks_the_chord_and_keeps_it_when_gone():
    table = Table()
    for count, chord in [(2, "G"), (3, "Am"), (4, "F"), (5, "Dm"), (1, "C"), (0, "mute")]:
        table.see(hand("Left", fist_for(count)))
        assert table.mode.chord == chord
    table.see(hand("Left", "01100"))
    table.see()
    assert table.mode.chord == "G"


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


@pytest.mark.parametrize(
    ("instrument", "gain"),
    [(STEEL_GUITAR, config.STRING_GAIN), (NYLON_GUITAR, config.NYLON_GAIN), (UKULELE, 0.5)],
    ids=["steel", "nylon", "ukulele"],
)
def test_a_hard_strike_plays_at_the_instruments_level(instrument, gain):
    table = Table(instrument)
    table.strum()
    assert [played for _, played, _, _ in table.audio.played] == pytest.approx(
        [gain] * len(table.audio.played)
    )


def test_an_upward_strum_plays_the_high_string_first():
    table = Table()
    table.strum(up=True)
    assert table.notes() == [64, 60, 55, 52, 48]


def test_the_ukulele_has_four_strings_with_the_first_one_tuned_high():
    table = Table(UKULELE)
    table.strum()
    assert [group for *_, group in table.audio.played] == [("string", n) for n in range(4)]
    assert table.notes() == [67, 60, 64, 72]  # G4 C4 E4 C5
    table.strum(up=True)
    assert table.notes() == [72, 64, 60, 67]


def test_ukulele_strings_that_share_a_note_get_a_sound_each():
    table = Table(UKULELE)
    table.see(hand("Left", fist_for(2)))  # G: the top string and the third both play G4
    table.strum()
    played = [(midi, twin) for _, midi, twin in table.bank.asked]
    assert played == [(67, 0), (62, 0), (67, 1), (71, 0)]
    assert chords.twin(chords.UKULELE["F"], 3) == 1
    assert all(chords.twin(v, n) == 0 for v in chords.GUITAR.values() for n in range(6) if v[n])


def pointing(x: float, y: float) -> TrackedHand:
    """A right hand with only the index raised, there; the folded tips are on other strings."""
    seen = hand("Right", "01000")
    points = seen.observation.image_px.copy()
    for point, below in zip(TIPS, (-66, 0, 66, 99, 132), strict=True):
        points[point] = (VIEW.width - x, y + below)
    observation = HandObservation("Right", 1.0, points, np.zeros((21, 3)))
    return TrackedHand(seen.track_id, "Right", observation, seen.raised)


def test_a_pointing_hand_plucks_one_string():
    table = Table()
    middle = GUITAR_STRINGS.ys[2]
    table.see(pointing(600, middle - 12))
    table.see(pointing(600, middle + 12))
    assert [group for *_, group in table.audio.played] == [("string", 2)]
    assert table.notes() == [52]
    table.now += 0.2
    table.see(pointing(600, middle + 13))
    table.see(pointing(600, middle - 12))  # and back up, plucking it again
    assert table.notes() == [52]


def test_a_chord_that_leaves_strings_out_stops_what_still_rings_on_them():
    table = Table()
    table.see(hand("Left", fist_for(2)))  # G plays all six
    table.strum()
    table.audio.damped.clear()
    table.see(hand("Left", fist_for(5)))  # Dm leaves out the two lowest
    table.strum()
    assert [group for group, _ in table.audio.damped] == [("string", 0), ("string", 1)]
    assert table.mode.swings(table.now + 0.05)[:2] == [0.0, 0.0]


@pytest.mark.parametrize("instrument", INSTRUMENTS, ids=lambda kind: kind.name)
def test_a_chord_hand_fist_damps_the_strings_and_keeps_them_silent(instrument):
    strings = len(instrument.strings.ys)
    table = Table(instrument)
    table.strum()
    table.notes()
    table.audio.damped.clear()
    table.see(hand("Left", "00000"))
    table.see(hand("Left", "00000"))
    assert table.audio.damped == [(("string", n), config.MUTE_FADE_S) for n in range(strings)]
    assert table.mode.swings(table.now) == [0.0] * strings
    table.strum()
    assert table.notes() == []
    table.see(hand("Left", "01000"))
    table.strum()
    assert table.notes() == [note for note in instrument.voicings["C"] if note is not None]


def hold_fist(table: Table, frames: int, x: float = 600, y: float = 450) -> list[tuple]:
    table.audio.damped.clear()
    for _ in range(frames):
        table.see(hand("Right", "00000", x, y))
    return table.audio.damped


def test_a_strumming_fist_resting_on_the_strings_mutes_them_after_150_ms():
    table = Table()
    table.see()
    table.strum()
    assert hold_fist(table, 5) == []  # 133 ms after the first of these frames
    assert table.mode.swings(table.now + 0.1) != [0.0] * 6
    every = [(("string", n), config.MUTE_FADE_S) for n in range(6)]
    assert hold_fist(table, 1) == every  # 167 ms
    assert table.mode.swings(table.now + 0.1) == [0.0] * 6
    assert hold_fist(table, 30) == []  # once is enough
    table.see(hand("Right", "01000", 600, 450))
    assert hold_fist(table, 6) == every  # a new fist
    assert table.mode.chord == "C"  # the strumming hand picks no chord
    table.notes()
    table.strum()
    assert table.notes() == [48, 52, 55, 60, 64]  # the next strum sounds as usual


@pytest.mark.parametrize(
    ("x", "y", "mutes"),
    [
        (600, 368 - 59, True),
        (600, 368 - 62, False),
        (600, 532 + 59, True),
        (600, 532 + 62, False),
        (1059, 450, True),
        (1062, 450, False),
    ],
)
def test_the_fist_mutes_only_on_or_close_to_the_strings(x, y, mutes):
    assert bool(hold_fist(Table(), 10, x, y)) is mutes


@pytest.mark.parametrize("instrument", [STEEL_GUITAR, UKULELE], ids=lambda kind: kind.name)
def test_l_swaps_the_hands_and_mirrors_the_strings(instrument):
    table = Table(instrument)
    assert table.mode.key("l", table.now) is None
    assert (table.mode.strum_hand, table.saved) == ("Left", ["Left"])
    assert (table.mode.strings.left, table.mode.strings.right) == (280, 1280)
    table.see(hand("Right", fist_for(2)))  # the right hand now picks the chord
    assert table.mode.chord == "G"
    table.strum(side="Left", x=100)  # past the left end of the mirrored strings
    assert table.notes() == []
    table.strum(side="Left", x=1200)
    assert table.notes() == [note for note in instrument.voicings["G"] if note is not None]
    assert len(hold_fist(table, 1)) == len(instrument.strings.ys)  # a right fist now picks "mute"
    assert table.mode.chord == "mute"
    table.mode.key("l", table.now)
    assert (table.mode.strum_hand, table.saved) == ("Right", ["Left", "Right"])
    assert table.mode.strings == instrument.strings


def test_the_saved_strumming_hand_is_used_from_the_start():
    table = Table(strum_hand="Left")
    table.see(hand("Right", fist_for(3)))
    assert table.mode.chord == "Am"
    table.strum(side="Left", x=1200)
    assert len(table.notes()) == 5


def test_g_changes_between_steel_and_nylon_strings(screen):
    table = Table()
    table.mode.key("g", table.now)
    assert (table.mode.instrument, table.saved) == (NYLON_GUITAR, ["nylon"])
    assert "nylon" in table.bank.prepared
    table.strum()
    assert {kind for kind, _, _ in table.bank.asked} == {"nylon"}
    table.mode.draw(np.zeros((720, 1280, 3), np.uint8), HandState(), table.now)
    assert {"Nylon strings • Free play", "G steel/nylon"} <= set(screen)
    table.mode.key("g", table.now)
    assert (table.mode.instrument, table.saved) == (STEEL_GUITAR, ["nylon", "steel"])


def test_the_ukulele_has_no_choice_of_strings(screen):
    table = Table(UKULELE)
    table.mode.key("g", table.now)
    assert (table.mode.instrument, table.saved) == (UKULELE, [])
    table.mode.draw(np.zeros((720, 1280, 3), np.uint8), HandState(), table.now)
    assert "G steel/nylon" not in screen


def test_only_the_strumming_hand_strums_and_only_with_raised_fingers():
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
    table = Table(view=view)
    for y in (350 * 480 / 720, 550 * 480 / 720):
        table.see(hand("Right", "01000", 300, y, view=view))
    assert len(table.notes()) == 5


@pytest.mark.parametrize(("instrument", "ring"), [(STEEL_GUITAR, 0.6), (UKULELE, 0.4)])
def test_a_struck_string_swings_and_settles(instrument, ring):
    table = Table(instrument)
    table.strum()
    strings = len(instrument.strings.ys)
    at_once = table.mode.swings(table.now + 0.05)
    assert all(0.8 * config.VIBRATION_PX < s <= config.VIBRATION_PX for s in at_once[1:])
    later = table.mode.swings(table.now + 0.05 + ring)
    assert later[3] == pytest.approx(at_once[3] / np.e, rel=0.01)
    assert table.mode.swings(table.now + 5) == [0.0] * strings


def drawn(table: Table, size=(720, 1280)) -> np.ndarray:
    """What the screen puts behind the hands, on a black picture."""
    canvas = np.zeros((*size, 3), np.uint8)
    table.mode.draw_under(canvas, HandState(), table.now)
    return canvas


def covered(canvas: np.ndarray, x: int, y: int) -> bool:
    return bool(canvas[y, x].any())


def test_the_instrument_is_drawn_behind_the_hands():
    table = Table()
    assert isinstance(table.mode, Layered)
    canvas = drawn(table)
    wood = tuple(round(part * bodies.OPACITY) for part in bodies.STEEL.wood)
    assert tuple(canvas[300, 900]) == wood  # the body, clear of the strings
    assert covered(canvas, 40, 360)  # the neck
    assert covered(canvas, 985, 345 + 10)  # the bridge
    assert not covered(canvas, 40, 300)
    assert not covered(canvas, 1200, 450)
    hole = tuple(round(part * bodies.OPACITY) for part in bodies.HOLE)
    assert tuple(canvas[450, 760]) == hole


def test_swapping_hands_turns_the_instrument_round():
    table = Table()
    before = drawn(table)
    table.mode.key("l", table.now)
    after = drawn(table)
    assert covered(before, 900, 300)
    assert not covered(after, 900, 300)
    assert covered(after, 1280 - 900, 300)
    assert not covered(before, 1280 - 900, 300)
    assert covered(after, 1240, 360)  # the neck now runs to the right


def test_the_ukulele_has_a_smaller_body():
    guitar, ukulele = drawn(Table()), drawn(Table(UKULELE))
    assert covered(ukulele, 905, 330)
    assert covered(guitar, 905, 280)
    assert not covered(ukulele, 905, 280)
    assert covered(guitar, 550, 450)
    assert not covered(ukulele, 550, 300)


def test_the_three_instruments_look_different():
    seen = {tuple(drawn(Table(kind))[330, 900]) for kind in INSTRUMENTS}
    assert len(seen) == 3


@pytest.mark.parametrize("instrument", INSTRUMENTS, ids=lambda kind: kind.name)
@pytest.mark.parametrize("size", [(720, 1280), (480, 640), (1080, 1920)])
def test_every_screen_draws_on_any_picture(instrument, size):
    table = Table(instrument)
    table.strum()
    canvas = drawn(table, size)
    table.mode.draw(canvas, HandState(), table.now)
    assert canvas.any()


def strings_only(swings: list[float]) -> np.ndarray:
    canvas = np.zeros((720, 1280, 3), np.uint8)
    art.strings(canvas, GUITAR_STRINGS, swings, now=1.0)
    return canvas


def test_a_moving_string_glows_in_its_own_colour_and_a_still_one_does_not():
    mint = round(GUITAR_STRINGS.ys[3])
    below = (mint + 9, 6)  # by the end of the string, where it hardly moves: clear of the line
    still, moving = strings_only([0.0] * 6), strings_only([0, 0, 0, config.VIBRATION_PX, 0, 0])
    assert not still[below].any()
    blue, green, red = (int(part) for part in moving[below])
    assert green > 30
    assert green > blue > 0
    assert green > red
    assert not moving[250, 500].any()


def test_the_glow_stays_in_the_band_of_the_strings():
    moving = strings_only([config.VIBRATION_PX] * 6)
    rows = np.nonzero(moving.any(axis=(1, 2)))[0]
    top, bottom = GUITAR_STRINGS.ys[0], GUITAR_STRINGS.ys[-1]
    assert top - art.GLOW_REACH <= rows.min() < top < bottom < rows.max() <= bottom + art.GLOW_REACH
    narrow = np.zeros((720, 1280, 3), np.uint8)
    art.strings(narrow, UKULELE_STRINGS.mirrored(), [config.VIBRATION_PX] * 4, now=1.0)
    columns = np.nonzero(narrow.any(axis=(0, 2)))[0]
    assert columns.min() >= 280 - art.GLOW_REACH


def test_the_screen_shows_the_chords_and_which_one_is_picked(screen):
    table = Table()
    table.see(hand("Left", "11100"))
    canvas = np.zeros((720, 1280, 3), np.uint8)
    table.mode.draw(canvas, HandState(), table.now)
    names = {"C", "G", "Am", "F", "Dm", "mute", "1 finger", "5 fingers", "fist"}
    words = {"Acoustic guitar", "Back", "left hand picks the chord", "right hand strums"}
    keys = {"M menu", "L swap hands", "- = volume"}
    assert names | words | keys <= set(screen)
    assert "No sound output" not in screen
    lit = [tuple(canvas[64, 372 + 148 * card]) == theme.ACCENT for card in range(6)]
    assert lit == [False, False, True, False, False, False]


@pytest.mark.parametrize(
    ("strum_hand", "mirrored", "chord_words_on_the_left"),
    [("Right", True, True), ("Right", False, False), ("Left", True, False), ("Left", False, True)],
)
def test_the_hints_are_written_where_each_hand_appears(
    monkeypatch, strum_hand, mirrored, chord_words_on_the_left
):
    places: dict[str, int] = {}
    monkeypatch.setattr(
        "tenfold.ui.draw.text",
        lambda image, string, x, *args, **style: places.setdefault(string, x),
    )
    table = Table(view=View(1280, 720, mirrored), strum_hand=strum_hand)
    table.mode.draw(np.zeros((720, 1280, 3), np.uint8), HandState(), table.now)
    chord_hand = "left" if strum_hand == "Right" else "right"
    chord = places[f"{chord_hand} hand picks the chord"]
    strum = places[f"{strum_hand.lower()} hand strums"]
    assert (chord < 640) is chord_words_on_the_left
    assert (strum < 640) is not chord_words_on_the_left


def test_the_screen_says_when_there_is_no_sound(screen):
    table = Table()
    table.audio.working = False
    table.mode.draw(np.zeros((480, 640, 3), np.uint8), HandState(), table.now)
    assert "No sound output" in screen


def test_back_leads_to_the_screen_above():
    table = Table()
    table.see()
    requests = [table.see(hand("Right", "00000", 1190, 660)) for _ in range(45)]
    assert [request for request in requests if request] == [UP]


@pytest.mark.parametrize(("fingers", "strings"), [(1, "steel"), (2, "nylon")])
def test_the_guitar_asks_for_steel_or_nylon_strings(showing, fingers, strings):
    chosen = ModeRequest(Screen.GUITAR, {"strings": strings})
    picker = partial(GuitarPicker, None)
    requests = [picker().key(str(fingers), 0.0)]
    menu = picker()
    requests += [menu.update(showing(fingers), tick / 10) for tick in range(30)]
    assert [request for request in requests if request] == [chosen, chosen]


def test_the_choice_of_strings_names_both(showing, screen):
    GuitarPicker(None).draw(np.zeros((720, 1280, 3), np.uint8), showing(None), 0.0)
    assert {"Guitar", "Steel strings", "Nylon strings", "Esc back"} <= set(screen)
