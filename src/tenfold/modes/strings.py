"""The guitar and the ukulele: one hand picks the chord and the other strums it."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from tenfold import config
from tenfold.audio.engine import Output
from tenfold.audio.sounds import Notes
from tenfold.modes.back import Back
from tenfold.modes.base import ModeRequest, View
from tenfold.music import chords
from tenfold.music.strum import (
    GUITAR_STRINGS,
    UKULELE_STRINGS,
    FistMute,
    Strike,
    Strings,
    Strummer,
    Tip,
)
from tenfold.tracking import HandState, TrackedHand
from tenfold.ui import bodies, hud, panels
from tenfold.ui import strings as art

WRIST = [0]
FINGERTIPS = [4, 8, 12, 16, 20]  # thumb to pinky
CHORD_CARDS = [
    *((chords.BY_FINGERS[n], f"{n} finger{'s' if n > 1 else ''}") for n in range(1, 6)),
    (chords.MUTE, "fist"),
]


@dataclass(frozen=True)
class Instrument:
    name: str  # picks its sound and the look of its body
    title: str
    subtitle: str
    voicings: chords.Voicings
    strings: Strings  # where they are for a right-handed player
    ring_s: float  # how soon a struck string comes to rest on screen
    gain: float = config.STRING_GAIN  # of its hardest strike


STEEL_GUITAR = Instrument(
    "steel",
    "Acoustic guitar",
    "Steel strings • Free play",
    chords.GUITAR,
    GUITAR_STRINGS,
    config.GUITAR_RING_S,
)
NYLON_GUITAR = replace(
    STEEL_GUITAR, name="nylon", subtitle="Nylon strings • Free play", gain=config.NYLON_GAIN
)
UKULELE = Instrument(
    "ukulele",
    "Ukulele",
    "Four strings • Free play",
    chords.UKULELE,
    UKULELE_STRINGS,
    config.UKULELE_RING_S,
)
GUITARS = {guitar.name: guitar for guitar in (STEEL_GUITAR, NYLON_GUITAR)}


def layout_points(hand: TrackedHand, view: View, landmarks: list[int]) -> np.ndarray:
    """Where some of a hand's points are on screen, in the places of the layout."""
    scale = (config.LAYOUT_WIDTH / view.width, config.LAYOUT_HEIGHT / view.height)
    return view.points(hand.observation.image_px[landmarks]) * scale


def fingertips(hand: TrackedHand, view: View) -> list[Tip]:
    """The hand's fingertips. Only raised fingers strike strings: a pointing one plucks."""
    points = layout_points(hand, view, FINGERTIPS)
    return [
        Tip((hand.track_id, finger), x, y, raised)
        for finger, ((x, y), raised) in enumerate(zip(points.tolist(), hand.raised, strict=True))
    ]


class Fretted:
    """A guitar or a ukulele on screen, with its strings under the strumming hand."""

    def __init__(
        self,
        instrument: Instrument,
        *,
        audio: Output,
        bank: Notes,
        view: Callable[[], View],
        back: Back,
        strum_hand: str = config.HANDS[0],
        save_guitar: Callable[[str], None] = lambda name: None,
        save_strum_hand: Callable[[str], None] = lambda hand: None,
    ) -> None:
        self.chord = "C"
        self.instrument = instrument
        self.strum_hand = strum_hand
        self._audio, self._bank, self._view, self._back = audio, bank, view, back
        self._save_guitar, self._save_strum_hand = save_guitar, save_strum_hand
        self._ringing: dict[int, tuple[float, float]] = {}  # string: when struck and how hard
        self._lay_out()
        audio.start()
        self._prepare()

    @property
    def swapped(self) -> bool:
        """The left hand strums, and the instrument is drawn the other way round."""
        return self.strum_hand != config.HANDS[0]

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        if (request := self._back.update(state, now)) is not None:
            return request
        view = self._view()
        tips: list[Tip] = []
        resting = False  # the strumming hand is a fist on the strings
        for hand in state.hands:
            if hand.side != self.strum_hand:
                self._pick(chords.BY_FINGERS[hand.count])
                continue
            tips += fingertips(hand, view)
            if hand.count == 0:
                x, y = layout_points(hand, view, WRIST)[0]
                resting |= self.strings.near(x, y, config.FIST_MUTE_MARGIN)
        if self._fist.update(resting, now):
            self._silence()
        for strike in self._strummer.update(tips, now):
            self._sound(strike, now)
        return None

    def key(self, key: str, now: float) -> ModeRequest | None:
        if key == "l":
            self.strum_hand = next(hand for hand in config.HANDS if hand != self.strum_hand)
            self._lay_out()
            self._save_strum_hand(self.strum_hand)
        elif key == "g" and self.instrument.name in GUITARS:
            name = next(name for name in GUITARS if name != self.instrument.name)
            self.instrument = GUITARS[name]
            self._prepare()
            self._save_guitar(name)
        return None

    def _lay_out(self) -> None:
        """Put the strings where the strumming hand expects them, and start watching it afresh."""
        strings = self.instrument.strings
        self.strings = strings.mirrored() if self.swapped else strings
        self._strummer = Strummer(self.strings)
        self._fist = FistMute()

    def _prepare(self) -> None:
        # The chords in the order of their fingers, so that C is ready first.
        voicings = [self.instrument.voicings[chord] for chord in chords.BY_FINGERS[1:]]
        self._bank.prepare(
            self.instrument.name,
            [
                (note, chords.twin(voicing, string))
                for voicing in voicings
                for string, note in enumerate(voicing)
                if note is not None
            ],
        )

    def _pick(self, chord: str) -> None:
        if chord == chords.MUTE and self.chord != chords.MUTE:
            self._silence()
        self.chord = chord

    def _silence(self) -> None:
        for string in range(len(self.strings.ys)):
            self._audio.damp(("string", string), fade=config.MUTE_FADE_S)
        self._ringing.clear()

    def _sound(self, strike: Strike, now: float) -> None:
        if self.chord == chords.MUTE:
            return
        group = ("string", strike.string)  # struck again, a string drops its old note
        voicing = self.instrument.voicings[self.chord]
        if (note := voicing[strike.string]) is None:
            # This chord leaves the string out, so a note from the last chord stops here.
            self._audio.damp(group, fade=config.MUTE_FADE_S)
            self._ringing.pop(strike.string, None)
            return
        sound = self._bank.note(self.instrument.name, note, chords.twin(voicing, strike.string))
        gain = self.instrument.gain * strike.loudness
        self._audio.play(sound, gain, delay=strike.delay, group=group)
        self._ringing[strike.string] = (now + strike.delay, strike.loudness)

    def swings(self, now: float) -> list[float]:
        """How far each string swings now, in layout pixels."""
        swings = [0.0] * len(self.strings.ys)
        for string, (since, loudness) in list(self._ringing.items()):
            age = now - since
            if age < 0:
                continue
            swing = config.VIBRATION_PX * loudness * math.exp(-age / self.instrument.ring_s)
            if swing < 0.5:
                del self._ringing[string]
            else:
                swings[string] = swing
        return swings

    def draw_under(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        """The instrument itself, behind the hands that play it."""
        bodies.draw(canvas, self.instrument.name, mirrored=self.swapped)
        art.strings(canvas, self.strings, self.swings(now), now)

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        panels.title_card(canvas, self.instrument.title, self.instrument.subtitle)
        panels.chord_cards(canvas, CHORD_CARDS, self.chord)
        panels.hand_hints(canvas, strum_hand=self.strum_hand, mirrored=self._view().mirrored)
        if not self._audio.working:
            panels.notice(canvas, "No sound output")
        self._back.draw(canvas)
        kind = ("G steel/nylon",) if self.instrument.name in GUITARS else ()
        keys = ("M menu", "Esc back", *kind, "L swap hands", "- = volume", "H help")
        hud.key_hints(canvas, (*keys, "S hide camera"))
