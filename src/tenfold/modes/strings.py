"""The guitar: the left hand picks a chord and the right hand strums it."""

import math
from collections.abc import Callable

import numpy as np

from tenfold import config
from tenfold.audio.engine import Output
from tenfold.audio.sounds import Notes
from tenfold.modes.back import Back
from tenfold.modes.base import ModeRequest, View
from tenfold.music import chords
from tenfold.music.strum import GUITAR_STRINGS, Strike, Strummer, Tip
from tenfold.tracking import HandState, TrackedHand
from tenfold.ui import hud, panels
from tenfold.ui import strings as art

FINGERTIPS = [4, 8, 12, 16, 20]  # thumb to pinky
CHORD_CARDS = [
    *((chords.BY_FINGERS[n], f"{n} finger{'s' if n > 1 else ''}") for n in range(1, 6)),
    (chords.MUTE, "fist"),
]
KEY_HINTS = ("M menu", "Esc back", "H help", "S hide camera")


def fingertips(hand: TrackedHand, view: View) -> list[Tip]:
    """The hand's fingertips in the places of the layout. Only raised fingers strike strings."""
    scale = (config.LAYOUT_WIDTH / view.width, config.LAYOUT_HEIGHT / view.height)
    points = view.points(hand.observation.image_px[FINGERTIPS]) * scale
    return [
        Tip((hand.track_id, finger), x, y, raised)
        for finger, ((x, y), raised) in enumerate(zip(points.tolist(), hand.raised, strict=True))
    ]


class Guitar:
    def __init__(self, *, audio: Output, bank: Notes, view: Callable[[], View], back: Back) -> None:
        self.chord = "C"
        self._audio, self._bank, self._view, self._back = audio, bank, view, back
        self._strummer = Strummer(GUITAR_STRINGS)
        self._ringing: dict[int, tuple[float, float]] = {}  # string: when struck and how hard
        audio.start()
        # The chords in the order of their fingers, so that C is ready first.
        notes = (note for chord in chords.BY_FINGERS[1:] for note in chords.GUITAR[chord])
        bank.prepare(note for note in notes if note is not None)

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        if (request := self._back.update(state, now)) is not None:
            return request
        view = self._view()
        tips: list[Tip] = []
        for hand in state.hands:
            if hand.side == "Left":
                self._pick(chords.BY_FINGERS[hand.count])
            else:
                tips += fingertips(hand, view)
        for strike in self._strummer.update(tips, now):
            self._sound(strike, now)
        return None

    def key(self, key: str, now: float) -> ModeRequest | None:
        return None

    def _pick(self, chord: str) -> None:
        if chord == chords.MUTE and self.chord != chords.MUTE:
            for string in range(len(GUITAR_STRINGS.ys)):
                self._audio.damp(("string", string), fade=config.MUTE_FADE_S)
            self._ringing.clear()
        self.chord = chord

    def _sound(self, strike: Strike, now: float) -> None:
        if self.chord == chords.MUTE:
            return
        group = ("string", strike.string)  # struck again, a string drops its old note
        if (note := chords.GUITAR[self.chord][strike.string]) is None:
            # This chord leaves the string out, so a note from the last chord stops here.
            self._audio.damp(group, fade=config.MUTE_FADE_S)
            self._ringing.pop(strike.string, None)
            return
        gain = config.STRING_GAIN * strike.loudness
        self._audio.play(self._bank.steel(note), gain, delay=strike.delay, group=group)
        self._ringing[strike.string] = (now + strike.delay, strike.loudness)

    def swings(self, now: float) -> list[float]:
        """How far each string swings now, in layout pixels."""
        swings = [0.0] * len(GUITAR_STRINGS.ys)
        for string, (since, loudness) in list(self._ringing.items()):
            age = now - since
            if age < 0:
                continue
            swing = config.VIBRATION_PX * loudness * math.exp(-age / config.VIBRATION_DECAY_S)
            if swing < 0.5:
                del self._ringing[string]
            else:
                swings[string] = swing
        return swings

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        art.strings(canvas, GUITAR_STRINGS, self.swings(now), now)
        panels.title_card(canvas, "Acoustic guitar", "Steel strings • Free play")
        panels.chord_cards(canvas, CHORD_CARDS, self.chord)
        panels.hand_hints(canvas, mirrored=self._view().mirrored)
        if not self._audio.working:
            panels.notice(canvas, "No sound output")
        self._back.draw(canvas)
        hud.key_hints(canvas, KEY_HINTS)
