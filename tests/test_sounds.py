"""The synthesised strings, checked by numbers."""

import numpy as np
import pytest

from tenfold import config
from tenfold.audio.sounds import SAMPLE_RATE, Bank, hz
from tenfold.modes.strings import NYLON_GUITAR, STEEL_GUITAR, UKULELE
from tenfold.music import chords

VOICINGS = {"steel": chords.GUITAR, "nylon": chords.GUITAR, "ukulele": chords.UKULELE}
NOTES = [
    (instrument, note)
    for instrument, voicings in VOICINGS.items()
    for note in sorted({n for voicing in voicings.values() for n in voicing if n is not None})
]


@pytest.fixture(scope="module")
def bank() -> Bank:
    return Bank()


def pitch(sound: np.ndarray, expected: float) -> float:
    """The frequency found by autocorrelation near `expected`, to a fraction of a sample."""
    period = SAMPLE_RATE / expected
    periods = max(1, round(0.02 * SAMPLE_RATE / period))  # several, for a finer reading
    start, length = SAMPLE_RATE // 20, SAMPLE_RATE // 2
    lags = np.arange(int((periods - 0.3) * period), int((periods + 0.3) * period) + 1)
    head = sound[start : start + length]
    later = [sound[start + lag : start + lag + length] for lag in lags]
    match = np.array([head @ part / np.linalg.norm(part) for part in later])
    best = int(match.argmax())
    before, top, after = match[best - 1 : best + 2]
    lag = lags[best] + 0.5 * (before - after) / (before - 2 * top + after)
    return float(periods * SAMPLE_RATE / lag)


@pytest.mark.parametrize(("instrument", "note"), NOTES)
def test_every_note_is_in_tune_within_3_cents(bank, instrument, note):
    measured = pitch(bank.note(instrument, note).astype(float), hz(note))
    assert abs(1200 * np.log2(measured / hz(note))) < 3


@pytest.mark.parametrize("instrument", list(VOICINGS))
def test_a_note_lasts_2_6_seconds_and_dies_away(bank, instrument):
    sound = bank.note(instrument, 60)
    assert sound.dtype == np.float32
    assert len(sound) == int(2.6 * SAMPLE_RATE)
    tenth = SAMPLE_RATE // 10
    assert np.abs(sound[-tenth:]).max() < 0.1 * np.abs(sound[:tenth]).max()
    assert np.abs(sound[-100:]).max() < 0.01  # no click where it stops


def loss(sound: np.ndarray) -> float:
    """How far a note has fallen after a second, as a share of how loud it began."""
    tenth = SAMPLE_RATE // 10
    first, later = sound[:tenth], sound[SAMPLE_RATE : SAMPLE_RATE + tenth]
    return float(np.sqrt(np.mean(later**2) / np.mean(first**2)))


def brightness(sound: np.ndarray) -> float:
    """The frequency around which the start of a note has its energy."""
    start = sound[: SAMPLE_RATE // 5].astype(float)
    power = np.abs(np.fft.rfft(start)) ** 2
    return float(np.fft.rfftfreq(len(start), 1 / SAMPLE_RATE) @ power / power.sum())


@pytest.mark.parametrize("note", [60, 64, 67])
def test_the_ukulele_dies_soonest_and_steel_rings_longest(bank, note):
    steel, nylon, ukulele = (loss(bank.note(name, note)) for name in ("steel", "nylon", "ukulele"))
    assert ukulele < nylon < steel


@pytest.mark.parametrize("note", [48, 55, 64])
def test_nylon_strings_sound_softer_than_steel(bank, note):
    assert brightness(bank.note("nylon", note)) < 0.8 * brightness(bank.note("steel", note))


@pytest.mark.parametrize("instrument", [STEEL_GUITAR, NYLON_GUITAR, UKULELE], ids=lambda i: i.name)
@pytest.mark.parametrize("chord", ["C", "G", "Am", "F", "Dm"])
def test_the_hardest_strum_is_barely_rounded_off(bank, instrument, chord):
    voicing = instrument.voicings[chord]
    sounds = [
        bank.note(instrument.name, note, chords.twin(voicing, string))
        for string, note in enumerate(voicing)
        if note is not None
    ]
    gap = SAMPLE_RATE // 100  # strings 10 ms apart
    mix = np.zeros(len(sounds[0]) + len(sounds) * gap)
    for number, sound in enumerate(sounds):
        mix[number * gap :][: len(sound)] += sound
    peak = np.abs(mix).max() * instrument.gain * config.DEFAULT_VOLUME
    assert 0.4 < peak < 0.8  # what goes into the soft clipping


def test_two_strings_with_one_note_are_two_sounds(bank):
    one, other = bank.note("ukulele", 67), bank.note("ukulele", 67, twin=1)
    assert not np.array_equal(one, other)
    assert abs(1200 * np.log2(pitch(other.astype(float), hz(67)) / hz(67))) < 3
    # Their strengths add as unlike sounds do, by about half again, not to double.
    level = np.sqrt(np.mean((one + other) ** 2) / np.mean(one**2))
    assert 1.1 < level < 1.75


def test_a_note_sounds_the_same_in_whatever_order_it_is_made():
    first, second = Bank(), Bank()
    first.note("steel", 40)
    assert np.array_equal(first.note("steel", 52), second.note("steel", 52))


def test_a_screen_can_have_its_notes_made_beforehand():
    bank = Bank()
    bank.prepare("nylon", [(60, 0), (64, 0), (60, 0), (64, 1)]).join(timeout=10)
    assert sorted(bank._notes) == [("nylon", 60, 0), ("nylon", 64, 0), ("nylon", 64, 1)]
