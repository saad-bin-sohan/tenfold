"""The synthesised guitar, checked by numbers."""

import numpy as np
import pytest

from tenfold import config
from tenfold.audio.sounds import SAMPLE_RATE, Bank, hz
from tenfold.music import chords

NOTES = sorted({note for voicing in chords.GUITAR.values() for note in voicing if note is not None})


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


@pytest.mark.parametrize("note", NOTES)
def test_every_guitar_note_is_in_tune_within_3_cents(bank, note):
    measured = pitch(bank.steel(note).astype(float), hz(note))
    assert abs(1200 * np.log2(measured / hz(note))) < 3


def test_a_note_lasts_2_6_seconds_and_dies_away(bank):
    sound = bank.steel(45)
    assert sound.dtype == np.float32
    assert len(sound) == int(2.6 * SAMPLE_RATE)
    tenth = SAMPLE_RATE // 10
    assert np.abs(sound[-tenth:]).max() < 0.1 * np.abs(sound[:tenth]).max()
    assert np.abs(sound[-100:]).max() < 0.01  # no click where it stops


@pytest.mark.parametrize("chord", ["C", "G", "Am", "F", "Dm"])
def test_the_hardest_strum_stays_below_full_scale(bank, chord):
    notes = [note for note in chords.GUITAR[chord] if note is not None]
    gap = SAMPLE_RATE // 100  # strings 10 ms apart
    mix = np.zeros(len(bank.steel(notes[0])) + 6 * gap)
    for number, note in enumerate(notes):
        mix[number * gap :][: len(bank.steel(note))] += bank.steel(note)
    peak = np.abs(mix).max() * config.STRING_GAIN * config.DEFAULT_VOLUME
    assert 0.3 < peak < 1.0


def test_a_note_sounds_the_same_in_whatever_order_it_is_made():
    first, second = Bank(), Bank()
    first.steel(40)
    assert np.array_equal(first.steel(52), second.steel(52))


def test_a_screen_can_have_its_notes_made_beforehand():
    bank = Bank()
    bank.prepare([60, 64, 60]).join(timeout=10)
    assert sorted(bank._notes) == [60, 64]
