"""The instruments, synthesised with NumPy. Nothing is recorded or downloaded.

A note is rendered once, kept, and from then on only mixed.
"""

import functools
import threading
from collections.abc import Iterable
from typing import Protocol

import numpy as np

SAMPLE_RATE = 48_000
SEED = 3  # of the noise that sets a string moving

STEEL = {"bright": 0.85, "t60": 3.4, "pick_pos": 0.13}
NYLON = {"bright": 0.45, "t60": 2.2, "pick_pos": 0.20}
UKULELE = {"bright": 0.55, "t60": 1.4, "pick_pos": 0.22}
# Frequency, Q and gain in dB of the resonances of each body.
BODY_GUITAR = ((100, 4, 7), (205, 5, 6), (420, 6, 3), (2800, 1, 2))
BODY_UKE = ((260, 4, 6), (520, 5, 4), (900, 3, 2), (3200, 1, 2))
# How each instrument's strings are set moving, and the body they sound through.
RECIPES = {
    "steel": (STEEL, BODY_GUITAR),
    "nylon": (NYLON, BODY_GUITAR),
    "ukulele": (UKULELE, BODY_UKE),
}


def hz(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def pluck(
    midi: int,
    rng: np.random.Generator,
    seconds: float = 2.6,
    bright: float = 0.5,
    t60: float = 3.0,
    pick_pos: float = 0.17,
) -> np.ndarray:
    """A plucked string (Karplus-Strong) with fractional tuning, computed a period at a time."""
    f = hz(midi)
    total = SAMPLE_RATE / f - 0.5  # the two-tap average adds half a sample
    n_int = int(total)
    frac = total - n_int
    rho = 10 ** (-3 / (t60 * f))  # the loss per period that fades 60 dB in t60 seconds
    x = rng.uniform(-1, 1, n_int)
    k = max(1, round((1 - bright) * 8))
    x = np.convolve(x, np.ones(k) / k, mode="same")
    x = x - np.roll(x, max(1, int(pick_pos * n_int)))  # where along the string it is picked
    x -= x.mean()
    x /= np.abs(x).max() + 1e-9
    n = int(seconds * SAMPLE_RATE)
    y = np.zeros(n + n_int + 3)
    y[:n_int] = x
    a, b, c = 0.5 * (1 - frac), 0.5, 0.5 * frac
    y[n_int : n_int + 2] = rho * x[:2]
    i = n_int + 2
    while i < n:
        m = min(n_int, n - i)
        y[i : i + m] = rho * (
            a * y[i - n_int : i - n_int + m]
            + b * y[i - n_int - 1 : i - n_int - 1 + m]
            + c * y[i - n_int - 2 : i - n_int - 2 + m]
        )
        i += m
    y = y[:n]
    fade = int(0.01 * SAMPLE_RATE)
    y[-fade:] *= np.linspace(1, 0, fade)
    return y


@functools.lru_cache(maxsize=4)  # every note of an instrument has the same length
def _body_response(peaks: tuple[tuple[int, int, int], ...], bins: int) -> np.ndarray:
    """The resonances as one response: an RBJ peaking filter for each, multiplied together."""
    z = np.exp(-1j * np.linspace(0, np.pi, bins))
    response = np.ones(bins, complex)
    for f0, q, gain_db in peaks:
        a_gain = 10 ** (gain_db / 40)
        w = 2 * np.pi * f0 / SAMPLE_RATE
        alpha, cw = np.sin(w) / (2 * q), np.cos(w)
        b0, b1, b2 = 1 + alpha * a_gain, -2 * cw, 1 - alpha * a_gain
        a0, a1, a2 = 1 + alpha / a_gain, -2 * cw, 1 - alpha / a_gain
        response *= (b0 + b1 * z + b2 * z**2) / (a0 + a1 * z + a2 * z**2)
    return response


def body(x: np.ndarray, peaks: tuple[tuple[int, int, int], ...] = BODY_GUITAR) -> np.ndarray:
    """The sound through an instrument's body, filtered in the frequency domain."""
    spec = np.fft.rfft(x, 2 * len(x))
    return np.fft.irfft(spec * _body_response(peaks, len(spec)))[: len(x)]


def reverb(x: np.ndarray, seconds: float = 0.9, wet: float = 0.16) -> np.ndarray:
    """A small room: the sound mixed with itself smeared by decaying noise."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    ir = np.random.default_rng(11).standard_normal(len(t)) * np.exp(-t / (seconds / 6.9))
    ir[: int(0.012 * SAMPLE_RATE)] = 0
    ir /= np.sqrt(np.sum(ir**2))
    size = len(x) + len(ir)
    tail = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[: len(x)]
    return (1 - wet) * x + wet * tail


class Notes(Protocol):
    """Where a screen gets its sounds. Tests give it a stand-in."""

    def note(self, instrument: str, midi: int, twin: int = 0) -> np.ndarray: ...
    def prepare(self, instrument: str, notes: Iterable[tuple[int, int]]) -> object: ...


class Bank:
    """Each note, rendered when first wanted and kept, as 32-bit floats ready for the mixer."""

    def __init__(self) -> None:
        self._notes: dict[tuple[str, int, int], np.ndarray] = {}

    def note(self, instrument: str, midi: int, twin: int = 0) -> np.ndarray:
        """A string of `instrument` (a name in `RECIPES`) sounding this note.

        `twin` tells apart strings that play the same note. Each is set moving by its own noise,
        as real ones are: two copies of one sound would thin out or double with the strum's speed.
        """
        key = (instrument, midi, twin)
        if (sound := self._notes.get(key)) is None:
            string, peaks = RECIPES[instrument]
            rng = np.random.default_rng((SEED, midi, twin))  # the same in whatever order
            sound = reverb(body(pluck(midi, rng, **string), peaks)).astype(np.float32)
            self._notes[key] = sound
        return sound

    def prepare(self, instrument: str, notes: Iterable[tuple[int, int]]) -> threading.Thread:
        """Render in the background the (midi, twin) notes a screen may play, in this order."""
        wanted = list(dict.fromkeys(notes))

        def render() -> None:
            for midi, twin in wanted:
                self.note(instrument, midi, twin)

        thread = threading.Thread(target=render, daemon=True)
        thread.start()
        return thread
