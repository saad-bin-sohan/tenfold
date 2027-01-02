"""Playing sounds: a mixer that is plain arithmetic, and the one place that opens a stream.

The audio callback runs on a thread of its own, so the rest of the app only posts events to a
queue. The mixer's count of samples is the clock, and an event can be placed to the sample.
"""

import logging
import queue
import sys
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tenfold import config
from tenfold.audio.sounds import SAMPLE_RATE

log = logging.getLogger(__name__)

REPLAY_FADE = round(config.REPLAY_FADE_S * SAMPLE_RATE)


@dataclass(frozen=True)
class Play:
    sound: np.ndarray  # mono float32
    gain: float
    group: Hashable = None  # a later sound of the same group takes over, as on one string
    delay: int = 0  # samples after the mixer receives this
    at: int | None = None  # or the sample to start on


@dataclass(frozen=True)
class Damp:
    group: Hashable
    fade: int  # samples


@dataclass(frozen=True)
class SetVolume:
    level: float


@dataclass
class _Voice:
    sound: np.ndarray
    gain: float
    start: int
    group: Hashable
    fade_from: int | None = None
    fade: int = 1

    def fade_out(self, from_sample: int, samples: int) -> None:
        if self.fade_from is None or from_sample < self.fade_from:
            self.fade_from, self.fade = from_sample, max(samples, 1)

    @property
    def end(self) -> int:
        end = self.start + len(self.sound)
        return end if self.fade_from is None else min(end, self.fade_from + self.fade)


class Mixer:
    def __init__(self) -> None:
        self.position = 0  # samples rendered so far
        self.volume = config.DEFAULT_VOLUME
        self._events: queue.SimpleQueue[Play | Damp | SetVolume] = queue.SimpleQueue()
        self._voices: list[_Voice] = []
        self._scratch = np.zeros(config.AUDIO_BLOCK, np.float32)

    @property
    def voices(self) -> int:
        return len(self._voices)

    def post(self, event: Play | Damp | SetVolume) -> None:
        self._events.put(event)

    def render(self, frames: int, out: np.ndarray | None = None) -> np.ndarray:
        """The next `frames` samples, written into `out` if given. Called by the audio thread."""
        out = np.empty(frames, np.float32) if out is None else out
        out[:] = 0
        begin, end = self.position, self.position + frames
        self._voices = [voice for voice in self._voices if voice.end > begin]
        self._take_events()
        if len(self._scratch) < frames:
            self._scratch = np.zeros(frames, np.float32)
        for voice in self._voices:
            first, last = max(voice.start, begin), min(voice.end, end)
            if first >= last:
                continue  # not started yet
            part = self._scratch[: last - first]
            np.multiply(voice.sound[first - voice.start : last - voice.start], voice.gain, out=part)
            if voice.fade_from is not None and last > voice.fade_from:
                fading = max(first, voice.fade_from)
                left = voice.fade_from + voice.fade - np.arange(fading, last)
                part[fading - first :] *= (left / voice.fade).astype(np.float32)
            out[first - begin : last - begin] += part
        out *= self.volume
        np.tanh(out, out=out)  # soft clipping: loud passages round off instead of crackling
        self.position = end
        return out

    def _take_events(self) -> None:
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                return
            match event:
                case Play():
                    self._add(event)
                case Damp(group, fade):
                    for voice in self._voices:
                        if voice.group == group:
                            voice.fade_out(self.position, fade)
                case SetVolume(level):
                    self.volume = level

    def _add(self, play: Play) -> None:
        start = self.position + play.delay if play.at is None else max(play.at, self.position)
        if play.group is not None:
            for voice in self._voices:
                if voice.group == play.group:
                    voice.fade_out(start, REPLAY_FADE)  # it rings until the new one starts
        if len(self._voices) >= config.MAX_VOICES:
            del self._voices[0]  # the oldest
        self._voices.append(_Voice(play.sound, play.gain, start, play.group))


class Output(Protocol):
    """What the screens and the app ask of the sound. Tests give them a stand-in."""

    @property
    def working(self) -> bool: ...
    def start(self) -> None: ...
    def play(
        self, sound: np.ndarray, gain: float, *, delay: float = 0.0, group: Hashable = None
    ) -> None: ...
    def damp(self, group: Hashable, *, fade: float) -> None: ...
    def set_volume(self, level: float) -> None: ...
    def details(self) -> list[str]: ...
    def close(self) -> None: ...


class Silent:
    """No output at all: nothing is opened and nothing is heard."""

    working = False

    def start(self) -> None:
        pass

    def play(
        self, sound: np.ndarray, gain: float, *, delay: float = 0.0, group: Hashable = None
    ) -> None:
        pass

    def damp(self, group: Hashable, *, fade: float) -> None:
        pass

    def set_volume(self, level: float) -> None:
        pass

    def details(self) -> list[str]:
        return []

    def close(self) -> None:
        pass


class Stream(Protocol):
    """The part of `sounddevice.OutputStream` used here."""

    @property
    def active(self) -> bool: ...
    @property
    def latency(self) -> float: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


Callback = Callable[[np.ndarray, int, object, object], None]


def _open_stream(callback: Callback) -> Stream:
    # Imported only here: where PortAudio is missing, the import itself fails.
    import sounddevice

    stream = sounddevice.OutputStream(
        samplerate=SAMPLE_RATE,
        blocksize=config.AUDIO_BLOCK,
        channels=1,
        dtype="float32",
        latency="low",
        callback=callback,
    )
    try:
        stream.start()
    except Exception:
        stream.close()
        raise
    return stream


def default_output() -> str:
    """The name of the output that would be used. Raises if there is none."""
    import sounddevice

    return str(sounddevice.query_devices(kind="output")["name"])


def _advice(platform: str = sys.platform) -> str:
    if platform == "darwin":
        return "Choose a speaker or headphones in System Settings › Sound › Output"
    if platform == "win32":
        return "Choose a speaker or headphones in Settings › System › Sound"
    return "Install PortAudio (libportaudio2) and check the sound output"


class Audio:
    """The real output. Any failure leaves the app running without sound."""

    def __init__(self, open_stream: Callable[[Callback], Stream] = _open_stream) -> None:
        self.mixer = Mixer()
        self._open = open_stream
        self._stream: Stream | None = None
        self._failed = False

    @property
    def working(self) -> bool:
        return not self._failed and self._stream is not None and self._stream.active

    def start(self) -> None:
        """Open the output, once. A failure is explained in the terminal."""
        if self._stream is not None or self._failed:
            return
        try:
            self._stream = self._open(self._callback)
        except Exception as error:  # no PortAudio, no device, a device that refuses
            self._failed = True
            log.warning(
                "sound cannot start, so Tenfold runs without it.\n"
                "        reason: %s: %s\n"
                "        %s, then start Tenfold again.",
                type(error).__name__,
                error,
                _advice(),
            )

    def play(
        self, sound: np.ndarray, gain: float, *, delay: float = 0.0, group: Hashable = None
    ) -> None:
        """Play `sound` after `delay` seconds. With no output it is dropped, not queued."""
        if self.working:
            self.mixer.post(Play(sound, gain, group, round(delay * SAMPLE_RATE)))

    def damp(self, group: Hashable, *, fade: float) -> None:
        if self.working:
            self.mixer.post(Damp(group, round(fade * SAMPLE_RATE)))

    def set_volume(self, level: float) -> None:
        # Posted even before the stream opens: the mixer takes it with its first block.
        self.mixer.post(SetVolume(level))

    def details(self) -> list[str]:
        """Lines for the debug overlay. None until a screen has asked for sound."""
        if self._stream is None:
            return ["no sound output"] if self._failed else []
        return [
            f"sound {SAMPLE_RATE} Hz, block {config.AUDIO_BLOCK}",
            f"latency {self._stream.latency * 1000:.1f} ms, voices {self.mixer.voices}",
        ]

    def close(self) -> None:
        if self._stream is None:
            return
        try:
            self._stream.stop()
            self._stream.close()
        except Exception as error:  # the app is closing: nothing is left to save
            log.debug("closing the sound output: %s", error)
        self._stream = None

    def _callback(self, outdata: np.ndarray, frames: int, time: object, status: object) -> None:
        try:
            self.mixer.render(frames, outdata[:, 0])
        except Exception:
            outdata[:] = 0
            if not self._failed:  # say it once, not 190 times a second
                log.exception("sound stopped")
            self._failed = True
