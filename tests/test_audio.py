"""The mixer to the sample, and the output around it without any sound card."""

import logging
import subprocess
import sys

import numpy as np
import pytest

from tenfold import config
from tenfold.audio.engine import (
    REPLAY_FADE,
    Audio,
    Damp,
    Mixer,
    Play,
    SetVolume,
    Silent,
)
from tenfold.audio.sounds import SAMPLE_RATE


def flat(length: int, level: float = 0.25) -> np.ndarray:
    return np.full(length, level, np.float32)


def heard(output: np.ndarray) -> np.ndarray:
    """What went into the soft clipping, at full volume."""
    return np.arctanh(output.astype(float))


def mixer(*events) -> Mixer:
    made = Mixer()
    made.volume = 1.0
    for event in events:
        made.post(event)
    return made


def test_a_delayed_sound_starts_on_its_very_sample_and_ends_on_time():
    out = heard(mixer(Play(flat(100), 1.0, delay=300)).render(512))
    assert np.flatnonzero(out).tolist() == list(range(300, 400))


def test_a_sound_can_be_placed_on_an_absolute_sample_and_a_late_one_starts_at_once():
    made = mixer(Play(flat(50), 1.0, at=700))
    assert not made.render(512).any()
    assert np.flatnonzero(made.render(512)).tolist() == list(range(188, 238))
    made.post(Play(flat(10), 1.0, at=3))  # already past
    assert np.flatnonzero(made.render(512)).tolist() == list(range(10))


def test_blocks_join_without_a_gap():
    ramp = np.linspace(0, 0.5, 1000, dtype=np.float32)
    made = mixer(Play(ramp, 1.0, delay=100))
    out = np.concatenate([made.render(256) for _ in range(5)])
    assert heard(out)[100:1100] == pytest.approx(ramp, abs=1e-6)


def test_striking_a_string_again_fades_the_old_note_out_over_5_ms():
    made = mixer(Play(flat(4000, 0.5), 1.0, group="e"))
    made.render(512)
    made.post(Play(flat(4000, 0.25), 1.0, group="e", delay=100))
    out = heard(made.render(1024))
    assert REPLAY_FADE == 240
    assert out[:100] == pytest.approx(0.5)  # the old note rings until the new one starts
    assert out[100] == pytest.approx(0.75, abs=1e-6)
    assert out[220] == pytest.approx(0.25 + 0.5 * 0.5, abs=1e-6)  # half way down
    assert out[340:] == pytest.approx(0.25, abs=1e-6)
    made.render(512)
    assert made.voices == 1


def test_other_strings_keep_ringing():
    made = mixer(Play(flat(2000), 1.0, group="a"), Play(flat(2000), 1.0, group="b"))
    made.render(256)
    made.post(Damp("a", 100))
    assert heard(made.render(512))[100:] == pytest.approx(0.25, abs=1e-6)


def test_damping_fades_to_silence_and_cancels_what_has_not_started():
    made = mixer(Play(flat(4000), 1.0, group="a"), Play(flat(4000), 1.0, group="b", delay=900))
    made.render(256)
    made.post(Damp("a", 200))
    made.post(Damp("b", 200))
    out = heard(made.render(1024))
    assert out[0] == pytest.approx(0.25, abs=1e-6)
    assert out[100] == pytest.approx(0.125, abs=1e-6)
    assert not out[200:].any()
    made.render(256)
    assert made.voices == 0


def test_a_sound_posted_after_damping_is_not_damped():
    made = mixer(Damp("a", 100), Play(flat(1000), 1.0, group="a"))
    assert heard(made.render(512)) == pytest.approx(0.25, abs=1e-6)


def test_the_oldest_voice_gives_way_after_48():
    quiet = [Play(flat(2000, 0.001 * (n + 1)), 1.0) for n in range(config.MAX_VOICES + 2)]
    made = mixer(*quiet)
    out = heard(made.render(64))
    assert made.voices == config.MAX_VOICES
    assert out[0] == pytest.approx(0.001 * sum(range(3, config.MAX_VOICES + 3)), abs=1e-5)


def test_loud_mixes_are_rounded_off_and_volume_scales_them():
    loud = mixer(*[Play(flat(100, 0.9), 1.0) for _ in range(6)]).render(100)
    assert loud.dtype == np.float32
    assert loud.max() <= 1.0
    assert loud.min() == pytest.approx(np.tanh(5.4), abs=1e-6)
    made = Mixer()
    made.post(Play(flat(100, 0.5), 0.5))
    assert made.render(100) == pytest.approx(np.tanh(0.25 * config.DEFAULT_VOLUME))
    made.post(SetVolume(0.0))
    made.post(Play(flat(100), 1.0))
    assert not made.render(100).any()


class FakeStream:
    def __init__(self, callback) -> None:
        self.callback = callback
        self.active = True
        self.latency = 0.0123
        self.calls: list[str] = []

    def stop(self) -> None:
        self.calls.append("stop")

    def close(self) -> None:
        self.calls.append("close")

    def pull(self, frames: int = 256) -> np.ndarray:
        out = np.ones((frames, 1), np.float32)
        self.callback(out, frames, None, None)
        return out[:, 0]


def opened() -> tuple[Audio, list[FakeStream]]:
    streams: list[FakeStream] = []

    def open_stream(callback):
        streams.append(FakeStream(callback))
        return streams[-1]

    return Audio(open_stream), streams


def test_the_output_is_opened_once_and_plays_through_the_callback():
    audio, streams = opened()
    assert not audio.working
    assert audio.details() == []
    audio.start()
    audio.start()
    assert len(streams) == 1
    assert audio.working
    audio.play(flat(1000), 1.0, delay=100 / SAMPLE_RATE, group="a")
    out = streams[0].pull()
    assert np.flatnonzero(out)[0] == 100
    assert audio.details() == ["sound 48000 Hz, block 256", "latency 12.3 ms, voices 1"]
    audio.damp("a", fade=10 / SAMPLE_RATE)
    assert np.flatnonzero(streams[0].pull()).max() < 10
    audio.close()
    audio.close()
    assert streams[0].calls == ["stop", "close"]


def test_when_sound_cannot_start_the_terminal_says_why_and_the_app_goes_on(caplog):
    def no_device(callback):
        raise OSError("PortAudio library not found")

    audio = Audio(no_device)
    with caplog.at_level(logging.WARNING, logger="tenfold"):
        audio.start()
        audio.start()
        audio.play(flat(10), 1.0)
        audio.damp("a", fade=0.1)
    (said,) = [record.getMessage() for record in caplog.records]
    assert "sound cannot start, so Tenfold runs without it." in said
    assert "OSError: PortAudio library not found" in said
    assert "then start Tenfold again" in said
    assert not audio.working
    assert audio.details() == ["no sound output"]
    assert audio.mixer._events.empty()  # nothing piles up with nobody to play it
    audio.close()


def test_a_stream_that_stops_counts_as_no_output():
    audio, streams = opened()
    audio.start()
    streams[0].active = False
    assert not audio.working


def test_an_error_while_playing_gives_silence_and_is_said_once(caplog, monkeypatch):
    audio, streams = opened()
    audio.start()

    def broken(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(audio.mixer, "render", broken)
    assert not streams[0].pull().any()
    assert not streams[0].pull().any()
    assert [record.getMessage() for record in caplog.records] == ["sound stopped"]
    assert not audio.working


def test_the_volume_set_before_the_output_opens_applies_from_its_first_block():
    audio, streams = opened()
    audio.set_volume(0.5)
    audio.start()
    audio.play(flat(8, 0.4), 1.0)
    block = np.zeros((8, 1), np.float32)
    streams[0].callback(block, 8, None, None)
    assert heard(block[:, 0]) == pytest.approx([0.2] * 8, abs=1e-6)
    audio.set_volume(0.0)
    audio.play(flat(8, 0.4), 1.0)
    streams[0].callback(block, 8, None, None)
    assert not block.any()


def test_silent_output_takes_everything_and_does_nothing():
    silent = Silent()
    silent.start()
    silent.play(flat(10), 1.0)
    silent.set_volume(0.5)
    silent.damp("a", fade=0.1)
    silent.close()
    assert not silent.working
    assert silent.details() == []


def test_the_sound_library_is_not_loaded_until_the_output_is_opened():
    # Where PortAudio is missing, importing sounddevice raises: the app must still start.
    check = "import sys, tenfold.app, tenfold.doctor; sys.exit('sounddevice' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", check], check=False).returncode == 0
