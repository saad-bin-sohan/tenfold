import contextlib
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tenfold import config
from tenfold.detector import (
    HandDetector,
    ModelError,
    hidden_native_logs,
    model_problem,
    observations,
)

not_on_windows = pytest.mark.skipif(
    sys.platform == "win32", reason="MediaPipe's log lines are left alone on Windows"
)


def mediapipe_result(*hands: tuple[str, float]) -> SimpleNamespace:
    """Shaped like MediaPipe's result, one (name, score) per hand."""

    def points(z):
        return [SimpleNamespace(x=i / 40, y=i / 20, z=z) for i in range(21)]

    return SimpleNamespace(
        handedness=[[SimpleNamespace(category_name=name, score=score)] for name, score in hands],
        hand_landmarks=[points(0.0) for _ in hands],
        hand_world_landmarks=[points(0.25) for _ in hands],
    )


def test_hands_are_given_in_frame_pixels_and_metres():
    left, right = observations(mediapipe_result(("Left", 0.9), ("Right", 0.8)), 1280, 720)
    assert (left.handedness, left.score, right.handedness) == ("Left", 0.9, "Right")
    assert left.image_px.shape == (21, 2)
    assert left.image_px[20].tolist() == [640.0, 720.0]
    assert left.world.shape == (21, 3)
    assert left.world[20].tolist() == [0.5, 1.0, 0.25]


def test_no_hands():
    assert observations(mediapipe_result(), 1280, 720) == []


def test_explains_a_missing_or_damaged_model(tmp_path):
    damaged = tmp_path / "damaged.task"
    damaged.write_bytes(b"not a model")
    for path, what in ((tmp_path / "missing.task", "missing"), (damaged, "checksum")):
        problem = model_problem(path)
        assert problem is not None
        assert what in problem
        assert config.MODEL_SHA256 in problem
        assert "curl" in problem
        with pytest.raises(ModelError, match=what):
            HandDetector(path)


def test_accepts_times_that_do_not_advance():
    blank = np.zeros((720, 1280, 3), np.uint8)
    with contextlib.closing(HandDetector()) as detector:
        for timestamp in (100, 100, 50):  # MediaPipe itself refuses the second and third
            assert detector.detect(blank, timestamp) == []


@not_on_windows
def test_loading_and_closing_print_nothing(capfd):
    HandDetector().close()
    assert capfd.readouterr().err == ""


@not_on_windows
@pytest.mark.parametrize("fails", [False, True])
def test_native_output_is_shown_only_after_a_failure(capfd, fails):
    with contextlib.suppress(RuntimeError), hidden_native_logs():
        os.write(2, b"native noise\n")
        if fails:
            raise RuntimeError
    assert ("native noise" in capfd.readouterr().err) is fails
