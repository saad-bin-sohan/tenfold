from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from tenfold import storage


@pytest.mark.parametrize(
    ("platform", "env", "expected"),
    [
        ("darwin", {}, "Library/Application Support/Tenfold"),
        ("win32", {}, "AppData/Roaming/Tenfold"),
        ("linux", {}, ".local/share/tenfold"),
    ],
)
def test_data_folder_under_home(home, platform, env, expected):
    assert storage.data_folder(platform, env) == home / Path(expected)


@pytest.mark.parametrize(
    ("platform", "variable", "name"),
    [("win32", "APPDATA", "Tenfold"), ("linux", "XDG_DATA_HOME", "tenfold")],
)
def test_data_folder_from_the_environment(tmp_path, platform, variable, name):
    assert storage.data_folder(platform, {variable: str(tmp_path)}) == tmp_path / name


def test_settings_come_back_as_saved(tmp_path):
    path = tmp_path / "new" / "folder" / "settings.json"
    settings = storage.Settings(
        camera="Sam’s iPhone Camera",
        mirror=False,
        smoothing="light",
        best_scores={"show_me": 1180},
        rps_tally={"wins": 2, "losses": 5},
    )
    storage.save_settings(path, settings)
    assert storage.load_settings(path) == settings
    assert [p.name for p in path.parent.iterdir()] == ["settings.json"]


def test_no_file_means_the_defaults(tmp_path):
    assert storage.load_settings(tmp_path / "settings.json") == storage.Settings()


@pytest.mark.parametrize(
    "content",
    [b"", b"{", b"[1]", b"null", b"\xff\xfe", b"[" * 100_000],
    ids=["empty", "cut off", "a list", "null", "not text", "nested too deep"],
)
def test_a_damaged_file_means_the_defaults(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_bytes(content)
    assert storage.load_settings(path) == storage.Settings()


def test_bad_values_are_dropped_one_by_one(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        '{"camera": 3, "mirror": "no", "smoothing": ["x"], "best_scores": {"math": -1, "rps": 4},'
        ' "rps_tally": {"wins": 3, "losses": true}}'
    )
    assert storage.load_settings(path) == storage.Settings(
        best_scores={"rps": 4}, rps_tally={"wins": 3, "losses": 0}
    )


def test_the_music_settings_come_back_as_saved(tmp_path):
    path = tmp_path / "settings.json"
    saved = storage.Settings(guitar="nylon", strum_hand="Left", volume=0.3)
    storage.save_settings(path, saved)
    assert storage.load_settings(path) == saved
    path.write_text('{"volume": 0}')
    assert storage.load_settings(path).volume == 0.0


@pytest.mark.parametrize(
    "content",
    [
        '{"guitar": "banjo", "strum_hand": "Both", "volume": 1.5}',
        '{"guitar": ["steel"], "strum_hand": 1, "volume": -0.1}',
        '{"guitar": null, "strum_hand": "right", "volume": "loud"}',
        '{"volume": true}',
        '{"volume": NaN}',
    ],
)
def test_bad_music_settings_get_their_defaults(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_text(content)
    assert storage.load_settings(path) == storage.Settings()
    assert storage.Settings().volume == 0.8


def test_failing_to_save_is_only_logged(tmp_path, caplog):
    (tmp_path / "taken").write_text("")
    storage.save_settings(tmp_path / "taken" / "settings.json", storage.Settings())
    assert "could not save the settings" in caplog.text


def test_photos_taken_in_the_same_second_are_all_kept(tmp_path):
    picture = np.full((20, 30, 3), (10, 20, 30), np.uint8)
    when = datetime(2026, 1, 2, 3, 4, 5)
    first = storage.save_photo(picture, tmp_path / "Ünïcode", when)
    second = storage.save_photo(picture, tmp_path / "Ünïcode", when)
    assert first.name == "tenfold-20260102-030405.png"
    assert second.name == "tenfold-20260102-030405-2.png"
    read = cv2.imdecode(np.frombuffer(second.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(read, picture)


def test_photos_go_to_pictures(home):
    assert storage.photo_folder() == home / "Pictures" / "Tenfold"
