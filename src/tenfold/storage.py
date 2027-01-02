"""What the app keeps on disk: its settings, and the files you ask it to save."""

import json
import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from tenfold import config

log = logging.getLogger("tenfold")


def _no_games() -> dict[str, int]:
    return {"wins": 0, "losses": 0}


@dataclass
class Settings:
    camera: str | None = None  # by name, because camera numbers move around
    mirror: bool = True
    smoothing: str = config.DEFAULT_SMOOTHING
    best_scores: dict[str, int] = field(default_factory=dict)
    rps_tally: dict[str, int] = field(default_factory=_no_games)
    guitar: str = config.GUITAR_TYPES[0]  # the strings last played
    strum_hand: str = config.HANDS[0]
    volume: float = config.DEFAULT_VOLUME


def data_folder(platform: str = sys.platform, env: Mapping[str, str] = os.environ) -> Path:
    if platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Tenfold"
    if platform == "win32":
        base = env.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Roaming") / "Tenfold"
    base = env.get("XDG_DATA_HOME")
    return (Path(base) if base else Path.home() / ".local" / "share") / "tenfold"


def settings_file() -> Path:
    return data_folder() / "settings.json"


def photo_folder() -> Path:
    return Path.home() / "Pictures" / "Tenfold"


def _counts(table: object) -> dict[str, int]:
    """The entries of a saved table that are whole numbers, zero or more."""
    if not isinstance(table, dict):
        return {}
    return {str(name): value for name, value in table.items() if type(value) is int and value >= 0}


def load_settings(path: Path) -> Settings:
    """The saved settings. Anything missing or damaged gets its default, without complaint."""
    settings = Settings()
    try:
        saved = json.loads(path.read_text("utf-8"))
    except OSError, ValueError, RecursionError:
        return settings
    if not isinstance(saved, dict):
        return settings
    if isinstance(camera := saved.get("camera"), str):
        settings.camera = camera
    if isinstance(mirror := saved.get("mirror"), bool):
        settings.mirror = mirror
    if isinstance(level := saved.get("smoothing"), str) and level in config.SMOOTHING_LEVELS:
        settings.smoothing = level
    settings.best_scores = _counts(saved.get("best_scores"))
    settings.rps_tally |= _counts(saved.get("rps_tally"))
    if (guitar := saved.get("guitar")) in config.GUITAR_TYPES:
        settings.guitar = guitar
    if (hand := saved.get("strum_hand")) in config.HANDS:
        settings.strum_hand = hand
    volume = saved.get("volume")
    if type(volume) in (int, float) and 0 <= volume <= 1:  # NaN fails both comparisons
        settings.volume = float(volume)
    return settings


def save_settings(path: Path, settings: Settings) -> None:
    """Write the settings. A failure is logged and the app carries on."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(asdict(settings), indent=2), "utf-8")
        temporary.replace(path)  # the old file or the new one, never half of one
    except OSError as error:
        log.warning("could not save the settings: %s", error)


def write_new(folder: Path, stem: str, suffix: str, data: bytes) -> Path:
    """Save `data` under a name not yet taken, so two saves in one second both survive."""
    folder.mkdir(parents=True, exist_ok=True)
    path, number = folder / f"{stem}{suffix}", 1
    while True:
        try:
            with path.open("xb") as file:
                file.write(data)
            return path
        except FileExistsError:
            number += 1
            path = folder / f"{stem}-{number}{suffix}"


def save_photo(picture: np.ndarray, folder: Path, when: datetime) -> Path:
    # Encoded here and written by Python: OpenCV's own writer can fail on a Windows user
    # folder whose name is not plain English.
    ok, encoded = cv2.imencode(".png", picture)
    if not ok:
        raise OSError("could not encode the picture")
    return write_new(folder, f"tenfold-{when:%Y%m%d-%H%M%S}", ".png", encoded.tobytes())
