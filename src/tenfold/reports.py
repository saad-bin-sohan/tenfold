"""Reports of wrong counts: the landmarks behind one reading, kept for replaying.

A report holds numbers only, never a picture. `raw_total` counts a saved report again, which
is how a report becomes a test.
"""

import json
import platform
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from tenfold import __version__, fingers, storage, thumb
from tenfold.tracking import HandState, TrackedHand


@dataclass(frozen=True)
class Snapshot:
    """What was on screen at one moment."""

    state: HandState
    frame_size: tuple[int, int]  # width, height
    smoothing: str


def _record(hand: TrackedHand) -> dict[str, Any]:
    seen = hand.observation
    measured = thumb.features(seen.image_px)
    return {
        "side": hand.side,
        "handedness": seen.handedness,  # this frame's answer; `side` is the vote over time
        "handedness_score": seen.score,
        "image_px": seen.image_px.tolist(),
        "world_m": seen.world.tolist(),
        "features": measured.tolist(),  # the nine measurements of the thumb
        "thumb_probability": thumb.probability(measured),
        "finger_ratios": fingers.ratios(seen.world).tolist(),  # index to pinky
        "raw": list(fingers.classify(seen.image_px, seen.world)),
        "stable": list(hand.raised),
    }


def build(snapshot: Snapshot, expected_total: int, when: datetime) -> dict[str, Any]:
    return {
        "app_version": __version__,
        "time": when.isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "frame_size": list(snapshot.frame_size),
        "smoothing": snapshot.smoothing,
        "expected_total": expected_total,
        "shown_total": snapshot.state.total,
        "hands": [_record(hand) for hand in snapshot.state.hands],
    }


def save(report: dict[str, Any], folder: Path, when: datetime) -> Path:
    text = json.dumps(report, indent=1)
    return storage.write_new(folder, f"report-{when:%Y%m%d-%H%M%S}", ".json", text.encode())


def raw_total(report: dict[str, Any]) -> int:
    """The total the counting rules give for the saved landmarks, with no smoothing."""
    return sum(
        sum(fingers.classify(np.array(h["image_px"], float), np.array(h["world_m"], float)))
        for h in report["hands"]
    )
