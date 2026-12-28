"""Saved reports of wrong counts are replayed here.

To turn a report into a test, copy its file into `fixtures/reports/`.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from tenfold import reports
from tenfold.detector import HandObservation
from tenfold.tracking import HandState, TrackedHand

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = json.loads((FIXTURES / "golden_hands.json").read_text("utf-8"))["cases"]


def snapshot_of(*cases: dict) -> reports.Snapshot:
    hands = tuple(
        TrackedHand(
            number,
            "Left" if number == 0 else "Right",
            HandObservation(
                "Right",
                0.75,
                np.array(case["image_px"], float),
                np.array(case["world_m"], float),
            ),
            (False, False, False, False, False),  # what a stuck screen might have shown
        )
        for number, case in enumerate(cases)
    )
    return reports.Snapshot(HandState(hands), (1280, 720), "strong")


def test_a_saved_report_counts_the_same_again(tmp_path):
    when = datetime(2026, 1, 2, 3, 4, 5).astimezone()
    for first, second in zip(GOLDEN[::2], GOLDEN[1::2], strict=True):
        fingers_up = sum(first["expected_fingers"]) + sum(second["expected_fingers"])
        report = reports.build(snapshot_of(first, second), fingers_up, when)
        path = reports.save(report, tmp_path, when)
        replayed = json.loads(path.read_text("utf-8"))
        assert reports.raw_total(replayed) == fingers_up, (first["id"], second["id"])
    assert (tmp_path / "report-20260102-030405.json").is_file()


def test_a_report_says_what_was_shown_and_what_was_measured():
    case = GOLDEN[0]
    report = reports.build(snapshot_of(case), 7, datetime(2026, 1, 2).astimezone())
    assert report["app_version"]
    assert report["platform"]
    assert report["time"].startswith("2026-01-02T00:00:00")
    assert (report["expected_total"], report["shown_total"]) == (7, 0)
    assert (report["frame_size"], report["smoothing"]) == ([1280, 720], "strong")
    [hand] = report["hands"]
    assert (hand["side"], hand["handedness"], hand["handedness_score"]) == ("Left", "Right", 0.75)
    assert hand["raw"] == [bool(state) for state in case["expected_fingers"]]
    assert hand["stable"] == [False] * 5
    assert abs(hand["thumb_probability"] - case["thumb_probability"]) < 0.001
    assert len(hand["finger_ratios"]) == 4


def test_reports_from_real_use():
    wrong = []
    for path in sorted((FIXTURES / "reports").glob("*.json")):
        report = json.loads(path.read_text("utf-8"))
        counted = reports.raw_total(report)
        if counted != report["expected_total"]:
            wrong.append(
                f"{path.name}: counted {counted}, expected {report['expected_total']} "
                f"({len(report['hands'])} hand(s) in the report)"
            )
    assert not wrong, "\n".join(wrong)
