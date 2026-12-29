import pytest

from tenfold.modes.dwell import Dwell


def feed(dwell: Dwell, total: int | None, start: float, end: float) -> list[tuple[float, int]]:
    """Show `total` ten times a second. Returns the time and value of each choice made."""
    made = []
    for tick in range(round((end - start) * 10) + 1):
        now = start + tick / 10
        if (chosen := dwell.update(total, now)) is not None:
            made.append((round(now, 1), chosen))
    return made


def test_a_total_held_long_enough_is_chosen_once():
    assert feed(Dwell(1.2, (1, 2, 3, 4)), 2, 0.0, 6.0) == [(1.2, 2)]


def test_the_ring_fills_while_the_total_is_held():
    dwell = Dwell(1.2, (1, 2))
    feed(dwell, 2, 0.0, 0.6)
    assert (dwell.held, dwell.progress) == (2, pytest.approx(0.5))


def test_another_total_starts_the_ring_again():
    dwell = Dwell(1.2, (1, 2))
    feed(dwell, 1, 0.0, 1.0)
    assert feed(dwell, 2, 1.1, 2.2) == []
    assert feed(dwell, 2, 2.3, 2.4) == [(2.3, 2)]


@pytest.mark.parametrize("total", [None, 0, 5, 10])
def test_only_the_offered_totals_choose(total):
    dwell = Dwell(1.2, (1, 2, 3, 4))
    assert feed(dwell, total, 0.0, 5.0) == []
    assert (dwell.held, dwell.progress) == (None, 0.0)


@pytest.mark.parametrize("between", [None, 0, 3])
def test_what_was_up_when_the_screen_opened_must_go_away_first(between):
    dwell = Dwell(1.2, (1, 2), blocked=2)
    assert feed(dwell, 2, 0.0, 5.0) == []
    assert dwell.progress == 0.0
    feed(dwell, between, 5.1, 5.2)
    assert feed(dwell, 2, 5.3, 7.0) == [(6.5, 2)]


def test_a_chosen_total_must_go_away_before_it_chooses_again():
    dwell = Dwell(1.2, (1, 2))
    assert feed(dwell, 1, 0.0, 10.0) == [(1.2, 1)]
    feed(dwell, None, 10.1, 10.2)
    assert feed(dwell, 1, 10.3, 12.0) == [(11.5, 1)]


def test_time_nobody_watched_does_not_count():
    dwell = Dwell(1.2, (1,))
    feed(dwell, 1, 0.0, 1.0)
    assert feed(dwell, 1, 8.0, 9.1) == []  # the screen was covered in between
    assert feed(dwell, 1, 9.2, 9.2) == [(9.2, 1)]
