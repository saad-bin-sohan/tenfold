"""Strumming, tried on made-up paths of the fingertips."""

import pytest

from tenfold.music.strum import (
    GUITAR_STRINGS,
    UKULELE_STRINGS,
    FistMute,
    Strike,
    Strummer,
    Tip,
)

FRAME = 1 / 30
YS = GUITAR_STRINGS.ys
TOP = YS[0]


def move(strummer, ys, *, x=500.0, start=0.0, step=FRAME, key=0, plays=True) -> list[Strike]:
    """Take one fingertip through `ys`, a frame apart, and collect what it strikes."""
    strikes: list[Strike] = []
    for frame, y in enumerate(ys):
        strikes += strummer.update([Tip(key, x, y, plays)], start + frame * step)
    return strikes


def strings(strikes: list[Strike]) -> list[int]:
    return [strike.string for strike in strikes]


def test_the_six_strings_are_spaced_evenly():
    assert GUITAR_STRINGS.ys == pytest.approx((368.0, 400.8, 433.6, 466.4, 499.2, 532.0))


def test_a_downward_sweep_plays_the_strings_in_order_with_rising_delays():
    strikes = move(Strummer(GUITAR_STRINGS), [340, 560])
    assert strings(strikes) == [0, 1, 2, 3, 4, 5]
    # Each delay is the moment the fingertip passed that string, counted from the first.
    assert [s.delay for s in strikes] == pytest.approx([(y - TOP) / 220 * FRAME for y in YS])


def test_a_sweep_over_several_frames_plays_each_string_once():
    strikes = move(Strummer(GUITAR_STRINGS), range(340, 561, 20))
    assert strings(strikes) == [0, 1, 2, 3, 4, 5]
    assert all(0 <= s.delay < FRAME for s in strikes)


def test_an_upward_sweep_plays_them_the_other_way():
    strikes = move(Strummer(GUITAR_STRINGS), [560, 340])
    assert strings(strikes) == [5, 4, 3, 2, 1, 0]
    assert [s.delay for s in strikes] == sorted(s.delay for s in strikes)


@pytest.mark.parametrize(("step", "loudness"), [(8, 0.396), (40, 0.78), (100, 1.0)])
def test_a_faster_fingertip_plays_louder(step, loudness):
    (first,) = move(Strummer(GUITAR_STRINGS), [TOP - 4, TOP - 4 + step])[:1]
    assert first.loudness == pytest.approx(loudness)


def test_a_resting_hand_that_jitters_plays_nothing():
    jitter = [TOP - 1.5, TOP + 1.5] * 30
    assert move(Strummer(GUITAR_STRINGS), jitter) == []


def test_a_string_is_struck_again_only_after_the_fingertip_has_left_it():
    strummer = Strummer(GUITAR_STRINGS)
    assert strings(move(strummer, [TOP - 15, TOP + 5])) == [0]
    wobble = [TOP - 6, TOP + 8] * 10  # crosses it again and again without getting away
    assert move(strummer, wobble, start=1.0) == []
    assert strings(move(strummer, [TOP + 8, TOP + 20, TOP - 15], start=1.7)) == [0]


def test_a_string_cannot_sound_twice_within_90_ms():
    def down_and_back(frames_below: int) -> list[int]:
        below = [TOP + 12 + 0.5 * (frame % 2) for frame in range(frames_below)]  # never still
        return strings(move(Strummer(GUITAR_STRINGS), [TOP - 12, TOP + 12, *below, TOP - 12]))

    assert down_and_back(1) == [0]  # 67 ms after the first strike
    assert down_and_back(2) == [0, 0]  # 100 ms after it


def test_a_position_older_than_a_tenth_of_a_second_starts_no_movement():
    strummer = Strummer(GUITAR_STRINGS)
    # A hand that went missing keeps its last position, then turns up elsewhere.
    held = [300] * 8
    assert move(strummer, [*held, 450]) == []
    assert strings(move(strummer, [520], start=9 * FRAME)) == [3, 4]  # moving again, it plays


def test_a_jump_across_half_the_picture_plays_nothing():
    assert move(Strummer(GUITAR_STRINGS), [200, 600]) == []


def test_strings_end_where_they_are_drawn():
    assert move(Strummer(GUITAR_STRINGS), [340, 560], x=GUITAR_STRINGS.right + 1) == []
    assert move(Strummer(GUITAR_STRINGS), [340, 560], x=-1) == []
    assert len(move(Strummer(GUITAR_STRINGS), [340, 560], x=GUITAR_STRINGS.right)) == 6


def test_a_folded_finger_plays_nothing_but_is_followed():
    strummer = Strummer(GUITAR_STRINGS)
    assert move(strummer, [340, 380], plays=False) == []
    assert strings(move(strummer, [420], start=2 * FRAME)) == [1]  # raised, it plays at once


def test_a_fingertip_that_was_gone_starts_afresh():
    strummer = Strummer(GUITAR_STRINGS)
    move(strummer, [340])
    strummer.update([], FRAME)
    assert move(strummer, [560], start=2 * FRAME) == []


def test_strikes_less_than_150_ms_apart_are_one_stroke():
    strummer = Strummer(GUITAR_STRINGS)
    down = move(strummer, range(340, 561, 20))
    assert [s.new_stroke for s in down] == [True, False, False, False, False, False]
    up = move(strummer, [561, 340], start=1.0)  # 561: a real hand is never exactly still
    assert [s.new_stroke for s in up] == [True, False, False, False, False, False]


def sweep_hand(strummer, ys, *, start=0.0) -> list[int]:
    """Take an open hand, its fingertips 40 px apart, through `ys`, and count the strikes."""
    strikes: list[Strike] = []
    for frame, y in enumerate(ys):
        tips = [Tip(finger, 500 + finger, y + 40 * finger) for finger in range(4)]
        strikes += strummer.update(tips, start + frame * FRAME)
    return strings(strikes)


@pytest.mark.parametrize("speed", [10, 13, 25, 50])  # pixels per frame
def test_the_fingers_of_an_open_hand_make_one_strum(speed):
    # The last fingertip reaches a string up to half a second after the first.
    assert sorted(sweep_hand(Strummer(GUITAR_STRINGS), range(200, 561, speed))) == [*range(6)]


def test_turning_back_strums_again():
    strummer = Strummer(GUITAR_STRINGS)
    down = [*range(200, 561, 20)]
    up = [*range(559, 199, -20)]
    assert sorted(sweep_hand(strummer, [*down, *up, *down])) == sorted([*range(6)] * 3)


def test_a_second_strum_after_a_pause_plays_again():
    strummer = Strummer(GUITAR_STRINGS)
    assert len(sweep_hand(strummer, range(200, 561, 20))) == 6
    # Lifted out of the way of the strings, then down again.
    strummer.update([], 1.0)
    assert len(sweep_hand(strummer, range(201, 561, 20), start=1.1)) == 6


def test_the_ukulele_has_four_strings_40_px_apart():
    assert UKULELE_STRINGS.ys == (390.0, 430.0, 470.0, 510.0)
    assert strings(move(Strummer(UKULELE_STRINGS), [370, 530])) == [0, 1, 2, 3]


def test_mirrored_strings_are_played_on_the_other_side():
    mirrored = GUITAR_STRINGS.mirrored()
    assert (mirrored.left, mirrored.right, mirrored.ys) == (280.0, 1280.0, YS)
    assert mirrored.mirrored() == GUITAR_STRINGS
    assert len(move(Strummer(mirrored), [340, 560], x=1200)) == 6
    assert move(Strummer(mirrored), [340, 560], x=200) == []


def test_near_the_strings_means_within_the_margin_of_their_band():
    assert GUITAR_STRINGS.near(500, 450, 60)
    assert GUITAR_STRINGS.near(-60, TOP - 60, 60)
    assert not GUITAR_STRINGS.near(-61, TOP, 60)
    assert not GUITAR_STRINGS.near(500, YS[-1] + 61, 60)


def test_a_fist_mutes_once_when_it_has_rested_150_ms():
    mute = FistMute()
    times = [0.0, 0.1, 0.149, 0.15, 0.2, 1.0]
    assert [mute.update(True, t) for t in times] == [False, False, False, True, False, False]
    assert not mute.update(False, 1.1)  # gone, so the next visit counts afresh
    assert [mute.update(True, t) for t in (2.0, 2.1, 2.2)] == [False, False, True]


def test_a_fist_passing_over_the_strings_does_not_mute():
    mute = FistMute()
    seen = [True, True, True, False, True, True, True, False]
    assert not any(mute.update(there, frame * FRAME) for frame, there in enumerate(seen))
