"""The chords of the guitar and the ukulele, and how a hand picks one."""

from collections.abc import Sequence

MUTE = "mute"

# The chord picked by the number of fingers held up, 0 to 5. A fist silences the strings.
BY_FINGERS = (MUTE, "C", "G", "Am", "F", "Dm")

# A chord's MIDI note on each string, the top one on screen first. None: that string is not played.
Voicings = dict[str, tuple[int | None, ...]]

# Six strings, the low one at the top.
GUITAR: Voicings = {
    "C": (None, 48, 52, 55, 60, 64),
    "G": (43, 47, 50, 55, 59, 67),
    "Am": (None, 45, 52, 57, 60, 64),
    "F": (41, 48, 53, 57, 60, 65),
    "Dm": (None, None, 50, 57, 62, 65),
    "D": (None, None, 50, 57, 62, 66),
    "E": (40, 47, 52, 56, 59, 64),
}
# Four strings tuned G4 C4 E4 A4 from the top: the first is tuned high, not low.
UKULELE: Voicings = {
    "C": (67, 60, 64, 72),
    "G": (67, 62, 67, 71),
    "Am": (69, 60, 64, 69),
    "F": (69, 60, 65, 69),
    "Dm": (69, 62, 65, 69),
    "D": (69, 62, 66, 69),
    "E": (68, 64, 64, 71),
}


def twin(voicing: Sequence[int | None], string: int) -> int:
    """How many strings above this one play the same note."""
    return voicing[:string].count(voicing[string])
