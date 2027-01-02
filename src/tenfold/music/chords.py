"""The chords of the guitar, and how a hand picks one."""

MUTE = "mute"

# The chord picked by the number of fingers held up, 0 to 5. A fist silences the strings.
BY_FINGERS = (MUTE, "C", "G", "Am", "F", "Dm")

# MIDI notes of the six strings, low string first, which is the top one on screen.
# None: that string is not played in this chord.
GUITAR: dict[str, tuple[int | None, ...]] = {
    "C": (None, 48, 52, 55, 60, 64),
    "G": (43, 47, 50, 55, 59, 67),
    "Am": (None, 45, 52, 57, 60, 64),
    "F": (41, 48, 53, 57, 60, 65),
    "Dm": (None, None, 50, 57, 62, 65),
    "D": (None, None, 50, 57, 62, 66),
    "E": (40, 47, 52, 56, 59, 64),
}
