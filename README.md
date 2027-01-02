# Tenfold

A finger counter for your webcam, with small games, and a guitar and a ukulele you play in the air.
It counts the raised fingers on up to two hands, 0 to 10, from a live, mirrored picture. Raised fingers light up
and folded ones are dim. A closed hand is `0`; no hand is `—`.

## Install and run

You need a webcam, [Git](https://git-scm.com/downloads), and either macOS 15 or later on Apple
silicon, or Windows 10/11 (x64 or ARM64). Windows is checked by automated tests, not yet on a
physical webcam.

1. Install [uv](https://docs.astral.sh/uv/).

   macOS, in Terminal:

   ```
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Windows, in PowerShell:

   ```
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Open a new terminal window, then get Tenfold and start it:

   ```
   git clone https://github.com/saad-bin-sohan/tenfold.git
   cd tenfold
   uv run tenfold
   ```

The first run downloads Python and the libraries. On macOS, allow camera access for your terminal
when asked. If something does not work, `uv run tenfold doctor` checks each part and says what is
wrong.

## Menu, games and music

The app opens on a menu of three cards: Count, Games and Music. Hold up that many fingers until the
ring fills, or press the number. Games and Music open menus of their own, chosen in the same way.
Those menus, Math's choice of level and the instruments have a **Back** button in the bottom-right corner:
hold your index or middle fingertip, or your wrist, on it to go up a level.

**Count**: a card for each hand shows its count and which fingers are up, and the total is shown
large at the bottom.

**Games**

1. **Show me**: ten rounds. Hold up the number asked for and keep it there until the ring closes.
   You have 8 seconds, and a faster answer scores more. Your best score is kept.
2. **Math**: choose Easy (hold up 1) or Hard (2), then answer ten questions by holding up the result
   until the ring closes. For 0, show a closed fist. A wrong total costs nothing but time, and if
   time runs out you are shown the answer. Each level keeps its own best score.
   - Easy: two numbers from 0 to 5, added or taken away, 10 seconds.
   - Hard: three numbers from 0 to 10, 15 seconds. The answer is never more than 10.
3. **Rock Paper Scissors**: first to three rounds against the computer, using one hand. When "GO!"
   comes up, show rock (a closed hand), paper (four fingers up) or scissors (index and middle
   fingers up); the thumb does not matter. The computer chooses before the countdown begins, and
   its hand is drawn once yours has been read. A move that can't be read is played again. Ties do
   not count, and the matches you win and lose are kept.

**Music**

1. **Guitar**: choose steel strings (hold up 1) or nylon (2), then play six of them.
2. **Ukulele**: four strings, tuned G C E A with the G high.

Every sound is synthesised on your computer. One hand picks the chord by how many fingers it holds
up: 1 is C, 2 is G, 3 is Am, 4 is F, 5 is Dm, and a fist mutes the strings. With no such hand in view
the last chord stays. The other hand strums: move its raised fingertips across the strings, faster
for louder. Point with one finger to pluck a single string, or rest a fist on the strings to stop
them. The left hand picks the chords and the right one strums until you press `L`, which swaps them
and turns the instrument round.

The other instruments are still to come.

After a choice, the same fingers choose nothing more until you change them or lower your hands. At
the end of a game, hold up 1 to play again or 2 for the menu.

## Keys

| Key | Action |
|---|---|
| `Q` or close the window | Quit |
| `M` | Back to the start menu |
| `Esc` | Up one level |
| `1`–`5` | Choose a card on a menu, a level in Math, the guitar's strings, or an option at the end of a game |
| `Space` | Start a game or the next round at once, or play again |
| `H` | Show or hide the list of keys; a game waits meanwhile |
| `P` | Save a photo to `Pictures/Tenfold` in your home folder |
| `R` | Report a wrong count (Count mode) |
| `S` | Hide or show the camera picture; the skeletons stay |
| `[` `]` | Less or more smoothing of the count |
| `-` `=` | Volume down or up |
| `G` | Steel or nylon strings (guitar) |
| `L` | Swap the strumming hand (guitar and ukulele) |
| `F` | Full screen on or off |
| `V` | Mirror on or off |
| `C` | Next camera |
| `D` | Frame rate, hand detection time, hand labels and the measurements behind each finger |

Mirroring, smoothing, volume, the guitar's strings, the strumming hand and the camera you switch to
are remembered for next time.

## Reporting a wrong count

In Count mode, press `R`, type the correct total and press Enter. This saves a small file in `reports/`, under the
folder you started the app from. It holds the positions of 21 points on each hand and what was
counted, never a picture. If reaching for the key spoiled your pose, press `R` again: you then get
three seconds to hold it. A report copied into `tests/fixtures/reports/` becomes a test.

## Options

| Option | Meaning |
|---|---|
| `--camera N` | Use camera number N |
| `--no-mirror` | Start without mirroring |
| `--video FILE` | Play a video file instead of using the camera |
| `--debug` | Show the details overlay and more messages |

`uv run tenfold doctor` checks the versions, the hand model (by loading and running it once), names
the sound output and tries the camera. If there is no sound, the terminal and `doctor` say why.

## Development

```
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

## How counting works

- Google's MediaPipe finds 21 points on each hand, in the picture and in 3D.
- An index, middle, ring or little finger is raised when its tip reaches clearly farther from the
  wrist than its middle joint does.
- A thumb moves across the palm, so that test does not suit it. A very small neural network judges
  nine measurements of its shape, with one extra rule for a flat open hand.
- Each hand is followed from frame to frame, left or right is decided by a vote, and a finger
  changes only when most of the latest readings agree. `[` and `]` make that quicker or steadier.

## Privacy

Tenfold processes video on your computer and uploads nothing. Nothing from the camera is saved
unless you press `P` (a photo) or `R` (a report of hand positions, with no picture). Your settings,
best scores and match record are kept in a small file on your computer. Google's MediaPipe, which
does the hand tracking, sends anonymous performance and usage metrics to Google.

## Credits

- Hand tracking: [MediaPipe](https://github.com/google-ai-edge/mediapipe). The hand landmarker
  model in `src/tenfold/assets/` is Google's, under Apache-2.0
  ([licence text](src/tenfold/assets/LICENSE-APACHE.txt)).
- Camera, windows and drawing: [OpenCV](https://opencv.org/).
- Thumb calibration and test data come from two Apache-2.0 sources: the
  [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset) and
  [hand-gesture-recognition-mediapipe](https://github.com/kinivi/hand-gesture-recognition-mediapipe).

## License

[MIT](LICENSE).
