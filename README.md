# Tenfold

A finger counter for your webcam, with small games.

Work in progress: the app counts the raised fingers on up to two hands, 0 to 10, from a live,
mirrored camera picture. Raised fingers light up, folded ones are dim. A closed hand is `0`; no
hand is `—`.

## Run

You need [uv](https://docs.astral.sh/uv/) and either macOS 15 or later on Apple silicon, or
Windows 10/11 (x64 or ARM64).

```
uv run tenfold
```

The first run downloads Python and the libraries. On macOS, allow camera access for your terminal
when asked.

## Menu and games

The app opens on a menu. Hold up 1 to 4 fingers until the ring fills, or press the number.

1. **Count**: a card for each hand shows its count and which fingers are up, and the total is shown
   large at the bottom.
2. **Show me**: ten rounds. Hold up the number asked for and keep it there until the ring closes.
   You have 8 seconds, and a faster answer scores more. Your best score is kept.
3. **Math**: choose Easy (hold up 1) or Hard (2), then answer ten questions by holding up the result
   until the ring closes. For 0, show a closed fist. A wrong total costs nothing but time, and if
   time runs out you are shown the answer. Each level keeps its own best score.
   - Easy: two numbers from 0 to 5, added or taken away, 10 seconds.
   - Hard: three numbers from 0 to 10, 15 seconds. The answer is never more than 10.
4. **Rock Paper Scissors**: first to three rounds against the computer, using one hand. When "GO!"
   comes up, show rock (a closed hand), paper (four fingers up) or scissors (index and middle
   fingers up); the thumb does not matter. The computer chooses before the countdown begins, and
   its hand is drawn once yours has been read. A move that can't be read is played again. Ties do
   not count, and the matches you win and lose are kept.

After a choice, the same fingers choose nothing more until you change them or lower your hands. At
the end of a game, hold up 1 to play again or 2 for the menu.

## Keys

| Key | Action |
|---|---|
| `Q` or close the window | Quit |
| `M` or `Esc` | Back to the menu |
| `1`–`4` | Choose a mode on the menu, a level in Math, or an option at the end of a game |
| `Space` | Start a game or the next round at once, or play again |
| `H` | Show or hide the list of keys; a game waits meanwhile |
| `P` | Save a photo to `Pictures/Tenfold` in your home folder |
| `R` | Report a wrong count (Count mode) |
| `S` | Hide or show the camera picture; the skeletons stay |
| `[` `]` | Less or more smoothing of the count |
| `F` | Full screen on or off |
| `V` | Mirror on or off |
| `C` | Next camera |
| `D` | Frame rate, hand detection time, hand labels and the measurements behind each finger |

Mirroring, smoothing and the camera you switch to are remembered for next time.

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

`uv run tenfold doctor` checks the versions, the hand model (by loading and running it once) and the
camera.

## Development

```
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

## License

[MIT](LICENSE)
