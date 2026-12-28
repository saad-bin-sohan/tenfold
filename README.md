# Tenfold

A finger counter for your webcam, with small games to come.

Work in progress: the app counts the raised fingers on up to two hands, 0 to 10, from a live,
mirrored camera picture. A card for each hand shows its count and which fingers are up, and the
total is shown large at the bottom. Raised fingers light up, folded ones are dim. A closed hand is
`0`; no hand is `—`.

## Run

You need [uv](https://docs.astral.sh/uv/) and either macOS 15 or later on Apple silicon, or
Windows 10/11 (x64 or ARM64).

```
uv run tenfold
```

The first run downloads Python and the libraries. On macOS, allow camera access for your terminal
when asked.

## Keys

| Key | Action |
|---|---|
| `Q` or close the window | Quit |
| `H` | Show or hide the list of keys |
| `P` | Save a photo to `Pictures/Tenfold` in your home folder |
| `R` | Report a wrong count |
| `S` | Hide or show the camera picture; the skeletons stay |
| `[` `]` | Less or more smoothing of the count |
| `F` | Full screen on or off |
| `V` | Mirror on or off |
| `C` | Next camera |
| `D` | Frame rate, hand detection time, hand labels and the measurements behind each finger |

Mirroring, smoothing and the camera you switch to are remembered for next time.

## Reporting a wrong count

Press `R`, type the correct total and press Enter. This saves a small file in `reports/`, under the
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
