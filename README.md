# Tenfold

A finger counter for your webcam, with small games to come.

Work in progress: the app counts the raised fingers on up to two hands, 0 to 10, from a live,
mirrored camera picture. Raised fingers light up, folded ones are dim, and the total is shown at the
bottom. A closed hand is `0`; no hand is `—`.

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
| `S` | Hide or show the camera picture; the skeletons stay |
| `[` `]` | Less or more smoothing of the count |
| `F` | Full screen on or off |
| `V` | Mirror on or off |
| `C` | Next camera |
| `D` | Frame rate, hand detection time and other details |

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
