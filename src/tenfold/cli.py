"""Command line."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from tenfold import __version__


def camera_number(value: str) -> int:
    number = int(value)  # argparse turns a ValueError into a usage message
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tenfold", description="Count fingers with your webcam.")
    parser.add_argument("--version", action="version", version=f"tenfold {__version__}")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=camera_number, metavar="N", help="use camera number N")
    source.add_argument("--video", type=Path, metavar="FILE", help="play a video file instead")
    parser.add_argument("--no-mirror", action="store_true", help="do not mirror the picture")
    parser.add_argument("--debug", action="store_true", help="show frame rate and extra messages")
    commands = parser.add_subparsers(dest="command", title="commands")
    doctor = commands.add_parser("doctor", help="check that everything needed is working")
    doctor.add_argument("--no-camera", action="store_true", help="skip the camera checks")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.video is not None and not args.video.is_file():
        parser.error(f"video file not found: {args.video}")
    logging.basicConfig(format="tenfold: %(message)s")
    logging.getLogger("tenfold").setLevel(logging.DEBUG if args.debug else logging.INFO)
    try:
        # Imported here so that --help does not wait for OpenCV to load.
        if args.command == "doctor":
            from tenfold.doctor import run_doctor

            return run_doctor(camera=not args.no_camera, debug=args.debug)
        from tenfold.app import run_app

        return run_app(
            camera_index=args.camera,
            video=args.video,
            mirror=not args.no_mirror,
            debug=args.debug,
        )
    except KeyboardInterrupt:
        return 130
