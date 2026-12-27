import pytest

from tenfold.cli import build_parser, main


def test_defaults():
    args = build_parser().parse_args([])
    assert (args.command, args.camera, args.video) == (None, None, None)
    assert not args.no_mirror
    assert not args.debug


def test_doctor_command():
    args = build_parser().parse_args(["doctor", "--no-camera"])
    assert args.command == "doctor"
    assert args.no_camera


@pytest.mark.parametrize(
    "argv", [["--camera", "-1"], ["--camera", "one"], ["--camera", "0", "--video", "a.mp4"]]
)
def test_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_missing_video_is_reported(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--video", "no-such-file.mp4"])
    assert stop.value.code == 2
    assert "video file not found" in capsys.readouterr().err


def test_options_reach_the_app(monkeypatch):
    seen = {}
    monkeypatch.setattr("tenfold.app.run_app", lambda **options: seen.update(options) or 0)
    assert main(["--camera", "1", "--no-mirror", "--debug"]) == 0
    assert seen == {"camera_index": 1, "video": None, "mirror": False, "debug": True}
