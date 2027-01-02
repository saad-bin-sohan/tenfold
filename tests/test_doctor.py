from tenfold.camera import Camera, CameraError
from tenfold.doctor import run_doctor


def mac_camera():
    return [Camera(0, "MacBook Air Camera")]


def test_healthy_without_a_camera():
    lines: list[str] = []
    assert run_doctor(camera=False, write=lines.append) == 0
    assert "  ok    hand model verified" in lines
    assert "  ok    hand tracking runs on a blank frame" in lines


def test_fails_when_hand_tracking_cannot_run():
    def load(**options):
        raise OSError("library not loaded")

    lines: list[str] = []
    assert run_doctor(camera=False, write=lines.append, load_detector=load) == 1
    assert "  FAIL  hand tracking does not run: OSError: library not loaded" in lines


def test_reads_one_frame_from_the_camera(opener):
    def open_with_a_frame(camera):
        source = opener(camera)
        source.push()
        return source

    lines: list[str] = []
    code = run_doctor(write=lines.append, find=mac_camera, open_source=open_with_a_frame)
    assert code == 0
    assert "received a 1280 x 720 frame" in "\n".join(lines)
    assert opener.sources[0].closed


def test_fails_when_the_camera_cannot_be_opened(opener):
    opener.errors = [CameraError("MacBook Air Camera: access is denied", denied=True)]
    lines: list[str] = []
    assert run_doctor(write=lines.append, find=mac_camera, open_source=opener) == 1
    assert "access is denied" in "\n".join(lines)


def test_fails_when_there_is_no_camera():
    lines: list[str] = []
    assert run_doctor(write=lines.append, find=list) == 1
    assert "  FAIL  cameras: none" in lines


def test_names_the_sound_output():
    lines: list[str] = []
    assert run_doctor(camera=False, write=lines.append, find_output=lambda: "MacBook Speakers") == 0
    assert "  ok    sound output: MacBook Speakers" in lines


def test_a_missing_sound_output_is_a_warning_not_a_failure():
    def none_here():
        raise OSError("PortAudio library not found")

    lines: list[str] = []
    assert run_doctor(camera=False, write=lines.append, find_output=none_here) == 0
    assert "  warn  no sound output: OSError: PortAudio library not found" in lines
    assert lines[-1] == "All checks passed."
