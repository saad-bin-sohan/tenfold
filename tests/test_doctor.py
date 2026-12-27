from tenfold import config
from tenfold.camera import Camera, CameraError
from tenfold.doctor import model_problem, run_doctor


def mac_camera():
    return [Camera(0, "MacBook Air Camera")]


def test_healthy_without_a_camera():
    lines: list[str] = []
    assert run_doctor(camera=False, write=lines.append) == 0
    assert "  ok    hand model verified" in lines


def test_explains_a_missing_or_damaged_model(tmp_path):
    damaged = tmp_path / "damaged.task"
    damaged.write_bytes(b"not a model")
    for path, what in ((tmp_path / "missing.task", "missing"), (damaged, "checksum")):
        problem = model_problem(path)
        assert problem is not None
        assert what in problem
        assert config.MODEL_SHA256 in problem
        assert "curl" in problem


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
