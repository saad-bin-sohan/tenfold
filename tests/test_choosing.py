import cv2
import pytest

from tenfold.camera import (
    Camera,
    camera_by_index,
    choose_camera,
    find_cameras,
    next_camera,
)


def cameras(*names: str) -> list[Camera]:
    return [Camera(index, name) for index, name in enumerate(names)]


@pytest.mark.parametrize(
    ("names", "chosen"),
    [
        (("Sam’s iPhone Camera", "MacBook Air Camera"), "MacBook Air Camera"),
        (("USB Webcam", "FaceTime HD Camera"), "FaceTime HD Camera"),
        (("MacBook Air Desk View Camera", "MacBook Air Camera"), "MacBook Air Camera"),
        (("Sam’s iPhone Camera", "iPad Camera", "USB Webcam"), "USB Webcam"),
        (("USB Webcam", "Other Webcam"), "USB Webcam"),
        (("Sam’s iPhone Camera", "Sam’s iPhone Desk View Camera"), "Sam’s iPhone Camera"),
    ],
)
def test_built_in_camera_first_and_phones_last(names, chosen):
    camera = choose_camera(cameras(*names))
    assert camera is not None
    assert camera.name == chosen


def test_saved_camera_wins_and_a_missing_one_is_ignored():
    found = cameras("MacBook Air Camera", "Sam’s iPhone Camera")
    assert choose_camera(found, "Sam’s iPhone Camera") == found[1]
    assert choose_camera(found, "Unplugged Webcam") == found[0]


def test_no_cameras():
    assert choose_camera([]) is None
    assert next_camera([], None) is None


def test_next_camera_cycles_through_all_of_them():
    found = cameras("MacBook Air Camera", "Sam’s iPhone Camera", "USB Webcam")
    assert next_camera(found, found[0]) == found[1]
    assert next_camera(found, found[2]) == found[0]
    assert next_camera(found, None) == found[0]


def test_next_camera_copes_with_new_numbers_and_twin_models():
    plugged_in = cameras("USB Webcam", "MacBook Air Camera", "Other Webcam")
    assert next_camera(plugged_in, Camera(0, "MacBook Air Camera")) == plugged_in[2]
    twins = cameras("USB Webcam", "USB Webcam", "Other Webcam")
    assert next_camera(twins, twins[1]) == twins[2]


def test_second_windows_backend_is_matched_by_name():
    found = find_cameras(
        [
            (cv2.CAP_DSHOW, [(0, "Built-in"), (1, "USB")]),
            (cv2.CAP_MSMF, [(0, "USB"), (1, "Built-in")]),
        ]
    )
    assert [c.name for c in found] == ["Built-in", "USB"]
    assert found[0].sources == ((cv2.CAP_DSHOW, 0), (cv2.CAP_MSMF, 1))


def test_cameras_of_one_model_keep_apart_in_the_second_backend():
    found = find_cameras(
        [
            (cv2.CAP_DSHOW, [(0, "Virtual"), (1, "USB"), (2, "USB")]),
            (cv2.CAP_MSMF, [(0, "USB"), (1, "USB")]),
        ]
    )
    assert [c.sources[1] for c in found[1:]] == [(cv2.CAP_MSMF, 0), (cv2.CAP_MSMF, 1)]


def test_backend_order_is_kept_when_only_the_second_one_lists_cameras():
    found = find_cameras([(cv2.CAP_DSHOW, []), (cv2.CAP_MSMF, [(0, "")])])
    assert found == [Camera(0, "Camera 0", ((cv2.CAP_DSHOW, 0), (cv2.CAP_MSMF, 0)))]


def test_camera_number_from_the_command_line():
    found = cameras("Sam’s iPhone Camera", "MacBook Air Camera")
    assert camera_by_index(found, 0) == found[0]
    unlisted = camera_by_index(found, 5, "darwin")
    assert unlisted.sources == ((cv2.CAP_AVFOUNDATION, 5),)
