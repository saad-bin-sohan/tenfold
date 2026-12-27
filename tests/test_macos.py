import ctypes
import sys

import pytest

from tenfold import macos


def fake_runtime(titles: list[bytes]):
    changes: dict[str, tuple[object, object]] = {}
    answers = {
        "sharedApplication": "app",
        "windows": "windows",
        "count": len(titles),
        "styleMask": 9,
        "isMiniaturized": True,
        "blackColor": "black",
    }

    def send(receiver, selector, result=None, argument: tuple[object, object] | None = None):
        if selector == "objectAtIndex:":
            assert argument is not None
            return argument[1]
        if selector == "title":
            return ("title", receiver)
        if selector == "UTF8String":
            return titles[receiver[1]]
        if argument is not None:
            changes[selector] = (receiver, argument[1])
        return answers.get(selector)

    return (lambda name: name), send, changes


def test_gives_the_opencv_window_a_close_button():
    get_class, send, changes = fake_runtime([b"Other", b"Tenfold"])
    window = macos.MacWindow("Tenfold", get_class, send)
    assert changes["setStyleMask:"] == (1, 9 | macos.CLOSABLE)
    assert changes["setReleasedWhenClosed:"] == (1, False)
    assert window.is_minimized()


def test_window_that_cannot_be_found():
    get_class, send, _ = fake_runtime([b"Other"])
    with pytest.raises(LookupError):
        macos.MacWindow("Tenfold", get_class, send)


def test_a_failure_is_reported_and_not_raised(monkeypatch, caplog):
    def broken():
        raise OSError("no runtime here")

    monkeypatch.setattr(macos, "_runtime", broken)
    assert macos.adjust_window("Tenfold") is None
    assert "no runtime here" in caplog.text


@pytest.mark.skipif(sys.platform != "darwin", reason="needs the Objective-C runtime")
def test_runtime_calls_work_on_a_real_mac():
    import cv2  # noqa: F401  (loads the Apple frameworks)

    get_class, send = macos._runtime()
    number = send(get_class(b"NSNumber"), "numberWithUnsignedLong:", argument=(ctypes.c_ulong, 42))
    assert send(number, "unsignedLongValue", ctypes.c_ulong) == 42
    text = send(
        get_class(b"NSString"), "stringWithUTF8String:", argument=(ctypes.c_char_p, b"Tenfold")
    )
    assert send(text, "UTF8String", ctypes.c_char_p) == b"Tenfold"
