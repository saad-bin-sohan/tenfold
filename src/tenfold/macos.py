"""Fixes to OpenCV's macOS window, made through the Objective-C runtime.

OpenCV creates the window without a working close button, and macOS reports a minimised
window in the same way as a closed one.
"""

import ctypes
import logging
from collections.abc import Callable
from typing import Any

log = logging.getLogger("tenfold")

CLOSABLE = 1 << 1  # NSWindowStyleMaskClosable

GetClass = Callable[[bytes], Any]
Send = Callable[..., Any]


def _runtime() -> tuple[GetClass, Send]:
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]

    def send(
        receiver: Any,
        selector: str,
        result: Any = ctypes.c_void_p,
        argument: tuple[Any, Any] | None = None,
    ) -> Any:
        # Apple silicon needs objc_msgSend called with the exact signature of each method.
        types = [ctypes.c_void_p, ctypes.c_void_p]
        values = [receiver, objc.sel_registerName(selector.encode())]
        if argument is not None:
            types.append(argument[0])
            values.append(argument[1])
        return ctypes.CFUNCTYPE(result, *types)(("objc_msgSend", objc))(*values)

    return objc.objc_getClass, send


class MacWindow:
    def __init__(self, title: str, get_class: GetClass, send: Send) -> None:
        self._send = send
        app = send(get_class(b"NSApplication"), "sharedApplication")
        windows = send(app, "windows")
        for index in range(send(windows, "count", ctypes.c_ulong)):
            window = send(windows, "objectAtIndex:", argument=(ctypes.c_ulong, index))
            if send(send(window, "title"), "UTF8String", ctypes.c_char_p) == title.encode():
                break
        else:
            raise LookupError(f"no window titled {title!r}")
        self._window = window
        # Closing must not free a window that OpenCV still holds.
        send(window, "setReleasedWhenClosed:", None, (ctypes.c_bool, False))
        mask = send(window, "styleMask", ctypes.c_ulong)
        send(window, "setStyleMask:", None, (ctypes.c_ulong, mask | CLOSABLE))
        black = send(get_class(b"NSColor"), "blackColor")  # around the picture in full screen
        send(window, "setBackgroundColor:", None, (ctypes.c_void_p, black))

    def is_minimized(self) -> bool:
        return bool(self._send(self._window, "isMiniaturized", ctypes.c_bool))


def adjust_window(title: str) -> MacWindow | None:
    try:
        return MacWindow(title, *_runtime())
    except Exception as error:  # a missing close button must never stop the app
        log.warning("could not add the window's close button (Q still quits): %s", error)
        return None
