"""What native libraries print straight to the terminal, past Python."""

import contextlib
import os
import sys
import tempfile
from collections.abc import Generator


@contextlib.contextmanager
def captured_stderr() -> Generator[bytearray]:
    """Collect what is written to file descriptor 2 inside the block instead of showing it.

    The bytearray is filled when the block ends, however it ends.
    """
    said = bytearray()
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as sink:
        os.dup2(sink.fileno(), 2)
        try:
            yield said
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            sink.seek(0)
            said += sink.read()
