"""Process-wide filesystem locks for the project's local scripts."""

import errno
import os
import time


def lock_exclusive(handle, *, wait=False):
    """Hold an exclusive lock until the caller closes this writable handle."""
    if os.name != "nt":
        import fcntl

        flags = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(handle, flags)
        return

    import msvcrt

    # A fixed byte coordinates all Windows callers, including on an empty file.
    position = handle.tell()
    handle.seek(0)
    try:
        while True:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if not wait:
                    raise BlockingIOError(errno.EAGAIN, "Lock is already held", handle.name) from exc
                time.sleep(.1)
    finally:
        handle.seek(position)
