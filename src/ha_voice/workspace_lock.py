"""A cross-process lock for one response workspace.

Several processes (a Studio and any number of agent CLI runs) may work on one
workspace at once. Each holds a per-process ``threading.RLock`` and then an OS
file lock on ``workspace.lock``. Neither OS lock is reentrant per thread, so the
file lock is taken once per outermost block and a depth counter covers nesting.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time

BUSY_MESSAGE = "The workspace is busy; try again"
_POLL_SECONDS = 0.01

if os.name == "nt":
    import msvcrt

    def _try_lock(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class WorkspaceLock:
    """Per-process ``RLock`` plus an exclusive file lock, reentrant within a thread.

    Raises ``ValueError(BUSY_MESSAGE)`` when either cannot be taken within
    ``timeout`` seconds. Separate instances on one file exclude each other, even
    within one process.
    """

    def __init__(self, path: Path, timeout: float = 10.0) -> None:
        self.path = Path(path)
        self.timeout = timeout
        self._thread_lock = threading.RLock()
        self._depth = 0
        self._fd: int | None = None

    @property
    def depth(self) -> int:
        """How deeply the calling thread holds the lock (0 when another thread does)."""
        if not self._thread_lock._is_owned():  # type: ignore[attr-defined]
            return 0
        return self._depth

    def held(self) -> bool:
        return self.depth > 0

    def acquire(self, timeout: float | None = None) -> None:
        timeout = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + timeout
        if not self._thread_lock.acquire(timeout=max(timeout, 0)):
            raise ValueError(BUSY_MESSAGE)
        if self._depth:
            self._depth += 1
            return
        try:
            self._acquire_file(deadline)
        except BaseException:
            self._thread_lock.release()
            raise
        self._depth = 1

    def _acquire_file(self, deadline: float) -> None:
        if self._fd is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
        while not _try_lock(self._fd):
            if time.monotonic() >= deadline:
                raise ValueError(BUSY_MESSAGE)
            time.sleep(_POLL_SECONDS)

    def release(self) -> None:
        if not self._thread_lock._is_owned():  # type: ignore[attr-defined]
            raise RuntimeError("The workspace lock is not held by this thread")
        self._depth -= 1
        try:
            if self._depth == 0 and self._fd is not None:
                _unlock(self._fd)
        finally:
            self._thread_lock.release()

    def close(self) -> None:
        """Close the lock file handle (the lock must not be held)."""
        with self._thread_lock:
            if self._depth == 0 and self._fd is not None:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> "WorkspaceLock":
        self.acquire()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()
