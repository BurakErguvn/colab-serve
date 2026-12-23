"""Records of the Colab sessions that colab-serve has created on this computer.

Every session has one file. The process that owns the session keeps the file locked, and the
system drops that lock when the process ends, however it ends. So a record that can be locked
belongs to a session that nobody manages any more, and a session without a record is not ours.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote

logger = logging.getLogger(__name__)

# expanduser() raises RuntimeError if there is no home directory.
_UNUSABLE = (OSError, RuntimeError)


def _sync(path: Path) -> None:
    """Make a new directory entry survive a power failure, where the file system can do that."""
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class _SessionRecords:
    """The records in one directory, and the locks that this process holds on them.

    Disk access may block, so it happens in a thread. There is only one, and a requested
    operation always runs: the order of the calls holds even if a caller is cancelled.
    """

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._held: dict[str, int] = {}  # session name -> locked file; used by the thread only
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="colab-serve-records")

    async def create(self, name: str) -> None:
        """Create and lock an unfinished record. A failure is only logged."""
        await self._run(self._create, name)

    async def complete(self, name: str, content: bytes) -> None:
        """Write the content of a record that this process holds. A failure is only logged."""
        await self._run(self._write, name, content)

    async def claim(self, names: Iterable[str]) -> dict[str, bytes]:
        """Lock the records that exist and belong to nobody, and return their contents."""
        claimed: dict[str, bytes] = {}
        try:
            await self._run(self._claim, list(names), claimed)
        except asyncio.CancelledError:
            # The caller never learns about these, so leave them to the next search.
            await self._run(self._release, claimed)
            raise
        return claimed

    async def existing(self, names: Iterable[str]) -> set[str]:
        """Return the names that have a record, whoever holds it."""
        found: set[str] = set()
        await self._run(self._find, list(names), found)
        return found

    async def release(self, name: str) -> None:
        """Unlock a record but keep it: the session may still be running."""
        await self._run(self._release, [name])

    async def discard(self, name: str) -> None:
        """Delete the record of a session that no longer exists."""
        await self._run(self._discard, name)

    async def _run(self, operation: Callable[..., None], *args: Any) -> None:
        # Without the shield, cancelling the caller would drop an operation that has not started.
        await asyncio.shield(asyncio.wrap_future(self._thread.submit(operation, *args)))

    # --- In the thread -----------------------------------------------------------------------

    def _path(self, name: str) -> Path:
        return self._directory.expanduser() / f"{quote(name, safe='')}.json"

    def _create(self, name: str) -> None:
        fd: int | None = None
        try:
            path = self._path(name)
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.fchmod(fd, 0o600)
            os.ftruncate(fd, 0)
        except _UNUSABLE as exc:
            if fd is not None:
                os.close(fd)
            logger.warning(
                "Could not record Colab session %s in %s: %s. If colab-serve crashes, it will "
                "not find this session again.",
                name,
                self._directory,
                exc,
            )
            return
        self._held[name] = fd
        _sync(path.parent)

    def _write(self, name: str, content: bytes) -> None:
        fd = self._held.get(name)
        if fd is None:
            return
        try:
            with open(fd, "r+b", closefd=False) as file:
                file.seek(0)
                file.truncate()
                file.write(content)
                file.flush()
                os.fsync(fd)
        except OSError as exc:
            logger.warning("Could not complete the record of Colab session %s: %s", name, exc)

    def _lock_existing(self, name: str) -> int | None:
        try:
            path = self._path(name)
            fd = os.open(path, os.O_RDWR)
        except _UNUSABLE:
            return None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # The owner may have deleted the record between our open() and flock().
            if os.path.samestat(os.fstat(fd), os.stat(path)):
                return fd
        except OSError:
            pass
        os.close(fd)
        return None

    def _claim(self, names: list[str], claimed: dict[str, bytes]) -> None:
        for name in names:
            if name in self._held or (fd := self._lock_existing(name)) is None:
                continue
            self._held[name] = fd
            claimed[name] = b""  # what an unreadable record counts as
            with contextlib.suppress(OSError), open(fd, "rb", closefd=False) as file:
                claimed[name] = file.read()

    def _find(self, names: list[str], found: set[str]) -> None:
        with contextlib.suppress(*_UNUSABLE):
            found.update(name for name in names if self._path(name).exists())

    def _release(self, names: Iterable[str]) -> None:
        for name in names:
            fd = self._held.pop(name, None)
            if fd is not None:
                # Closing alone keeps the lock while a child process is just being started.
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def _discard(self, name: str) -> None:
        if name not in self._held:
            fd = self._lock_existing(name)
            if fd is None:
                return
            self._held[name] = fd
        try:
            self._path(name).unlink(missing_ok=True)
        except _UNUSABLE as exc:
            logger.warning("Could not delete the record of Colab session %s: %s", name, exc)
        self._release([name])
