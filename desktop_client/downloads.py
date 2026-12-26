"""Upscaled downloads of server-library videos: the list, and what fetches them.

The server renders a video into a file and this fetches that file while it
grows: ``have..available-1`` after each poll, appended to a ``.part`` file.
Once the job is ready and every byte is here, the file's rewritten beginning
is fetched again over the old one, the file gets its name, and the server is
told to delete its own.

Qt-free. Every state change happens on the event loop's thread; requests and
file work run on worker threads of their own, because the loop is the GUI's
and a transfer can take an hour. Nothing here depends on the player's
``RelayClient``: a download goes on while a video plays or the player is
disconnected from the server.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, fields
import errno
import http.client
import json
import logging
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Callable
import uuid

from .history import source_key

log = logging.getLogger("relay.downloads")

POLL_S = 2.0
QUEUED_POLL_S = 5.0
RETRY_DELAYS_S = (2.0, 5.0, 10.0, 30.0, 60.0)
CONNECT_TIMEOUT_S = 10.0
READ_TIMEOUT_S = 30.0
# How often one download is posted before it counts as failed: a render that
# takes the server down with it must not do so for ever.
MAX_POSTS = 4
# How long the server keeps a file nobody fetches. A job it could not be asked
# to delete until then is gone anyway.
SERVER_KEEPS_S = 48 * 3600
_CHUNK = 1 << 20
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(?:\d+|\*)")
_JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_WINDOWS_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)", re.IGNORECASE)


class _Unreachable(Exception):
    """The server did not answer, or not to the end: try again later."""


class _Refused(Exception):
    """The server answered with an error."""

    def __init__(self, status: int, answer: dict | None = None):
        super().__init__(str((answer or {}).get("message") or f"The server refused (HTTP {status})."))
        self.status = status

    @property
    def passing(self) -> bool:
        """It can go away without the download changing: the server holds too
        many downloads or needs a restart, or this computer has to be paired
        again."""
        return self.status in (401, 429) or self.status >= 500


class _Failed(Exception):
    """This download cannot go on; the message is for the user."""


# -- names and texts -------------------------------------------------------------

def safe_stem(file_name: str) -> str:
    """The stem of a name another computer sent, as one path component."""
    name = re.split(r"[/\\]", file_name)[-1]
    stem = re.sub(r"[\x00-\x1f\x7f]", "_", name.rpartition(".")[0] or name)
    if sys.platform == "win32":
        stem = re.sub(r'[<>:"|?*]', "_", stem)
    # Room for a job's id and ".part" in a 255-byte name.
    stem = stem.encode("utf-8", "replace")[:180].decode("utf-8", "ignore").rstrip(". ")
    if sys.platform == "win32" and _WINDOWS_DEVICE.match(stem):
        stem = "_" + stem
    return stem or "video"


def free_name(folder: Path, stem: str, listed: set[str]) -> Path:
    """``stem.mkv`` in ``folder``, numbered if something has that name, or if a
    ``listed`` download had it whose file is gone or on a drive that is away."""
    for number in range(1, 10_000):
        path = folder / (f"{stem}.mkv" if number == 1 else f"{stem} ({number}).mkv")
        if str(path) not in listed and not os.path.lexists(path):
            return path
    raise _Failed(f"Too many files are named {stem} in {folder}.")


def format_size(size: int) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def format_left(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "less than a minute left"
    if minutes < 60:
        return f"{minutes} min left"
    return f"{minutes // 60} h {minutes % 60} min left"


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) if value >= 0 else None


def _count(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _text(value) -> str:
    """A line another computer sent, for a row of the list."""
    return " ".join(value.split())[:500] if isinstance(value, str) else ""


# -- one download ------------------------------------------------------------------

@dataclass
class _Live:
    """What is known only while the player runs."""
    job: dict = field(default_factory=dict)
    note: str = ""  # why it is waiting
    base: int = 0  # bytes held before the transfer in hand
    call: "_Call | None" = None  # the transfer in hand
    rate: float = 0.0  # bytes per second of the last transfer long enough to tell
    finishing: bool = False  # the transfer in hand is of the beginning, again
    unanswered: bool = False  # a POST may have started a job nobody told us of
    head: int = 0  # bytes of that before the transfer in hand
    head_size: int = 0
    missing: bool = False  # finished, but its file is not there
    wake: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class Download:
    id: str
    host: str
    port: int
    server_id: str | None
    path: str  # in the server's library
    settings: dict  # the open_session fields taken when it was asked for
    folder: str
    added: float
    # "active", "done", "failed", or "removing": cancelled or deleted here,
    # and the server is still to be told.
    state: str = "active"
    request_id: str = ""  # so that a POST repeated for want of an answer starts nothing
    job_id: str = ""  # "": none, or the server has been told to delete it
    file_name: str = ""  # the job's
    posts: int = 0
    file: str = ""  # the finished file; set just before it gets that name
    size: int | None = None
    width: int | None = None
    height: int | None = None
    message: str = ""  # the server's about the finished file: a track left out
    error: str = ""
    ended: float = 0.0
    live: _Live = field(default_factory=_Live, repr=False, compare=False)

    @property
    def name(self) -> str:
        return self.path.rpartition("/")[2]

    @property
    def history_key(self) -> str:
        """The library video's: watching it here or as a stream is the same."""
        return source_key("server_file", self.path, self.host, self.port, self.server_id)

    @property
    def part(self) -> Path:
        """Named for the job, so another job's bytes can never continue it."""
        return Path(self.folder) / f"{safe_stem(self.file_name)}.{self.job_id}.part"

    @property
    def _received(self) -> int:
        return self.live.call.received if self.live.call is not None else 0

    @property
    def have(self) -> int:
        return self.live.base + (0 if self.live.finishing else self._received)

    @property
    def progress(self) -> float | None:
        """How much of the finished file is here: what the server has rendered
        times what has been fetched of that. Without the beginning's second
        transfer, which ``status`` counts by itself."""
        if self.state == "done":
            return 1.0
        job = self.live.job
        rendered = 1.0 if job.get("state") == "ready" else _number(job.get("progress"))
        if rendered is None:
            return None
        available = _count(job.get("available"))
        return min(1.0, rendered) * min(1.0, self.have / available) if available else 0.0

    @property
    def seconds_left(self) -> float | None:
        """By the slower of the render and the transfer."""
        job, progress = self.live.job, self.progress
        times = [_number(job.get("eta_s"))] if job.get("state") == "rendering" else []
        rate = (self.live.call.rate if self.live.call is not None else 0.0) or self.live.rate
        if rate and progress:
            times.append(self.have / progress * (1 - progress) / rate)
        return max((seconds for seconds in times if seconds is not None), default=None)

    @property
    def status(self) -> str:
        """One line for the list."""
        if self.state == "failed":
            return self.error or "Failed"
        if self.state == "done":
            if self.live.missing:
                return "File not found"
            parts = [self.message, f"{self.width}×{self.height}" if self.width and self.height else "",
                     format_size(self.size) if self.size else ""]
            return " · ".join(filter(None, parts))
        job = self.live.job
        message = _text(job.get("message"))
        if self.live.note:
            return self.live.note
        if self.live.finishing:
            # Fonts are in it, so it can be as large as a short video.
            head, size = self.live.head + self._received, self.live.head_size
            return f"Finishing · {head / 1e6:.0f} of {size / 1e6:.0f} MB" if size >= 1e6 else "Finishing…"
        if job.get("state") == "queued":
            return message or "Waiting for its turn on the server"
        if job.get("state") not in ("rendering", "ready"):
            return "Waiting for the server"
        progress = self.progress
        if progress is None or (not progress and message):
            return message or "Preparing…"
        parts = [f"{'Upscaling' if job['state'] == 'rendering' else 'Downloading'} {int(progress * 100)}%"]
        left = self.seconds_left
        if left is not None:
            parts.append(format_left(left))
        return " · ".join([*parts, *([message] if message else [])])


_SAVED = tuple(f.name for f in fields(Download) if f.name != "live")
_OPTIONAL_COUNT = (int, type(None))
_TYPES = {
    "id": str, "host": str, "port": int, "server_id": (str, type(None)), "path": str,
    "settings": dict, "folder": str, "added": (int, float), "state": str, "request_id": str,
    "job_id": str, "file_name": str, "posts": int, "file": str, "size": _OPTIONAL_COUNT,
    "width": _OPTIONAL_COUNT, "height": _OPTIONAL_COUNT, "message": str,
    "error": str, "ended": (int, float),
}


# -- requests, on worker threads -----------------------------------------------------

class _Call:
    """One HTTP request. It never follows a redirect: the credential is for
    this host and port only."""

    def __init__(self, host: str, port: int, credential: Callable[[str, int], str | None]):
        self._address = host.strip("[]"), port
        self._credential = credential
        self._socket: socket.socket | None = None
        self._cancelled = False
        self.sent = False  # the server may have acted on it
        self._started = 0.0
        self.received = 0

    @property
    def rate(self) -> float:
        elapsed = time.monotonic() - self._started
        return self.received / elapsed if self.received >= _CHUNK and elapsed > 0 else 0.0

    def cancel(self) -> None:
        """From any thread: end the transfer now."""
        self._cancelled = True
        if self._socket is not None:
            try:
                self._socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _open(self, method: str, path: str, body: dict | None = None,
              headers: dict | None = None) -> http.client.HTTPResponse:
        headers = {"Connection": "close", **(headers or {})}
        credential = self._credential(*self._address)
        if credential:
            headers["Authorization"] = f"Bearer {credential}"
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        connection = http.client.HTTPConnection(*self._address, timeout=CONNECT_TIMEOUT_S)
        try:
            connection.connect()
            self._socket = connection.sock
            self._socket.settimeout(READ_TIMEOUT_S)
            if self._cancelled:
                raise _Unreachable("cancelled")
            self.sent = True
            connection.request(method, path, data, headers)
            return connection.getresponse()
        except BaseException:
            connection.close()
            raise

    def json(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        try:
            with self._open(method, path, body) as response:
                data = response.read(_CHUNK)
        except (OSError, http.client.HTTPException) as error:
            raise _Unreachable(type(error).__name__) from error
        try:
            answer = json.loads(data)
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            if method != "DELETE" and response.status in (200, 201):  # nothing may be concluded from it
                raise _Unreachable("an incomplete answer")
            answer = {}
        return response.status, answer

    def fetch(self, path: str, start: int, end: int, part: Path) -> int:
        """Write the job's bytes ``start..end`` to the same place in ``part``;
        returns how many there were. What arrived before an error stays."""
        try:
            with self._open("GET", path, headers={"Range": f"bytes={start}-{end}"}) as response:
                if response.status == 416:
                    return 0  # nothing there yet
                if response.status != 206:
                    raise _Refused(response.status)
                span = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                if span is None or int(span[1]) != start or not start <= int(span[2]) <= end:
                    raise _Unreachable("not the range that was asked for")
                self._copy(response, part, start, int(span[2]) - start + 1)
        except (OSError, http.client.HTTPException) as error:
            raise _Unreachable(type(error).__name__) from error
        return self.received

    def _copy(self, response, part: Path, start: int, length: int) -> None:
        folder, view = part.parent, memoryview(bytearray(min(_CHUNK, length)))
        exists = part.exists()
        if start and not exists:
            raise _Unreachable("the partial file is gone")  # begins again
        self._started = time.monotonic()
        file = _on_disk(folder, lambda: open(part, "r+b" if exists else "x+b"))
        try:
            _on_disk(folder, lambda: file.seek(start))
            while self.received < length:
                count = response.readinto(view[:min(len(view), length - self.received)])
                if not count or self._cancelled:
                    raise _Unreachable("the transfer ended early")
                _on_disk(folder, lambda: file.write(view[:count]))
                self.received += count
        finally:
            _on_disk(folder, file.close)


def _on_disk(folder: Path, work: Callable):
    """File work whose failure is this computer's, not the connection's."""
    try:
        return work()
    except OSError as error:
        if error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            raise _Failed(f"Disk full. Free some space, then try again. ({folder})") from error
        raise _Failed(f"Could not write to {folder}: {error.strerror or type(error).__name__}.") from error


def _length(path: Path) -> int | None:
    """None if there is no such file."""
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return None


def _sync(path: Path) -> None:
    with open(path, "r+b") as file:
        os.fsync(file.fileno())


# -- all of them ---------------------------------------------------------------------

class DownloadManager:
    """The downloads of one player.

    ``settings`` keeps the list (``value``/``setValue``/``sync``, a QSettings);
    ``credential(host, port)`` is asked from worker threads. ``changed`` is
    called on the event loop's thread when the list or a state in it changed.
    """

    def __init__(self, settings, credential: Callable[[str, int], str | None],
                 changed: Callable[[], None] = lambda: None,
                 record: Callable[..., None] = lambda event, **details: None):
        self._settings = settings
        self._credential = credential
        self._changed = changed
        self._record = record
        self._tasks: dict[str, asyncio.Task] = {}
        self._closing = False
        self._naming = asyncio.Lock()  # a free name is one until the next rename
        self._items: dict[str, Download] = {item.id: item for item in self._load()}

    @property
    def items(self) -> list[Download]:
        """In the order they were asked for, without those being removed."""
        return [item for item in self._items.values() if item.state != "removing"]

    def get(self, id_: str) -> Download | None:
        item = self._items.get(id_)
        return item if item is not None and item.state != "removing" else None

    # -- the saved list --------------------------------------------------------

    def _load(self) -> list[Download]:
        try:
            data = json.loads(self._settings.value("downloads/v1", "") or "{}")
            records = data.get("items", []) if data.get("version") == 1 else []
        except (ValueError, TypeError, AttributeError):
            return []
        items = []
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, dict):
                continue
            record = {key: record[key] for key in _SAVED if key in record}
            if any(isinstance(value, bool) or not isinstance(value, _TYPES[key])
                   for key, value in record.items()):
                continue
            try:
                item = Download(**record)
            except TypeError:  # a field is missing
                continue
            if item.state in ("active", "done", "failed", "removing"):
                items.append(item)
        return items

    def _save(self) -> None:
        self._settings.setValue("downloads/v1", json.dumps({
            "version": 1,
            "items": [{key: getattr(item, key) for key in _SAVED} for item in self._items.values()],
        }))
        self._settings.sync()

    # -- what the user asks for --------------------------------------------------

    def start(self) -> None:
        """Go on with what an earlier run left."""
        for item in self._items.values():
            if self._has_work(item):
                self._spawn(item)
        self._tasks["check"] = asyncio.get_running_loop().create_task(self.check_files())

    def add(self, *, host: str, port: int, server_id: str | None, path: str,
            settings: dict, folder: str) -> tuple[Download, bool]:
        """The download of ``path``, and whether it is a new one: a video that
        is still being downloaded is not downloaded twice."""
        item = Download(uuid.uuid4().hex, host, port, server_id, path, settings, folder, time.time(),
                        request_id=uuid.uuid4().hex)
        other = self._active_copy(item)
        if other is not None:
            return other, False
        self._items[item.id] = item
        self._save()
        self._record("download_added", path=path)
        self._spawn(item)
        self._changed()
        return item, True

    def _active_copy(self, item: Download) -> Download | None:
        return next((other for other in self.items
                     if other.state == "active" and other.history_key == item.history_key), None)

    def retry(self, item: Download) -> bool:
        """A job the server still has goes on (the disk was full here). False
        if the same video is being downloaded already."""
        if item.state != "failed":
            return True
        if self._active_copy(item) is not None:
            return False
        item.state, item.error, item.posts, item.live = "active", "", 0, _Live()
        if not item.job_id:
            item.request_id = uuid.uuid4().hex
        self._save()
        self._spawn(item)
        self._changed()
        return True

    async def remove(self, item: Download) -> None:
        """Cancel it, or delete it with its file. Raises OSError, and keeps
        it, if the file cannot be deleted."""
        if item.state == "done":
            await self._in_thread(lambda: Path(item.file).unlink(missing_ok=True))
        if self.get(item.id) is not item:
            return
        if item.state == "done":
            item.file = ""  # what gets this name from now on is another file
        item.state, item.ended = "removing", item.ended or time.time()
        self._save()
        self._record("download_removed", path=item.path)
        if item.live.call is not None:
            item.live.call.cancel()
        self._spawn(item)
        self._changed()

    def server_seen(self, host: str, port: int, server_id: str | None) -> None:
        """The player reached a server: go on with what waits for it, at the
        address it has now."""
        moved = False
        for item in self._items.values():
            if server_id and item.server_id == server_id and (item.host, item.port) != (host, port):
                item.host, item.port, moved = host, port, True
            item.live.wake.set()
        if moved:
            self._save()

    async def check_files(self) -> None:
        """Note which finished files are gone (deleted, or on a drive that is
        not there)."""
        done = [item for item in self.items if item.state == "done"]
        there = await self._in_thread(lambda: [os.path.isfile(item.file) for item in done])
        changed = False
        for item, exists in zip(done, there):
            changed |= item.live.missing == exists
            item.live.missing = not exists
        if changed:
            self._changed()

    def next_after(self, item: Download, watched: Callable[[str], bool]) -> Download | None:
        """The next finished, unwatched video of the same folder of the same
        server, in name order."""
        def order(other):
            return other.name.casefold(), other.name

        folder = item.history_key.rpartition("/")[0]
        return min((other for other in self.items
                    if other.state == "done" and not other.live.missing
                    and other.history_key.rpartition("/")[0] == folder and order(other) > order(item)
                    and not watched(other.history_key)), key=order, default=None)

    async def close(self) -> None:
        """Stop, keeping everything for the next run."""
        self._closing = True
        for item in self._items.values():
            if item.live.call is not None:
                item.live.call.cancel()
        tasks = [task for task in self._tasks.values() if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=2)

    # -- the work ------------------------------------------------------------------

    @staticmethod
    def _has_work(item: Download) -> bool:
        return item.state in ("active", "removing") or (item.state == "done" and bool(item.job_id))

    def _spawn(self, item: Download) -> None:
        if self._closing:
            return
        task = self._tasks.get(item.id)
        if task is not None and not task.done():
            item.live.wake.set()
        else:
            self._tasks[item.id] = asyncio.get_running_loop().create_task(self._run(item))

    async def _in_thread(self, work: Callable):
        """``work()`` on a thread of its own: the loop's shared pool is small,
        and closing the player waits for it."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        def deliver(result, error):
            if future.done():
                return
            if error is None:
                future.set_result(result)
            else:
                future.set_exception(error)

        def run():
            result = error = None
            try:
                result = work()
            except BaseException as raised:  # noqa: BLE001 - raised again where it is awaited
                error = raised
            try:
                loop.call_soon_threadsafe(deliver, result, error)
            except RuntimeError:
                pass  # the player has closed

        threading.Thread(target=run, name="relay-download", daemon=True).start()
        return await future

    async def _json(self, item: Download, method: str, path: str, body: dict | None = None):
        call = _Call(item.host, item.port, self._credential)
        return await self._in_thread(lambda: call.json(method, path, body))

    async def _run(self, item: Download) -> None:
        failures = 0
        while self._has_work(item):
            delay = 0.0
            try:
                delay = await self._advance(item)
                failures, item.live.note = 0, ""
            except _Unreachable as error:
                log.debug("download waits: %s", error)
                item.live.note = "Waiting for the server"
                failures += 1
            except _Refused as error:
                if error.passing:
                    item.live.note = ("Connect to the server to pair this computer again"
                                      if error.status == 401 else str(error))
                    failures += 1
                else:
                    self._give_up(item, str(error))
            except _Failed as error:
                self._give_up(item, str(error))
            except Exception as error:  # noqa: BLE001 - one download must not end the others
                log.exception("download failed")
                self._give_up(item, f"{type(error).__name__}: {error}")
            self._changed()
            if failures:
                delay = RETRY_DELAYS_S[min(failures, len(RETRY_DELAYS_S)) - 1]
            if delay and self._has_work(item):
                try:
                    async with asyncio.timeout(delay):
                        await item.live.wake.wait()
                except TimeoutError:
                    pass
            item.live.wake.clear()

    def _give_up(self, item: Download, reason: str) -> None:
        if item.state == "active":
            item.state, item.error = "failed", reason
            self._record("download_failed", path=item.path, reason=reason)
        else:
            item.job_id = ""  # the server will not delete it for us
            self._drop_removed(item)
        self._save()

    def _drop_removed(self, item: Download) -> None:
        if item.state == "removing":
            del self._items[item.id]
            item.state = "removed"

    async def _advance(self, item: Download) -> float:
        """One round of whatever ``item`` needs; returns how long to wait
        before the next."""
        if item.state != "active":
            await self._release(item)
            return 0.0
        if item.file and await self._renamed(item):
            self._done(item)
            return 0.0
        if not item.job_id:
            job = await self._post(item)
        else:
            status, job = await self._json(item, "GET", f"/downloads/{item.job_id}")
            if status == 404:  # the server restarted: post it again
                await self._forget_job(item)
                if item.posts >= MAX_POSTS:
                    raise _Failed("The server lost this download several times.")
                return 0.0
            if status != 200:
                raise _Refused(status, job)
        if item.state != "active":
            return 0.0  # cancelled meanwhile
        item.live.job, item.live.note = job, ""
        if job.get("state") == "failed":
            try:
                await self._delete_job(item)
            except (_Unreachable, _Refused) as error:  # it has no file to free
                log.debug("a failed job stays on the server: %s", error)
            await self._forget_job(item)
            raise _Failed(_text(job.get("error")) or "The server could not upscale this video.")
        await self._fetch_new(item, _count(job.get("available")) or 0)
        if item.state != "active":
            return 0.0
        if job.get("state") != "ready":
            return QUEUED_POLL_S if job.get("state") == "queued" else POLL_S
        size = _count(job.get("size"))
        if not size or item.have < size:
            return POLL_S
        await self._finish(item, job, size)
        return POLL_S if item.state == "active" else 0.0

    async def _post(self, item: Download) -> dict:
        call = _Call(item.host, item.port, self._credential)
        body = {**item.settings, "path": item.path, "request_id": item.request_id}
        try:
            status, job = await self._in_thread(lambda: call.json("POST", "/downloads", body))
        except _Unreachable:
            item.live.unanswered |= call.sent
            raise
        item.live.unanswered = False
        if status not in (200, 201):
            raise _Refused(status, job)
        job_id = job.get("id")
        if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
            raise _Failed("The server's answer has no usable job.")
        # Also for one cancelled meanwhile, which then has the job deleted.
        item.job_id = job_id
        item.file_name = str(job.get("file_name") or item.name)
        item.posts += 1
        self._save()
        self._record("download_posted", path=item.path)
        return job

    async def _fetch_new(self, item: Download, available: int) -> None:
        part = item.part
        have = await self._in_thread(lambda: _length(part)) or 0
        if have > available:  # it only grows, so this is not that file
            await self._in_thread(lambda: _on_disk(part.parent, lambda: part.unlink(missing_ok=True)))
            have = 0
        item.live.base = have
        if have < available and item.state == "active":
            await self._transfer(item, have, available - 1)

    async def _transfer(self, item: Download, start: int, end: int) -> int:
        part, path = item.part, f"/downloads/{item.job_id}/file"
        call = _Call(item.host, item.port, self._credential)

        def work():
            _on_disk(part.parent, lambda: part.parent.mkdir(parents=True, exist_ok=True))
            return call.fetch(path, start, end, part)

        item.live.call = call
        try:
            return await self._in_thread(work)
        except _Unreachable as error:
            # Cut short, by the user or because the server dropped the job.
            # The next poll says which, or that the server is away.
            log.debug("transfer ended: %s", error)
            return call.received
        except _Refused as error:
            if error.status not in (404, 409):
                raise
            return 0  # the job is gone: the next poll says so
        finally:
            if item.live.call is call:
                item.live.rate = call.rate or item.live.rate
                if item.live.finishing:
                    item.live.head += call.received
                else:
                    item.live.base += call.received
                item.live.call = None

    async def _finish(self, item: Download, job: dict, size: int) -> None:
        """Leaves ``item`` active if something was missing: then the next poll
        begins this again."""
        part, folder = item.part, Path(item.folder)
        head = item.live.head_size = min(_count(job.get("head_size")) or 0, size)
        item.live.finishing = True
        self._changed()
        try:
            if item.live.head < head:
                await self._transfer(item, item.live.head, head - 1)
                if item.live.head < head:
                    return
            await self._in_thread(lambda: _on_disk(folder, lambda: _sync(part)))
            if await self._in_thread(lambda: _length(part)) != size:
                return
            async with self._naming:
                listed = {other.file for other in self._items.values() if other is not item}
                file = await self._in_thread(lambda: free_name(folder, safe_stem(item.file_name), listed))
                if item.state != "active":
                    return
                # Saved before the rename: if the player ends right after it,
                # the next run finds the file under this name (_renamed).
                item.file, item.size = str(file), size
                item.width, item.height = _count(job.get("width")), _count(job.get("height"))
                item.message = _text(job.get("message"))
                self._save()
                await self._in_thread(lambda: _on_disk(folder, lambda: os.rename(part, file)))
            if item.state == "active":
                self._done(item)
        finally:
            item.live.finishing = False

    async def _renamed(self, item: Download) -> bool:
        part, file = item.part, Path(item.file)
        return await self._in_thread(lambda: _length(part) is None and _length(file) == item.size)

    def _done(self, item: Download) -> None:
        item.state, item.ended = "done", time.time()
        self._save()
        self._record("download_done", path=item.path, bytes=item.size)

    async def _release(self, item: Download) -> None:
        """Tell the server that its file is not needed any more."""
        wanted = time.time() - item.ended < SERVER_KEEPS_S
        if not item.job_id and item.live.unanswered and wanted:
            await self._post(item)  # the same request again: it names the job to delete
        if item.job_id:
            if item.state == "removing":
                await self._delete_files(item)
                if item.state != "removing":
                    return
            if wanted:
                await self._delete_job(item)
            item.job_id = ""
        self._drop_removed(item)
        self._save()

    async def _delete_files(self, item: Download) -> None:
        """What a cancelled download left: its partial file, or the finished
        one if it was cancelled during the rename. If that cannot be deleted,
        the download stays in the list and says so."""
        part, file = item.part, Path(item.file) if item.file else None

        def work():
            if _length(part) is None and file is not None:
                if _length(file) == item.size:
                    file.unlink(missing_ok=True)
            else:
                part.unlink(missing_ok=True)

        try:
            await self._in_thread(work)
        except OSError as error:
            item.state = "failed"
            item.error = f"Could not delete {part.name}: {error.strerror or type(error).__name__}."
            self._save()
            return
        if item.file:
            item.file = ""  # once only: the server may take long to be told
            self._save()

    async def _delete_job(self, item: Download) -> None:
        status, answer = await self._json(item, "DELETE", f"/downloads/{item.job_id}")
        if status not in (200, 204, 404):
            raise _Refused(status, answer)

    async def _forget_job(self, item: Download) -> None:
        """Without its job a partial file is of no use."""
        part = item.part
        await self._in_thread(lambda: _on_disk(part.parent, lambda: part.unlink(missing_ok=True)))
        item.job_id = item.file = ""
        item.request_id = uuid.uuid4().hex
        item.live.base, item.live.head, item.live.job = 0, 0, {}
        self._save()
