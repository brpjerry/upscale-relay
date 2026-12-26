"""Upscaled downloads (docs/PROTOCOL.md §8): a library video rendered into a
finished Matroska file, which the client fetches over HTTP while it grows.

One render at a time, first in first out, beside playback. A render is a
``Pipeline`` like a session's, with a file for its output and nobody to pace it.
One worker thread owns everything native about it from opening the source to
closing the pipeline; the event loop only sets ``Job.stop`` and reads numbers.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from aiohttp import web

from relay_media import AuxiliaryTrack, VideoTrack, in_source_order
from relay_protocol import FLAG_EOS, NO_TS, MediaPacket
from upscale_cli.encode import LEGACY_TIER_ALIASES, QUALITY_OPTION_IDS

from .instance_lock import lock_dir
from .library import LibraryPathError
from .pipeline import GrowingFile, Pipeline, PipelineConstructionError
from .render_settings import (
    RenderSettings,
    RequestError,
    library_video_config,
    preparing_message,
)

if TYPE_CHECKING:
    from .server import RelayServer

log = logging.getLogger("relay.downloads")

# A finished file nobody asks for goes after this long.
EXPIRY_S = 48 * 3600.0
_EXPIRY_CHECK_S = 600.0
# Renders leave this much of the disk free.
MIN_FREE_BYTES = 2 * 1024 ** 3
_SPACE_CHECK_S = 2.0
# How long the space of the last fetched file may take to show: it is deleted
# in a thread, and Btrfs counts it as free only with its next commit (30 s).
_SPACE_GRACE_S = 60.0
# More jobs than anyone queues by hand; a client gone wrong stops here.
MAX_JOBS = 200
_READ_BYTES = 1024 * 1024
_REQUEST_ID = re.compile(r"[0-9a-fA-F]{32}")
# The only files the server deletes from its folder, which the owner may have
# pointed at one with files of their own.
_OWN_FILE = re.compile(r"[0-9a-f]{32}\.mkv")


def default_downloads_dir() -> Path:
    """The per-user cache folder for files that wait to be fetched."""
    if sys.platform == "win32" or os.environ.get("UPSCALE_RELAY_LOCK_DIR"):
        return lock_dir() / "downloads"
    # XDG base directories must be absolute; a relative value is ignored.
    root = Path(os.environ.get("XDG_CACHE_HOME") or "")
    if not root.is_absolute():
        root = Path.home() / ".cache"
    return root / "upscale-relay" / "downloads"


class _Failed(Exception):
    """A render that ended without a file; the message is for the user."""


class _Stopped(Exception):
    """A render that nobody wants any more."""


class _TeardownFailed(Exception):
    """A native owner of a render may still be alive."""


class Job:
    """One download. The render thread writes what it learns about the video;
    everything else belongs to the event loop."""

    def __init__(self, path: str, settings: RenderSettings, directory: Path,
                 request_id: str | None):
        self.id = uuid.uuid4().hex
        self.request_id = request_id
        self.path = path
        self.settings = settings
        self.file = directory / f"{self.id}.mkv"
        self.source: Path | None = None
        # Has the library this video? Every POST with this request_id waits for
        # the one answer: a source, or why not (status, code, message).
        self.checked = asyncio.Event()
        self.refusal = (503, "downloads_unavailable", "the server is shutting down")
        self.state = "queued"
        self.message: str | None = None
        self.error: str | None = None
        self.size: int | None = None
        self.head_size: int | None = None
        self.gone = False  # deleted: only what still uses it holds it
        self.touched = time.monotonic()
        self.readers: dict[asyncio.Task, asyncio.Transport] = {}  # requests for the file
        # Ends the render: the job was deleted, or its pipeline failed.
        self.stop = threading.Event()
        # Written by the render thread and the pipeline's.
        self.finished = threading.Event()
        self.problem: str | None = None
        self.output: GrowingFile | None = None
        self.pipeline: Pipeline | None = None
        self.start_s = 0.0
        self.duration_s: float | None = None
        self.width = self.height = self.bit_depth = None
        self.color: dict | None = None

    @property
    def available(self) -> int:
        if self.size is not None:
            return self.size
        return self.output.size if self.output is not None and self.state == "rendering" else 0

    def pipeline_failed(self, message: str) -> None:
        self.problem = self.problem or message
        self.stop.set()

    def emit(self, packet: MediaPacket) -> None:
        if packet.eos:
            self.finished.set()

    def to_wire(self) -> dict:
        progress = 1.0 if self.state == "ready" else None
        fps = eta_s = None
        pipeline = self.pipeline
        if self.state == "rendering" and pipeline is not None:
            stats, rate = pipeline.stats, pipeline.video.avg_rate
            fps = round(stats.fps, 2) or None
            if self.duration_s and stats.last_pts_out != NO_TS:
                done_s = float(stats.last_pts_out * pipeline.video.time_base) - self.start_s
                progress = round(min(1.0, max(0.0, done_s / self.duration_s)), 4)
                if fps and rate:
                    eta_s = round(max(0.0, self.duration_s - done_s) * float(rate) / fps, 1)
        return {
            "id": self.id,
            "path": self.path,
            "file_name": f"{PurePosixPath(self.path).stem}.mkv",
            "state": self.state,
            "progress": progress,
            "fps": fps,
            "eta_s": eta_s,
            "message": self.message,
            "available": self.available,
            "size": self.size,
            "head_size": self.head_size,
            "duration_s": self.duration_s,
            "width": self.width,
            "height": self.height,
            "bit_depth": self.bit_depth,
            "color": self.color,
            "model": self.settings.model,
            "quality_tier": self.settings.quality_tier,
            "error": self.error,
        }


def _without_id(job: Job, text: str) -> str:
    """For a log: an OSError names the file, and so the whole job id."""
    return text.replace(job.id, job.id[:8])


def _error(status: int, code: str, message: str) -> web.Response:
    return web.json_response({"error": code, "message": message}, status=status)


class Downloads:
    """The queue and its HTTP routes. A render takes the models and options of
    ``server``, as a session would."""

    def __init__(self, server: RelayServer, directory: str | Path):
        self._server = server
        self.directory = Path(directory).expanduser()
        self._jobs: dict[str, Job] = {}  # in the order they were posted
        self._wake = asyncio.Event()
        self._checks: set[asyncio.Task] = set()
        self._deletions: set[asyncio.Task] = set()
        self._runner: asyncio.Task | None = None
        self._expiry: asyncio.Task | None = None
        self._stopping = False
        # capabilities.downloads: the folder can be used.
        self.running = False
        # Never closed for good: kept so that nothing frees them (restart_required).
        self._unreleased: list[Pipeline] = []

    def add_routes(self, router: web.UrlDispatcher) -> None:
        router.add_post("/downloads", self.handle_post)
        router.add_get("/downloads/{id}", self.handle_get)
        router.add_get("/downloads/{id}/file", self.handle_file, allow_head=False)
        router.add_delete("/downloads/{id}", self.handle_delete)

    # -- lifecycle ----------------------------------------------------------------

    async def start(self) -> None:
        try:
            await asyncio.to_thread(self._clear_directory)
        except OSError as error:
            log.warning("downloads are off: cannot use %s: %s", self.directory, error)
            return
        self.running, self._stopping = True, False
        self._runner = asyncio.create_task(self._run())
        self._expiry = asyncio.create_task(self._expire())

    def _clear_directory(self) -> None:
        """Jobs do not survive a restart, and their files are of no use then."""
        directory = self.directory.resolve()
        if any(directory.is_relative_to(root) for root in self._server.library.roots):
            # Everyone who may browse would see the files, named by their ids.
            raise PermissionError("it is inside a library folder")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        for path in self.directory.iterdir():
            if _OWN_FILE.fullmatch(path.name):
                path.unlink()
        if not os.access(self.directory, os.W_OK | os.X_OK):
            raise PermissionError("not writable")

    async def stop(self) -> None:
        """End every transfer and the render, and delete the files. A failed
        native close is the server's ``native_teardown_error`` by then."""
        self.running, self._stopping = False, True
        transfers = [task for job in self._jobs.values() for task in job.readers]
        ended = [*self._checks, *([self._expiry] if self._expiry is not None else [])]
        for task in ended:
            task.cancel()
        for job in list(self._jobs.values()):
            self._drop(job)
            job.checked.set()  # a check canceled before its first step does not
        self._wake.set()
        if self._runner is not None:
            await self._runner  # its render ends within the pipeline's close timeout
        if transfers:
            await asyncio.wait(transfers, timeout=5.0)
        await asyncio.gather(*ended, *self._deletions, return_exceptions=True)

    async def _expire(self) -> None:
        while True:
            await asyncio.sleep(_EXPIRY_CHECK_S)
            now = time.monotonic()
            for job in list(self._jobs.values()):
                if (job.state in ("ready", "failed") and not job.readers
                        and now - job.touched > EXPIRY_S):
                    log.info("download %s expired", job.id[:8])
                    self._drop(job)

    def _drop(self, job: Job) -> None:
        """Forget ``job``: end its render and transfers, then delete its file."""
        self._jobs.pop(job.id, None)
        job.gone = True
        job.stop.set()
        self._retire_file(job)

    def _retire_file(self, job: Job) -> None:
        for transport in job.readers.values():
            transport.abort()
        self._delete_unused(job)

    def _delete_unused(self, job: Job) -> None:
        """Delete the file of a deleted or failed job once nothing has it open
        (Windows refuses before). In a thread: it can be tens of gigabytes."""
        if (job.gone or job.state == "failed") and not job.readers and job.state != "rendering":
            task = asyncio.create_task(asyncio.to_thread(self._unlink, job.file))
            self._deletions.add(task)
            task.add_done_callback(self._deletions.discard)

    @staticmethod
    def _unlink(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            log.warning("could not delete the file of download %s: %s",
                        path.name[:8], error.strerror)

    def status(self) -> dict:
        """``GET /status`` ``downloads``: diagnostics. No job id, which would
        let anyone fetch or delete its file."""
        states = [job.state for job in self._jobs.values()]
        rendering = next((job for job in self._jobs.values() if job.state == "rendering"), None)
        pipeline = rendering.pipeline if rendering is not None else None
        return {
            "queued": states.count("queued"),
            "ready": states.count("ready"),
            "rendering": {
                "frames_out": pipeline.stats.frames_out,
                "packets_dropped": pipeline.stats.packets_dropped,
                "fps": round(pipeline.stats.fps, 2),
                "stage_ms": pipeline.stats.stage_report(),
                "output": f"{pipeline.out_w}x{pipeline.out_h}",
                "encoder": pipeline.encoder_name,
                "active_stages": list(pipeline.active_stage_names),
                "display_mapping": pipeline.downlink_mapping,
            } if pipeline is not None else None,
        }

    # -- rendering ----------------------------------------------------------------

    async def _run(self) -> None:
        while not self._stopping:
            # In the order they were posted: the first may still be looked up.
            job = next((job for job in self._jobs.values() if job.state == "queued"), None)
            if (job is None or job.source is None
                    or self._server.native_teardown_error is not None):
                self._wake.clear()
                await self._wake.wait()
                continue
            await self._render_job(job)

    async def _render_job(self, job: Job) -> None:
        job.state = "rendering"
        log.info("download %s: rendering %s with %s (%s)",
                 job.id[:8], job.path, job.settings.model, job.settings.quality_tier)
        started = time.monotonic()
        try:
            await asyncio.to_thread(self._render, job)
        except _Stopped:
            job.state = "failed"
            log.info("download %s: canceled", job.id[:8])
        except Exception as error:
            job.state = "failed"
            job.error = _without_id(job, str(error) or repr(error))
            if isinstance(error, _TeardownFailed):
                self._server.latch_teardown_error(f"download-{job.id[:8]}", error.__cause__)
            elif not isinstance(error, _Failed):
                log.exception("download %s: unexpected failure", job.id[:8])
            log.warning("download %s failed: %s", job.id[:8], job.error)
        else:
            job.size, job.head_size = job.output.size, job.output.rewritten_to
            job.state = "ready"
            log.info("download %s: %d frames, %.1f MB in %.1f s", job.id[:8],
                     job.pipeline.stats.frames_out, job.size / 1e6, time.monotonic() - started)
        job.message = job.message if job.state == "ready" else None
        job.pipeline = job.output = None
        job.touched = time.monotonic()
        if job.state == "failed":
            self._retire_file(job)
        else:
            self._delete_unused(job)  # deleted in its last moments

    def _render(self, job: Job) -> None:
        """Make ``job.file``, all of it on this thread (and the pipeline's)."""
        server, settings = self._server, job.settings
        track = auxiliary = pipeline = None
        teardown_error: BaseException | None = None
        try:
            # Again: it is in a cache, which people empty.
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._wait_for_space(job)  # before it takes the GPU
            if job.stop.is_set():
                raise _Stopped
            job.message = None
            track = VideoTrack(str(job.source))
            auxiliary = AuxiliaryTrack(str(job.source), seekable=False)
            job.duration_s = track.duration_seconds()
            video = library_video_config(track, settings.display_target)
            job.output = GrowingFile(job.file)
            if settings.model != "passthrough":
                job.message = preparing_message(settings.model)
            try:
                pipeline = Pipeline(
                    video, settings.model_path, settings.quality_tier,
                    settings.display or (video.width, video.height),
                    job.emit, job.pipeline_failed, server.ep,
                    fit_mode=settings.fit_mode,
                    resize_algorithm=settings.resize_algorithm,
                    lossless_hevc_profile=server.lossless_hevc_profile,
                    aux_source_path=str(job.source),
                    high_bit_depth=settings.high_bit_depth,
                    display_mapper=server.display_mapper,
                    display_target=settings.display_target,
                    auto=settings.auto,
                    reuse_held_frames=server.reuse_held_frames,
                    cancel=job.stop,
                    output=job.output,
                )
            except PipelineConstructionError as error:
                self._unreleased.append(error.pipeline)
                teardown_error = error
                raise
            job.width, job.height = pipeline.out_w, pipeline.out_h
            job.bit_depth, job.color = pipeline.bit_depth, pipeline.downlink_color
            job.pipeline = pipeline
            left_out = (
                f"Left out, as Matroska cannot hold it: {', '.join(auxiliary.left_out)}"
                if auxiliary.left_out else None
            )
            job.message = left_out
            self._feed(job, track, auxiliary, pipeline, left_out)
        except Exception as error:
            if job.gone:
                raise _Stopped from error
            if job.output is not None and job.output.error is not None:
                raise _Failed(
                    f"The server could not write the file: {job.output.error.strerror}"
                ) from error
            if isinstance(error, _Failed):
                raise
            raise _Failed(str(error) or repr(error)) from error
        finally:
            if pipeline is not None:
                try:
                    pipeline.close()
                except BaseException as error:
                    self._unreleased.append(pipeline)
                    teardown_error = error
            if teardown_error is not None:
                # What survived may still write to the file, so that stays open.
                raise _TeardownFailed(
                    "The server did not close this video cleanly and must be restarted"
                ) from teardown_error
            for owner in (job.output, auxiliary, track):
                if owner is not None:
                    owner.close()

    def _feed(self, job: Job, track: VideoTrack, auxiliary: AuxiliaryTrack,
              pipeline: Pipeline, message: str | None) -> None:
        next_space_check = 0.0
        started = False
        for kind, packet in in_source_order(track.packets(), auxiliary.packets(), track.time_base):
            if time.monotonic() >= next_space_check:
                self._wait_for_space(job)
                job.message = message
                next_space_check = time.monotonic() + _SPACE_CHECK_S
            if job.stop.is_set():
                break
            if kind == "video":
                if not started and packet.pts != NO_TS:
                    job.start_s, started = float(packet.pts * track.time_base), True
                pipeline.feed(track.media_packet(packet, 0), job.stop)
            else:
                pipeline.feed_aux(packet, 0, job.stop)
        pipeline.feed(MediaPacket(payload=b"", flags=FLAG_EOS, epoch=0), job.stop)
        while not job.finished.wait(0.1):
            if job.stop.is_set():
                raise _Failed(job.problem or "canceled")
        if job.problem:  # what failed did not keep the rest from ending
            raise _Failed(job.problem)

    def _wait_for_space(self, job: Job) -> None:
        """Hold the render while the disk is nearly full and a finished file is
        still to be fetched, which makes room; give up when none is."""
        give_up_at = time.monotonic() + _SPACE_GRACE_S
        while (not job.stop.is_set()
               and shutil.disk_usage(self.directory).free < MIN_FREE_BYTES):
            if any(other.state == "ready" for other in list(self._jobs.values())):
                give_up_at = time.monotonic() + _SPACE_GRACE_S
            elif time.monotonic() > give_up_at:
                raise _Failed("The server's disk is full")
            job.message = "Waiting for free disk space on the server"
            job.stop.wait(_SPACE_CHECK_S)

    # -- HTTP ---------------------------------------------------------------------

    async def handle_post(self, request: web.Request) -> web.Response:
        server = self._server
        try:
            body = await request.json()
        except (ValueError, LookupError):  # not JSON, or in no charset we know
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("path"), str):
            return _error(400, "bad_message", "expected a JSON object with a path")
        request_id = body.get("request_id")
        if request_id is not None:
            if not isinstance(request_id, str) or not _REQUEST_ID.fullmatch(request_id):
                return _error(400, "bad_message", "invalid request_id")
            request_id = request_id.lower()
        # From here to the job in self._jobs without an await: of two requests
        # with one id that arrive together, the second must find the first's.
        job = next((job for job in self._jobs.values()
                    if request_id is not None and job.request_id == request_id), None)
        if job is not None:
            await job.checked.wait()
            return self._answer(job, 200)
        if server.native_teardown_error is not None:
            return _error(503, "server_restart_required",
                          "the relay server must be restarted before it can render again")
        if not self.running:
            return _error(503, "downloads_unavailable", "the server cannot take downloads now")
        if len(self._jobs) >= MAX_JOBS:
            return _error(429, "too_many_downloads", "too many downloads are waiting")
        try:
            settings = RenderSettings.from_wire(
                body, models=server.models, auto=server.auto,
                default_resize_algorithm=server.resize_algorithm,
                display_mapper=server.display_mapper,
            )
            if settings.quality_tier not in (*QUALITY_OPTION_IDS, *LEGACY_TIER_ALIASES):
                raise RequestError("unknown_tier", str(settings.quality_tier))
        except RequestError as error:
            return _error(400, error.code, str(error))
        job = Job(body["path"], settings, self.directory, request_id)
        self._jobs[job.id] = job
        # Its own task: this request may end before the others that wait for it.
        check = asyncio.create_task(self._check(job, request.remote))
        self._checks.add(check)
        check.add_done_callback(self._checks.discard)
        await job.checked.wait()
        return self._answer(job, 201)

    async def _check(self, job: Job, client: str | None) -> None:
        """Look the video up, which takes a while on a slow share, and queue it."""
        try:
            source = await asyncio.to_thread(self._look_up, job.path)
        except (LibraryPathError, ValueError) as error:  # ValueError: a NUL in it
            log.info("download refused: %s", error)
            job.refusal = (404, "not_found", "not a playable library file")
        except OSError as error:
            log.warning("download refused for now: %s", error)
            job.refusal = (503, "downloads_unavailable", "the server cannot read the library now")
        else:
            job.source = source
            self._server.note_download(job.path, client)
        finally:
            if job.source is None:
                self._drop(job)
            job.checked.set()
            self._wake.set()

    def _look_up(self, path: str) -> Path:
        library = self._server.library
        try:
            return library.resolve_file(path)
        except LibraryPathError:
            library.check_reachable(path)  # clients give up on "not found"
            raise

    def _answer(self, job: Job, status: int) -> web.Response:
        if job.source is None:
            return _error(*job.refusal)
        wire = job.to_wire()
        if job.state == "queued" and self._server.native_teardown_error is not None:
            wire["message"] = "Waiting for the server to be restarted"
        return web.json_response(wire, status=status, headers={"Cache-Control": "no-store"})

    def _find(self, request: web.Request) -> Job | None:
        job = self._jobs.get(request.match_info["id"])
        if job is not None:
            job.touched = time.monotonic()
        return job

    async def handle_get(self, request: web.Request) -> web.Response:
        job = self._find(request)
        if job is None:
            return _error(404, "unknown_download", "no such download")
        return self._answer(job, 200)

    async def handle_delete(self, request: web.Request) -> web.Response:
        job = self._jobs.get(request.match_info["id"])
        if job is not None:
            log.info("download %s deleted", job.id[:8])
            self._drop(job)
        return web.Response(status=204)

    async def handle_file(self, request: web.Request) -> web.StreamResponse:
        """What there is of the file now; the rest is another request's."""
        job = self._find(request)
        if job is None:
            return _error(404, "unknown_download", "no such download")
        available, size = job.available, job.size
        start, end, status, headers = 0, available, 200, {}
        if "Range" in request.headers:
            try:
                wanted = request.http_range
            except ValueError:
                return _error(400, "bad_message", "invalid Range")
            start = wanted.start
            if start < 0:  # the last bytes: unknown until the file is complete
                start = max(0, size + start) if size is not None else available
            elif wanted.stop is not None:
                end = min(end, wanted.stop)
            if start >= available:
                return web.json_response(
                    {"error": "range_not_satisfiable", "message": "nothing there yet"},
                    status=416,
                    headers={"Content-Range": f"bytes */{size}"} if size is not None else None)
            status = 206
            headers["Content-Range"] = (
                f"bytes {start}-{end - 1}/{size if size is not None else '*'}")
        elif size is None:
            return _error(409, "not_ready", "the file is not finished; ask for a Range")
        response = web.StreamResponse(status=status, headers={
            "Accept-Ranges": "bytes", "Cache-Control": "no-store",
            "Content-Type": "video/x-matroska", **headers,
        })
        response.content_length = end - start
        transport = request.transport
        if transport is None:
            return response  # the client has left
        # Before any await: nothing deletes the file from here on.
        job.readers[asyncio.current_task()] = transport
        try:
            await self._send(request, response, job.file, start, end)
        except ConnectionError:
            pass  # the client left, or the job was deleted
        except (FileNotFoundError, EOFError):
            log.warning("download %s: someone deleted or cut its file", job.id[:8])
            self._drop(job)  # the client finds it gone and posts it again
        except OSError as error:
            log.warning("download %s: reading failed: %s", job.id[:8],
                        _without_id(job, str(error)))
            transport.abort()  # a short body must not look complete
        finally:
            del job.readers[asyncio.current_task()]
            job.touched = time.monotonic()
            self._delete_unused(job)
        return response

    @staticmethod
    async def _send(request: web.Request, response: web.StreamResponse,
                    path: Path, start: int, end: int) -> None:
        file = await asyncio.to_thread(open, path, "rb", 0)
        try:
            file.seek(start)
            await response.prepare(request)
            left = end - start
            while left:
                chunk = await asyncio.to_thread(file.read, min(left, _READ_BYTES))
                if not chunk:
                    raise EOFError
                await response.write(chunk)
                left -= len(chunk)
            await response.write_eof()
        finally:
            await asyncio.to_thread(file.close)
