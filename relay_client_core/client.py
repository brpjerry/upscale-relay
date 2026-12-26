"""Async relay client: control channel + uplink/downlink media streams.

Usage sketch (see cli.py for a complete example):

    client = RelayClient("127.0.0.1", 8590)
    await client.connect()
    session = await client.open_session(SessionConfig(path="movie.mkv", ...))
    await client.attach_media()
    client.start_uplink()
    await client.play()
    async for pkt in client.downlink():   # decoded elsewhere
        ...
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import logging
import math
import socket
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

import aiohttp
import yarl

from relay_media.hdr import HDR_TRANSFERS
from relay_protocol import (
    CLOSE_RESUME_ABANDONED,
    CLOSE_SESSION_TAKEN_OVER,
    DIR_DOWNLINK,
    DIR_UPLINK,
    FLAG_EOS,
    PROTOCOL_VERSION,
    MediaPacket,
    build_handshake,
    encode_packet,
    parse_buffer_target_ms,
    read_packet_sync,
)

from .demux import VideoTrack
from .attachments import materialize_attachment_cache, remove_attachment_view

log = logging.getLogger("relay.client")


def _open_local_source(path: str):
    """Open and inspect a potentially remote mounted file on one worker."""
    track = VideoTrack(path)
    try:
        video = track.open_session_video_dict()
        return track, video, track.duration_seconds(), track.chapters()
    except BaseException:
        track.close()
        raise


class _SourceOpening:
    """Keep native ownership on the worker until the loop accepts the source."""

    def __init__(self, path: str, probe_hdr10plus: bool = False):
        self.path = path
        # Read the first keyframe for HDR10+ (a second open of the file) only
        # for a session that will send video.hdr10plus (PROTOCOL §3.6).
        self.probe_hdr10plus = probe_hdr10plus
        self._lock = threading.Lock()
        self._abandoned = False
        self._result = None

    def run(self) -> None:
        opened = _open_local_source(self.path)
        if self.probe_hdr10plus:
            try:
                if opened[0].first_keyframe_hdr10plus():
                    opened[1]["hdr10plus"] = True
            except BaseException:
                opened[0].close()
                raise
        with self._lock:
            if not self._abandoned:
                self._result = opened
                return
        # Cancellation can return to the GUI immediately; the still-running
        # native opener releases its own eventual result on this worker.
        opened[0].close()

    def take(self):
        with self._lock:
            result, self._result = self._result, None
        return result

    def abandon(self):
        with self._lock:
            self._abandoned = True
            result, self._result = self._result, None
        return result[0] if result is not None else None


def _observe_source_cleanup(future: asyncio.Future) -> None:
    if not future.cancelled() and (error := future.exception()) is not None:
        log.warning("abandoned source cleanup failed: %r", error)

# Media pumping is sized for a slow event loop, not a fast one: under qasync
# the loop shares the GUI thread with mpv rendering and turns come roughly
# once per painted frame (~25/s at 24 fps). Anything that needs a loop turn
# per packet caps out near half the frame rate — observed as the uplink
# starving the server below realtime while playback was smooth.
_UPLINK_BATCH = 16  # packets demuxed+sent per loop-turn pair
_DOWNLINK_BATCH = 8  # one Qt-loop wakeup per batch, not per lossless frame
_DOWNLINK_BATCH_BYTES = 16 * 1024 * 1024
_DOWNLINK_SOCKET_BUFFER = 4 * 1024 * 1024

# open_session inactivity window: each server session_progress keepalive
# (docs/PROTOCOL.md — ticked during first-use TensorRT engine builds, which
# run for minutes) refreshes the deadline, so a building server never times
# out while a silent one still fails within this window. Against a server
# without keepalives this degrades to the old fixed 240 s timeout.
OPEN_SESSION_TIMEOUT_S = 240.0
TEARDOWN_TIMEOUT_S = 30.0
# After a teardown the server never acknowledged, its /status says when the
# session is gone (RelayClient.wait_session_released). The server's slowest
# allowed release is ~30 s to notice a dead control connection (20 s heartbeat
# plus the pong timeout) and then a 15 s pipeline close, with the session
# listed throughout: 45 s. The bound is that with a margin, so a client which
# reconnects at once does not give up just as the release is being reported.
SESSION_RELEASE_TIMEOUT_S = 60.0
SESSION_RELEASE_POLL_S = 1.0
STATUS_REQUEST_TIMEOUT_S = 10.0
# Client-side ping on the control WebSocket. The server pings too, but a peer
# that vanished without a FIN (laptop suspend, Wi-Fi drop) leaves this end
# looking connected until the next request; with a heartbeat aiohttp closes
# the socket after a missed pong and the control reader ends.
CONTROL_HEARTBEAT_S = 20.0
# Resuming a session over a new control connection when the old one is lost
# (docs/PROTOCOL.md §1.2). Each attempt (connect, hello, resume_session) is
# bounded: during a dropout a connect hangs rather than fails. Attempts go on
# until the server's grace period has certainly ended, or it refuses.
RESUME_ATTEMPT_TIMEOUT_S = 10.0
RESUME_RETRY_DELAYS_S = (0.5, 1.0, 2.0, 4.0)
RESUME_RETRY_MAX_S = 5.0


# Replacing lost media connections (docs/PROTOCOL.md §1.3), with the attempts
# and delays above: how long to try once the control connection is there. The
# server keeps the session for longer.
MEDIA_REATTACH_S = 60.0
# A connection that stays open and brings nothing, while the consumer waits for
# video, is lost as well: the peer vanished, or something between forgot it.
# While the server prepares a seek it says so (seek_progress); it says nothing
# before an opened session's first video, which can take longer.
MEDIA_SILENCE_S = 15.0
MEDIA_FIRST_SILENCE_S = 60.0
_MEDIA_LOST = "The connection that carries the video was lost and could not be restored"

# After an uplink write fails, how long the session may go on without one
# before the client ends playback itself (the server may not notice).
_UPLINK_LOSS_GRACE_S = 5.0

# Requests a resume does not carry over: they belong to one connection. A
# failed write of one fails at once (an open_session must not wait for the
# resume decision that waits for it to install its reply).
_NOT_RESUMED = frozenset({"hello", "open_session", "resume_session", "teardown"})


class ServerError(RuntimeError):
    """The server answered a request with an ``error`` message."""

    def __init__(self, code: str | None, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


class MediaRejectedError(RuntimeError):
    """The server does not know the session a media connection is for."""


class TeardownNotConfirmedError(RuntimeError):
    """The client closed locally without the server's native-release barrier.

    ``session_id`` names the server session whose release went unconfirmed,
    when a later connection can still settle it through
    ``RelayClient.wait_session_released``. It is None when nothing the server
    lists can: the session id never arrived, the server said it needs a
    restart, or a local owner failed to close. ``resume_token`` comes with it
    for a resumable session: the next connection can then take the session
    over and tear it down (``wait_session_released``).
    """

    def __init__(self, message: str, *, session_id: str | None = None,
                 resume_token: str | None = None, server_id: str | None = None):
        super().__init__(message)
        self.session_id = session_id
        self.resume_token = resume_token if session_id is not None else None
        # The issuing server's server_id, when it had one: the token goes to
        # that server only (wait_session_released's resume_server_id).
        self.server_id = server_id


def _unreadable_status(session_id: str, detail: str) -> TeardownNotConfirmedError:
    return TeardownNotConfirmedError(
        f"the server's /status could not say whether session {session_id} was "
        f"released ({detail}); do not open a replacement session until the "
        "server is checked",
        session_id=session_id,
    )


def _take_downlink_batch(
    batch: list[MediaPacket | None], pkt: MediaPacket, current_epoch: int,
) -> list[MediaPacket | None] | None:
    """Route one packet, publishing epoch boundaries without qasync delay."""
    if batch and batch[0] is not None and batch[0].epoch < current_epoch:
        batch.clear()
    if pkt.epoch < current_epoch:
        return None
    if pkt.discontinuity:
        # A new epoch must never sit behind a stale partial batch. Publishing
        # this one packet costs exactly one extra event-loop wakeup per epoch.
        batch.clear()
        return [pkt]
    batch.append(pkt)
    if (len(batch) >= _DOWNLINK_BATCH or pkt.eos
            or sum(len(item.payload) for item in batch if item is not None) >= _DOWNLINK_BATCH_BYTES):
        ready = list(batch)
        batch.clear()
        return ready
    return None


class _ThreadBridgeQueue:
    """A bounded queue written by a socket thread and awaited by asyncio.

    The producer schedules one event-loop wakeup per batch. Queue storage and
    backpressure live behind a threading.Condition, so the media reader never
    calls asyncio.Queue methods from outside the event-loop thread.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, maxsize: int,
                 max_bytes: int = 128 * 1024 * 1024):
        if maxsize < 1 or max_bytes < 1:
            raise ValueError("queue limits must be positive")
        self._loop = loop
        self._maxsize = maxsize
        self._max_bytes = max_bytes
        self._queued_bytes = 0
        self._items = collections.deque()
        self._condition = threading.Condition()
        self._available = asyncio.Event()
        self._closed = False

    def put_batch_from_thread(self, items: list[MediaPacket | None]) -> bool:
        if any(item is not None and len(item.payload) > self._max_bytes for item in items):
            raise ValueError("packet exceeds downlink queue byte budget")
        index = 0
        while index < len(items):
            with self._condition:
                item = items[index]
                size = len(item.payload) if item is not None else 0
                while not self._closed and (
                    len(self._items) >= self._maxsize
                    or self._queued_bytes + size > self._max_bytes
                ):
                    self._condition.wait(timeout=0.25)
                if self._closed:
                    return False
                # Publish the largest prefix that fits, waking the consumer
                # before waiting for space for the remainder of a large batch.
                while index < len(items):
                    item = items[index]
                    size = len(item.payload) if item is not None else 0
                    if (len(self._items) >= self._maxsize
                            or self._queued_bytes + size > self._max_bytes):
                        break
                    self._items.append(item)
                    self._queued_bytes += size
                    index += 1
            self._wake()
        return True

    def _wake(self) -> None:
        try:
            self._loop.call_soon_threadsafe(self._available.set)
        except RuntimeError:
            pass  # event loop already closed during interpreter/app shutdown

    async def get(self) -> MediaPacket | None:
        while True:
            with self._condition:
                if self._items:
                    item = self._items.popleft()
                    self._queued_bytes -= len(item.payload) if item is not None else 0
                    if not self._items:
                        self._available.clear()
                    self._condition.notify_all()
                    return item
                if self._closed:
                    return None
                # Clear while holding the same lock used by the producer. If
                # it appends immediately afterward, its scheduled set() cannot
                # be lost between this check and the await.
                self._available.clear()
            await self._available.wait()

    def get_nowait(self) -> MediaPacket | None:
        with self._condition:
            if not self._items:
                raise asyncio.QueueEmpty
            item = self._items.popleft()
            self._queued_bytes -= len(item.payload) if item is not None else 0
            if not self._items:
                self._available.clear()
            self._condition.notify_all()
            return item

    def qsize(self) -> int:
        with self._condition:
            return len(self._items)

    def finish(self) -> None:
        """End the stream after what is queued, whatever room there is."""
        with self._condition:
            self._items.append(None)
        self._wake()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._items.clear()
            self._queued_bytes = 0
            self._condition.notify_all()
        self._wake()


@dataclass(frozen=True)
class DisplayTarget:
    """The display a client presents on, for a server that applies a
    source's dynamic HDR metadata (Dolby Vision, HDR10+) for it
    (docs/PROTOCOL.md §3.6): "pq" is shown as HDR up to ``peak_nits``, "sdr"
    as SDR. None luminances: the platform does not say."""

    transfer: str
    peak_nits: float | None = None
    sdr_white_nits: float | None = None

    def to_wire(self) -> dict:
        wire: dict = {"transfer": self.transfer}
        if self.peak_nits:
            wire["peak_nits"] = round(float(self.peak_nits), 1)
        if self.sdr_white_nits:
            wire["sdr_white_nits"] = round(float(self.sdr_white_nits), 1)
        return wire

    def fits(self, mapping: dict | None) -> bool:
        """Whether an epoch the server made as ``mapping`` (session_opened /
        seek_ready downlink_mapping) suits this display: it was made for the
        same transfer. The server remaps only when the transfer changes; a
        new peak or SDR white keeps its mapping."""
        return isinstance(mapping, dict) and mapping.get("transfer") == self.transfer


@dataclass
class SessionConfig:
    path: str
    model: str = "passthrough"
    quality_tier: str = "lossless-hevc"
    display_w: int = 1920
    display_h: int = 1080
    # "fit": preserve the whole frame. "cover": server-side center crop to
    # the display aspect ratio. See docs/PROTOCOL.md open_session.
    fit_mode: str = "fit"
    # "uplink" reads ``path`` on the client; "server_file" treats it as a
    # share-relative path inside the server's configured library. Kept in its
    # original positional slot so existing SessionConfig calls retain meaning.
    source: str = "uplink"
    # None asks the server to use its configured default.
    resize_algorithm: str | None = None
    # Server-library sessions can ask a capable server to stream-copy original
    # audio/subtitle tracks into each epoch's Matroska downlink. "external"
    # retains the /media attachment path used by older clients and servers.
    aux_tracks: str = "external"
    # "cached" asks a capable server to omit immutable font bodies from each
    # epoch and expose a verified content-addressed manifest instead.
    aux_attachments: str = "embedded"
    # open_session.high_bit_depth for a capable server: "hdr" keeps HDR
    # sources at 10 bits with their metadata, "all" streams every source at
    # 10 bits. None keeps the 8-bit downlink.
    high_bit_depth: str | None = None
    # The display the stream is shown on, for a server that applies Dolby
    # Vision and HDR10+ for it (capabilities.display_mapping, sent with
    # high_bit_depth). None sends nothing: such sources stream as §3.5 says.
    display_target: DisplayTarget | None = None
    # open_session.buffer_target_ms: how much video the server keeps buffered
    # here ahead of playback (docs/PROTOCOL.md §5). None sends nothing, and
    # the server keeps its default.
    buffer_target_ms: int | None = None
    # Ask a capable server to hold the session when the control connection
    # drops, and resume it over a new one (docs/PROTOCOL.md §1.2).
    resume: bool = True


def settings_fields(cfg: SessionConfig, capabilities: dict) -> dict:
    """The fields of ``open_session`` that say how to upscale, as this server
    understands them. ``POST /downloads`` takes the same ones."""
    fields = {
        "model": cfg.model,
        "quality_tier": cfg.quality_tier,
        "display": {"w": cfg.display_w, "h": cfg.display_h},
        "fit_mode": cfg.fit_mode,
    }
    if cfg.resize_algorithm is not None:
        fields["resize_algorithm"] = cfg.resize_algorithm
    if cfg.high_bit_depth and capabilities.get("high_bit_depth"):
        fields["high_bit_depth"] = cfg.high_bit_depth
        if cfg.display_target is not None and capabilities.get("display_mapping"):
            fields["display_target"] = cfg.display_target.to_wire()
    return fields


def _same_server(server_id: str | None, capabilities: dict) -> bool:
    """Whether ``capabilities`` come from the server with ``server_id``
    (None: it gave none, and host and port are all there is to go by)."""
    return server_id is None or capabilities.get("server_id") == server_id


def _confirmed_resume(msg: dict, *, asked: bool) -> dict:
    """session_opened's resume_token and resume_grace_s, both or neither."""
    token, grace = msg.get("resume_token"), msg.get("resume_grace_s")
    if not asked or not isinstance(token, str) or not token or type(grace) not in (int, float):
        return {}
    try:
        grace = float(grace)
    except OverflowError:
        return {}
    if not (0 < grace and math.isfinite(grace)):
        return {}  # the client's retries must end
    return {"resume_token": token, "resume_grace_s": grace}


def _confirmed_buffer_target_ms(value: object) -> int | None:
    """session_opened.buffer_target_ms as the server applies it; None from a
    server that predates the field, which keeps DEFAULT_BUFFER_TARGET_MS."""
    if type(value) is int and value > 0:
        return value
    return None


@dataclass
class SessionInfo:
    session_id: str
    media_port: int
    uplink_token: str | None
    downlink_token: str
    downlink_codec: str
    downlink_extradata: bytes | None
    downlink_width: int
    downlink_height: int
    downlink_container: str | None = None  # "matroska": payload is container bytes
    source: str = "uplink"
    time_base: Fraction | None = None
    duration_s: float | None = None
    avg_rate: Fraction | None = None
    fit_mode: str = "fit"
    resize_algorithm: str | None = None
    # Wire-format chapter dicts ({start_s, end_s?, title?}), sorted by start_s;
    # None when the source has none (docs/PROTOCOL.md session_opened).
    chapters: list[dict] | None = None
    aux_tracks: str = "external"
    aux_attachments: str = "embedded"
    attachment_manifest: list[dict] | None = None
    attachment_token: str | None = None
    # Server-file metadata; None preserves attachment behavior with old peers.
    source_has_audio: bool | None = None
    source_has_auxiliary: bool | None = None
    # The model sent in open_session (SessionConfig.model).
    model: str | None = None
    # True when the server skipped every stage for exceeding manifest
    # max_height/max_width and ran passthrough instead.
    model_skipped_by_bounds: bool = False
    # The source's stored (width, height) when the client read it (uplink).
    source_size: tuple[int, int] | None = None
    # What the downlink carries (docs/PROTOCOL.md session_opened): 8 or 10
    # bits, its resolved colour ({primaries, transfer, matrix, range}, H.273
    # code points) when known, and whether a Dolby Vision RPU rides along.
    downlink_bit_depth: int = 8
    downlink_color: dict | None = None
    downlink_dolby_vision: bool = False
    source_bit_depth: int | None = None  # None: the server did not say
    # Display mapping (docs/PROTOCOL.md §3.6): the target this session asks
    # for (None: not negotiated, and seeks send none), and the target the
    # current epoch was made for ({transfer, peak_nits, sdr_white_nits,
    # applied}; an empty applied: streamed as §3.5 for that target; None: a
    # session the server never maps). Both follow each seek, and
    # downlink_color with them.
    display_target: DisplayTarget | None = None
    downlink_mapping: dict | None = None
    # The client buffer the server keeps topped off (PROTOCOL §5), as it
    # confirmed it. None: a server that predates the field, which keeps
    # DEFAULT_BUFFER_TARGET_MS and ignores updates.
    buffer_target_ms: int | None = None
    # Resume (docs/PROTOCOL.md §1.2): the secret a new control connection
    # takes the session over with, and how long the server holds it after
    # the old one ends. None: the session ends with its control connection.
    resume_token: str | None = None
    resume_grace_s: float | None = None

    @property
    def downlink_hdr(self) -> bool:
        """PQ or HLG downlink."""
        transfer = (self.downlink_color or {}).get("transfer")
        return type(transfer) is int and transfer in HDR_TRANSFERS

    @property
    def hdr_source(self) -> bool:
        """The video can be shown as HDR: an HDR downlink, or a mapped one
        (whose epoch may be SDR for an SDR display)."""
        return self.downlink_hdr or self.downlink_mapping is not None


class RelayClient:
    # Class defaults: some tests build a client without __init__.
    _resume_task: asyncio.Task | None = None
    _tearing_down = False
    _released_by_resume = False
    # (epoch, seek fields) of the newest seek, to send again after a resume
    # if it never reached the server.
    _last_seek: tuple[int, dict] | None = None
    # "playing" or "paused": the newest play/pause sent, checked after a resume.
    _playback_intent: str | None = None
    # Another connection resumed this client's session (CLOSE_SESSION_TAKEN_OVER).
    _taken_over = False
    # The server_id of the server that opened the session, when it has one:
    # its resume token goes to that server only.
    _session_server_id: str | None = None
    # Set between session_opened arriving and open_session installing it.
    _installing: asyncio.Future | None = None
    # The uplink pump's write failed, and no new connection has replaced it.
    _uplink_lost = False
    _reattach_task: asyncio.Task | None = None
    _uplink_watch: asyncio.Task | None = None
    # The uplink pump waits for the local file: silence is not the server's.
    _source_reading = False
    # The newest epoch whose end of stream has been received.
    _downlink_eos_epoch = -1
    # The current downlink connection has ended.
    _downlink_over = False
    # Replacing the media connections failed with nothing left to receive:
    # the next seek tries again.
    _media_gone = False
    # The current resume attempt sent resume_session.
    _resume_asked = False
    # The deferred resume-or-disconnect decision (_decide_after_install),
    # while it waits for open_session to install its reply.
    _deciding: asyncio.Future | None = None
    on_reconnecting = None
    on_reconnected = None
    on_media_lost = None
    on_media_reattached = None

    def __init__(self, host: str, port: int):
        self._loop = asyncio.get_running_loop()
        self.host = host
        self.port = port
        self._http = aiohttp.ClientSession()
        self._credential: str | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self.capabilities: dict | None = None
        self.session: SessionInfo | None = None
        self._has_server_session = False
        self._closing = False
        self._close_task: asyncio.Task | None = None
        self.track: VideoTrack | None = None
        self.epoch = 0
        self.state = "idle"
        self._pending: dict[str | tuple[str, int], asyncio.Future] = {}
        self._down_q = _ThreadBridgeQueue(self._loop, maxsize=1024)
        self._uplink_writer: asyncio.StreamWriter | None = None
        self._uplink_task: asyncio.Task | None = None
        # Counts the demux iterators start_uplink has claimed: the newest one
        # owns the source (see _uplink_loop).
        self._uplink_generation = 0
        self._reader_task: asyncio.Task | None = None
        self._downlink_socket: socket.socket | None = None
        self._downlink_socket_lock = threading.Lock()  # with _downlink_stop
        self._downlink_thread: threading.Thread | None = None
        self._downlink_stop = threading.Event()
        self._downlink_ready: asyncio.Future | None = None
        self._downlink_stats_lock = threading.Lock()
        self._downlink_bytes_total = 0
        self._downlink_packets_total = 0
        # Without the first packet of each epoch, which can be the container's
        # header alone: a broken connection may still bring that one.
        self._downlink_media_total = 0
        self._downlink_sample_bytes = 0
        self._downlink_sample_at = time.monotonic()
        self.errors: list[dict] = []
        # Why the downlink ended before its EOS, for the consumer to show:
        # reading the local source failed, a lost connection could not be
        # resumed, or the server gave up on the session.
        self.source_error: str | None = None
        self.buffered_ms = 0  # consumer updates; buffer_report loop sends it
        # The consumer has nothing left to play and wants to go on: not while
        # it is paused, nor once it has the end of the stream. Then a silent
        # connection counts as a lost one (_check_silence).
        self.starved = False
        self._seek_progress_seen = 0
        self._silence_mark: tuple | None = None
        self._silence_since = self._silence_checked = time.monotonic()
        # _downlink_media_total when a silent connection was last replaced.
        self._silence_replaced_at = -1
        # The last replacement: _downlink_media_total before it, when it was
        # made, and the control connection, deadline and delays its attempts
        # went by (_reattach_loop).
        self._replaced: tuple | None = None
        # The buffer the server should keep topped off, when the consumer
        # resizes it as it plays (PROTOCOL §5); None leaves the session's.
        self.buffer_target_ms: int | None = None
        # Optional UI hooks: called with each session_progress / seek_progress
        # message dict (from the control-reader task, i.e. on the event-loop
        # thread).
        self.on_progress = None
        self.on_seek_progress = None
        # Called with no arguments (same task/thread) when the control
        # connection ends without close()/teardown() having been requested,
        # and for a resumable session only once resuming it failed.
        self.on_disconnected = None
        # Called with no arguments when a resumable session lost its control
        # connection and the client starts resuming it, and when it has
        # (docs/PROTOCOL.md §1.2). Media keeps flowing meanwhile if it can.
        self.on_reconnecting = None
        self.on_reconnected = None
        # Called with no arguments when a media connection was lost and the
        # client starts replacing it (docs/PROTOCOL.md §1.3), and when it has.
        # Only the consumer knows the position to go on from: it must seek
        # there from on_media_reattached, and nothing arrives until it does.
        # Without that hook a lost connection ends the downlink queue.
        self.on_media_lost = None
        self.on_media_reattached = None
        self._last_activity = time.monotonic()
        self._attachment_view_dir: Path | None = None

    # -- control channel -------------------------------------------------------

    @property
    def has_server_session(self) -> bool:
        """Also true during an open whose server allocation is not yet known."""
        return self._has_server_session

    @property
    def resuming(self) -> bool:
        """The control connection was lost and the session is being resumed."""
        task = self._resume_task
        return task is not None and not task.done()

    @property
    def reattaching(self) -> bool:
        """A media connection was lost and is being replaced."""
        task = self._reattach_task
        return task is not None and not task.done()

    @property
    def connected(self) -> bool:
        """False once the control connection has ended, for any reason."""
        return (
            self._ws is not None and not self._ws.closed
            and self._reader_task is not None and not self._reader_task.done()
        )

    @property
    def base_url(self) -> str:
        host = self.host.strip("[]")
        if ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{self.port}"

    @property
    def credential(self) -> str | None:
        """What a server that requires pairing gave this device (PROTOCOL §7.1),
        sent with every request from now on. None: nothing is sent."""
        return self._credential

    @credential.setter
    def credential(self, value: str | None) -> None:
        self._credential = value
        self._http.headers.pop("Authorization", None)
        if value is not None:
            self._http.headers["Authorization"] = f"Bearer {value}"

    async def connect(self) -> dict:
        self._ws = await self._open_control()
        # A connection a release by resume retired does not make this one's
        # loss an expected end.
        self._released_by_resume = False
        self._reader_task = asyncio.create_task(self._control_reader())
        self.capabilities = await self._request(
            "capabilities", "hello",
            protocol_version=PROTOCOL_VERSION, client_name="relay-client-core",
            display={"w": 0, "h": 0},
        )
        return self.capabilities

    async def _open_control(self) -> aiohttp.ClientWebSocketResponse:
        """The control WebSocket, refusing one a redirect took elsewhere:
        a resume token goes only to the host and port that issued it."""
        ws = await self._http.ws_connect(
            f"{self.base_url}/control", heartbeat=CONTROL_HEARTBEAT_S,
        )
        response = getattr(ws, "_response", None)
        url = getattr(response, "url", None)
        if url is not None and url.origin() != yarl.URL(self.base_url).origin():
            await ws.close()
            raise ConnectionError(f"the control connection was redirected to {url.origin()}")
        return ws

    async def _send(self, type_: str, **fields) -> None:
        task = self._resume_task
        resuming_here = task is not None and asyncio.current_task() is task
        if not resuming_here:
            await self._await_resume()
            if type_ in ("play", "pause") and self._playback_intent is not None:
                # A newer toggle may have gone out while this one waited: the
                # newest one is the state to ask for (the server ignores a
                # state it is already in).
                type_ = "play" if self._playback_intent == "playing" else "pause"
        data = json.dumps({"type": type_, **fields})
        assert self._ws is not None
        reader = self._reader_task  # the reader of the connection written to
        try:
            await self._ws.send_str(data)
        except (ConnectionError, RuntimeError):
            # The connection failed under this write, before its reader saw
            # it end. A resumable session is resumed instead, and nothing is
            # written again: the resume's catch-up sends the newest seek and
            # play/pause the server lacks (a seek's waiter stays registered
            # meanwhile), and a buffer report is sampled afresh.
            if (resuming_here or type_ in _NOT_RESUMED
                    or not await self._control_resumed(reader)):
                raise

    async def _await_resume(self, waited: bool = False) -> None:
        """Wait out a resume in progress: a message made during a dropout
        is sent once the session is resumed, or fails with it. Each wake-up
        checks again, so a resume that succeeded and was lost again before
        this waiter ran is waited out too, never written into mid-handshake."""
        while True:
            deciding = self._deciding
            if deciding is not None and not deciding.done():
                await asyncio.wait([deciding])  # whether the loss is resumed
                waited = True
                continue
            task = self._resume_task
            if task is not None and not task.done():
                await asyncio.wait([task])
                waited = True
                continue
            if not waited or self.connected:
                return
            reader = self._reader_task
            if reader is not None and not reader.done():
                # Resumed, then lost again: its reader is about to see it
                # and decide on the next resume.
                await asyncio.wait([reader], timeout=CONTROL_HEARTBEAT_S * 1.5)
                if reader.done():
                    continue
            raise ConnectionError("control connection lost")

    async def _request(self, expect: str, type_: str, timeout: float = 30,
                       keepalive: bool = False, **fields) -> dict:
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        key = (expect, fields["epoch"]) if expect == "seek_ready" else expect
        if key in self._pending:
            raise RuntimeError(f"a {expect} request is already pending")
        self._pending[key] = fut
        self._last_activity = time.monotonic()
        try:
            try:
                await self._send(type_, **fields)
            except (ConnectionError, RuntimeError):
                # The answer (a reply or a refusal) can arrive before the write
                # reports its failure: the answer is what counts.
                if not fut.done() or fut.cancelled():
                    raise
            if not keepalive:
                return await asyncio.wait_for(fut, timeout=timeout)
            # Inactivity deadline: progress keepalives push it out, so a
            # building server remains alive while a silent one still fails.
            while True:
                remaining = self._last_activity + timeout - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"{type_}: no reply or progress for {timeout:.0f}s")
                try:
                    return await asyncio.wait_for(
                        asyncio.shield(fut), timeout=min(remaining, 2.0))
                except asyncio.TimeoutError:
                    continue
        except BaseException:
            if self._pending.get(key) is fut:
                del self._pending[key]
            fut.cancel()
            raise

    async def _control_reader(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if raw.type != aiohttp.WSMsgType.TEXT:
                    continue
                msg = json.loads(raw.data)
                mtype = msg.get("type")
                if mtype == "session_progress":
                    self._last_activity = time.monotonic()
                    if self.on_progress is not None:
                        try:
                            self.on_progress(msg)
                        except Exception:
                            log.exception("on_progress callback failed")
                    continue
                if mtype == "seek_progress":
                    # Purely informational: seek_ready already acked the epoch, so
                    # this never resolves a pending request.
                    self._seek_progress_seen += 1
                    if self.on_seek_progress is not None:
                        try:
                            self.on_seek_progress(msg)
                        except Exception:
                            log.exception("on_seek_progress callback failed")
                    continue
                if mtype == "session_opened" and "session_opened" in self._pending:
                    self._installing = asyncio.get_running_loop().create_future()
                if mtype == "state":
                    self.state = msg["state"]
                elif mtype == "seek_ready":
                    # Before the waiting seek() resumes: the epoch's media can
                    # be loaded as soon as it arrives (PROTOCOL §3.6).
                    self._apply_epoch_mapping(msg)
                elif mtype == "error":
                    log.warning("server error: %s", msg)
                    self.errors.append(msg)
                    if (msg.get("fatal") and self.session is not None
                            and self.source_error is None):
                        # The server closes the session next, which ends the
                        # downlink.
                        self.source_error = msg.get("message") or "The server ended the session"
                    # Requests are sequential; an error while any request is
                    # pending is that request's answer — fail it immediately.
                    for fut in self._pending.values():
                        if not fut.done():
                            fut.set_exception(
                                ServerError(msg.get("code"), msg.get("message", ""))
                            )
                    self._pending.clear()
                key = (mtype, msg.get("epoch")) if mtype == "seek_ready" else mtype
                fut = self._pending.pop(key, None)
                if fut is not None and not fut.done():
                    fut.set_result(msg)
        finally:
            self._control_ended()

    def _control_ended(self) -> None:
        """The control reader has ended: the connection is gone.

        Wakes a teardown/open/seek request at once instead of stranding it
        until its timeout. A resumable session is resumed on a new connection
        instead (docs/PROTOCOL.md §1.2); a pending seek then waits for it.
        """
        resuming = self.resuming
        ws = self._ws
        if ws is not None and ws.close_code == CLOSE_SESSION_TAKEN_OVER:
            # Another connection resumed this session: taking it back would
            # only start a tug of war. The session is lost to this client.
            log.warning("the session was resumed on another connection")
            self._taken_over = True
        resume = not resuming and self._can_resume()
        for key, fut in list(self._pending.items()):
            if (resuming or resume) and isinstance(key, tuple) and key[0] == "seek_ready":
                continue  # answered or sent again once resumed (_catch_up)
            if not fut.done():
                fut.set_exception(ConnectionError("control connection closed"))
            del self._pending[key]
        if self._closing or resuming or self._released_by_resume:
            # Resuming: this was an attempt's connection, and the attempt
            # reports it. Released: the server ends a connection after a
            # teardown, and wait_session_released expects that.
            return
        installing = self._installing
        if installing is not None and not installing.done():
            # session_opened arrived, and open_session has yet to install
            # it: its token decides whether this loss is resumed.
            self._deciding = asyncio.ensure_future(self._decide_after_install(installing))
            return
        self._decide_control_lost(resume)

    async def _decide_after_install(self, installing: asyncio.Future) -> None:
        await asyncio.wait([installing])
        if not (self._closing or self.resuming or self._released_by_resume):
            self._decide_control_lost(self._can_resume())

    def _decide_control_lost(self, resume: bool) -> None:
        if resume:
            self._resume_task = asyncio.create_task(self._resume_loop())
            self._notify("on_reconnecting")
            return
        if self._taken_over:
            self._end_media("The session was resumed on another connection")
        self._notify("on_disconnected")

    def _notify(self, hook: str) -> None:
        callback = getattr(self, hook, None)
        if callback is None:
            return
        try:
            callback()
        except Exception:
            log.exception("%s callback failed", hook)

    # -- resume (docs/PROTOCOL.md §1.2) ------------------------------------------

    def _can_resume(self) -> bool:
        session = self.session
        return (
            session is not None and session.resume_token is not None
            and self._has_server_session and not self._closing and not self._tearing_down
            and not self._taken_over
        )

    async def _resume_loop(self) -> None:
        session = self.session
        assert session is not None
        loop = asyncio.get_running_loop()
        # The server holds the session for its grace period from when it
        # notices the loss: at most a heartbeat window after this end did.
        deadline = loop.time() + (session.resume_grace_s or 0.0) + CONTROL_HEARTBEAT_S * 1.5
        delays = iter(RESUME_RETRY_DELAYS_S)
        renewed = False
        log.warning("control connection lost; resuming session %s", session.session_id)
        while True:
            self._last_activity = time.monotonic()  # keeps a pending seek waiting
            self._resume_asked = False
            try:
                async with asyncio.timeout(RESUME_ATTEMPT_TIMEOUT_S):
                    reply, media = await self._resume_once(session)
                    await self._catch_up(reply)
            except ServerError as err:
                log.warning("server refused to resume session %s: %s", session.session_id, err)
                break
            except (OSError, aiohttp.ClientError, asyncio.TimeoutError, RuntimeError,
                    ValueError) as err:
                # Not its repr, which holds the request's headers.
                log.info("resume attempt failed: %s: %s", type(err).__name__, err)
            else:
                # No await between this check and success: a connection that
                # dropped again during the catch-up is another attempt.
                if self.connected:
                    log.info("resumed session %s", session.session_id)
                    if not self._media_intact(reply, media) or self._uplink_lost:
                        self._media_lost("A media connection to the server was lost")
                    self._notify("on_reconnected")
                    return
                log.info("resumed connection dropped again")
            if self._resume_asked and not renewed:
                # The server may have taken the session over before this
                # attempt failed, and closing it (not normally) starts a new
                # hold there. Once per outage, so unanswered takeovers cannot
                # keep recovery going for ever.
                renewed = True
                deadline = max(deadline, loop.time() + (session.resume_grace_s or 0.0)
                               + CONTROL_HEARTBEAT_S * 1.5)
            await self._drop_control()
            remaining = deadline - loop.time()
            if remaining <= 0 or self._taken_over:
                break
            # The last wait is cut short, and one more attempt follows it.
            await asyncio.sleep(min(next(delays, RESUME_RETRY_MAX_S), remaining))
        await self._drop_control()
        log.warning("could not resume session %s", session.session_id)
        # On the next loop turn, when `resuming` already reads False.
        loop.call_soon(self._resume_failed)

    async def _resume_once(self, session: SessionInfo) -> tuple[dict, tuple[bool, bool]]:
        """The server's snapshot, and the media connections this client had
        set up just before asking for it: one still being attached when the
        snapshot was taken is not a lost one."""
        self._ws = await self._open_control()
        self._reader_task = asyncio.create_task(self._control_reader())
        self.capabilities = await self._request(
            "capabilities", "hello",
            protocol_version=PROTOCOL_VERSION, client_name="relay-client-core",
            display={"w": 0, "h": 0},
        )
        if self.capabilities.get("session_resume") is not True:
            # Another server now (a rollback, another network): the token is
            # a credential, and this one has no use for it.
            raise ServerError("resume_unsupported", "the server does not resume sessions")
        if not _same_server(self._session_server_id, self.capabilities):
            raise ServerError("resume_other_server", "another server answers at this address")
        media = self._media_expected()
        self._resume_asked = True
        reply = await self._request(
            "session_resumed", "resume_session",
            session_id=session.session_id, resume_token=session.resume_token,
        )
        return reply, media

    async def _drop_control(self) -> None:
        """Close a failed attempt's connection and wait for its reader."""
        ws, reader = self._ws, self._reader_task
        if ws is not None and not ws.closed:
            try:
                # Not a normal close (1000), which the server reads as the
                # client ending the session: the server may have handed the
                # session to this connection already, and must hold it again.
                # A blackholed peer never answers the close handshake.
                await asyncio.wait_for(
                    ws.close(code=CLOSE_RESUME_ABANDONED,
                             message=b"resume attempt abandoned"), 2.0)
            except (asyncio.TimeoutError, OSError, aiohttp.ClientError, RuntimeError):
                pass
        if reader is not None:
            if not reader.done():
                reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    def _media_expected(self) -> tuple[bool, bool]:
        """(downlink, uplink): the media connections this client has set up."""
        ready = self._downlink_ready
        downlink = (ready is not None and ready.done() and not ready.cancelled()
                    and ready.exception() is None)
        return downlink, self._uplink_writer is not None

    @staticmethod
    def _media_intact(reply: dict, expected: tuple[bool, bool]) -> bool:
        downlink, uplink = expected
        return not ((downlink and reply.get("downlink_attached") is False)
                    or (uplink and reply.get("uplink_attached") is False))

    def _end_media(self, reason: str) -> None:
        """End the downlink queue: its consumer stops playback and tears the
        session down, as for any ended downlink."""
        log.warning("%s; ending playback", reason)
        if self.source_error is None:
            self.source_error = reason
        self._down_q.close()

    # -- replacing media connections (docs/PROTOCOL.md §1.3) ------------------------

    def _can_reattach(self) -> bool:
        return (
            self.on_media_reattached is not None and self._can_resume()
            and (self.capabilities or {}).get("media_reattach") is True
            and self.state != "closed" and self.source_error is None
            and not any(error.get("fatal") for error in self.errors)
        )

    def _media_lost(self, reason: str) -> None:
        if not self._start_reattach():
            self._end_media(reason)

    def _start_reattach(self) -> bool:
        """Replace the media connections, unless that is under way. False when
        this session cannot: the caller ends playback as it always has."""
        if self.reattaching:
            return True
        if not self._can_reattach():
            return False
        log.warning("a media connection was lost; replacing it")
        self._media_gone = False
        self._reattach_task = asyncio.create_task(self._reattach_loop())
        if not self._epoch_complete:
            self._notify("on_media_lost")
        return True

    @property
    def _epoch_complete(self) -> bool:
        """All of the current epoch has arrived: nothing is missed yet."""
        return self._downlink_eos_epoch == self.epoch

    async def _reattach_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._uplink_task is not None:
            self._uplink_task.cancel()  # its epoch is over; the next seek starts one
        control = None  # the control connection that the deadline goes by
        deadline, delays = 0.0, iter(())
        last, self._replaced = self._replaced, None
        if (last is not None and last[0] == self._downlink_media_total
                and loop.time() - last[1] < MEDIA_SILENCE_S):
            # Lost again before it brought any video: go on with what that
            # replacement had left, or this could be repeated for ever.
            _, _, control, deadline, delays = last
        while True:
            self._drop_media()
            if control is self._ws and self.connected:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    if self._epoch_complete:
                        # What was received plays to its end; only a seek needs more.
                        self._media_gone = True
                    else:
                        self._end_media(_MEDIA_LOST)
                    return
                await asyncio.sleep(min(next(delays, RESUME_RETRY_MAX_S), remaining))
            try:
                # The seek that follows needs the control connection, and the
                # dropout that took it may last.
                await self._await_resume(waited=True)
            except ConnectionError:
                self._end_media("The connection to the server was lost")
                return
            if control is not self._ws:
                control = self._ws
                deadline = loop.time() + MEDIA_REATTACH_S
                delays = iter(RESUME_RETRY_DELAYS_S)
            try:
                async with asyncio.timeout(
                        min(RESUME_ATTEMPT_TIMEOUT_S, max(1.0, deadline - loop.time()))):
                    await self._connect_media()
                if self._downlink_over:
                    raise ConnectionError("the new downlink was lost at once")
            except MediaRejectedError:
                self._end_media("The server ended the session")
                return
            except (OSError, EOFError, asyncio.TimeoutError) as err:
                log.info("could not replace the media connections: %r", err)
            else:
                log.info("media connections replaced")
                self._uplink_lost = False
                self._replaced = (
                    self._downlink_media_total, loop.time(), control, deadline, delays)
                # On the next loop turn, when `reattaching` already reads False.
                loop.call_soon(self._reattached)
                return

    def _check_silence(self) -> None:
        """Every half second: replace a connection that has stopped bringing
        the video the consumer waits for."""
        now = time.monotonic()
        received = self._downlink_bytes_total
        mark = (received, self.epoch, self._seek_progress_seen)
        # A gap between checks was a resume of the control connection, or this
        # computer asleep: the server gets its time after it.
        watched = now - self._silence_checked < 5.0
        self._silence_checked = now
        if (mark != self._silence_mark or not watched or not self.starved
                or self._epoch_complete or self._source_reading or self.reattaching
                or not self._can_reattach()):
            self._silence_mark, self._silence_since = mark, now
            return
        opening = self.epoch == 0 and received == 0
        if now - self._silence_since < (MEDIA_FIRST_SILENCE_S if opening else MEDIA_SILENCE_S):
            return
        media = self._downlink_media_total
        if media == self._silence_replaced_at:
            self._end_media("The server stopped sending video")  # over new connections too
            return
        log.warning("no video for %.0f s", now - self._silence_since)
        self._silence_replaced_at = media
        self._start_reattach()

    def _reattached(self) -> None:
        if not (self._epoch_complete or self.reattaching
                or self._closing or self._tearing_down):
            self._notify("on_media_reattached")

    def _drop_media(self) -> None:
        """Let go of the media connections, keeping what was received."""
        self._abandon_downlink()
        if self._uplink_watch is not None:
            self._uplink_watch.cancel()
        writer, self._uplink_writer = self._uplink_writer, None
        if writer is not None:
            writer.transport.abort()

    async def _catch_up(self, reply: dict) -> None:
        """Catch up with what the server said while the connection was gone.
        Raises when a message it sends fails: that attempt failed."""
        if isinstance(reply.get("state"), str):
            self.state = reply["state"]
        self._last_activity = time.monotonic()
        self._apply_epoch_mapping(reply)  # when it describes the current epoch
        server_epoch = reply.get("epoch")
        for key, fut in list(self._pending.items()):
            if not (isinstance(key, tuple) and key[0] == "seek_ready"):
                continue
            epoch = key[1]
            if type(server_epoch) is int and epoch <= server_epoch:
                # It arrived; its seek_ready did not.
                self._pending.pop(key)
                if not fut.done():
                    fut.set_result({
                        "type": "seek_ready", "epoch": epoch,
                        **{field: reply[field] for field in ("downlink_color", "downlink_mapping")
                           if field in reply and epoch == server_epoch},
                    })
            elif self._last_seek is not None and self._last_seek[0] == epoch:
                # It never arrived. A seek still waiting to be sent sends it
                # too; the server ignores an epoch it already has.
                await self._send("seek", epoch=epoch, **self._last_seek[1])
        # A play or pause written just before the loss may never have arrived.
        intent = self._playback_intent
        if intent is not None and reply.get("state") in ("open", "playing", "paused") \
                and reply["state"] != intent:
            await self._send("play" if intent == "playing" else "pause")

    def _resume_failed(self) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(ConnectionError("control connection lost"))
        self._pending.clear()
        if not self._closing and not self._tearing_down:
            # Wake a media consumer waiting on a half-open downlink (the CLI
            # installs no on_disconnected).
            self._end_media(
                "The session was resumed on another connection" if self._taken_over
                else "The connection to the server was lost")
            self._notify("on_disconnected")

    async def open_session(self, cfg: SessionConfig) -> SessionInfo:
        if cfg.source not in ("uplink", "server_file"):
            raise ValueError(f"unknown session source: {cfg.source}")
        if cfg.aux_tracks not in ("external", "muxed"):
            raise ValueError(f"unknown auxiliary-track mode: {cfg.aux_tracks}")
        if cfg.source != "server_file" and cfg.aux_tracks != "external":
            raise ValueError("muxed auxiliary tracks require a server_file session")
        if cfg.aux_attachments not in ("embedded", "cached"):
            raise ValueError(f"unknown auxiliary attachment mode: {cfg.aux_attachments}")
        if cfg.aux_attachments == "cached" and cfg.aux_tracks != "muxed":
            raise ValueError("cached attachments require muxed auxiliary tracks")
        if cfg.high_bit_depth not in (None, "hdr", "all"):
            raise ValueError(f"unknown high bit depth mode: {cfg.high_bit_depth}")
        buffer_target_ms = parse_buffer_target_ms(cfg.buffer_target_ms)
        if cfg.buffer_target_ms is not None and buffer_target_ms is None:
            raise ValueError(f"invalid buffer target: {cfg.buffer_target_ms!r}")
        if self._closing:
            raise ConnectionError("client is closing")
        self.buffer_target_ms = None  # the consumer sizes it for this session
        video, duration_s, chapters = None, None, []
        capabilities = self.capabilities or {}
        settings = settings_fields(cfg, capabilities)
        if cfg.source == "uplink":
            owner = _SourceOpening(cfg.path, probe_hdr10plus="display_target" in settings)
            # Use an executor Future, not another asyncio Task: cancellation
            # of all loop tasks must not discard a native worker's result.
            opening = self._loop.run_in_executor(None, owner.run)
            try:
                await asyncio.shield(opening)
            except asyncio.CancelledError:
                track = owner.abandon()
                opening.add_done_callback(_observe_source_cleanup)
                if track is not None:
                    cleanup = self._loop.run_in_executor(None, track.close)
                    cleanup.add_done_callback(_observe_source_cleanup)
                raise
            if self._closing:
                track = owner.abandon()
                if track is not None:
                    cleanup = self._loop.run_in_executor(None, track.close)
                    cleanup.add_done_callback(_observe_source_cleanup)
                raise ConnectionError("client closed while opening source")
            track, video, duration_s, chapters = owner.take()
            self.track = track
        model = cfg.model
        source_size = None
        if video is not None and video.get("width") and video.get("height"):
            source_size = (video["width"], video["height"])
        source = ("uplink" if cfg.source == "uplink" else
                  {"type": "server_file", "path": cfg.path})
        # keepalive=True: a cold TensorRT engine build at session open can run
        # for minutes; the server's session_progress ticks keep the request
        # alive (OPEN_SESSION_TIMEOUT_S is a window of *inactivity*, not a cap
        # on total build time).
        file_info = {"name": cfg.path, "duration_s": duration_s}
        if chapters:
            file_info["chapters"] = chapters
        fields = {
            "source": source,
            "file": file_info,
            **settings,
            "aux_tracks": cfg.aux_tracks,
            "aux_attachments": cfg.aux_attachments,
        }
        if buffer_target_ms is not None:
            fields["buffer_target_ms"] = buffer_target_ms
        if cfg.resume and capabilities.get("session_resume") is True:
            fields["resume"] = True
        if video is not None:
            fields["video"] = video
        try:
            self._has_server_session = True
            self._taken_over = False  # scoped to the session being opened
            msg = await self._request(
                "session_opened", "open_session",
                timeout=OPEN_SESSION_TIMEOUT_S, keepalive=True, **fields,
            )
        except BaseException:
            self._finish_installing()
            if self.track is not None:
                track = self.track
                self.track = None
                await asyncio.to_thread(track.close)
            raise
        try:
            self.session = self._session_info(msg, cfg, fields, model, source_size)
            self._session_server_id = capabilities.get("server_id")
        finally:
            self._finish_installing()
        return self.session

    def _finish_installing(self) -> None:
        installing, self._installing = self._installing, None
        if installing is not None and not installing.done():
            installing.set_result(None)

    def _session_info(self, msg: dict, cfg: SessionConfig, fields: dict, model: str,
                      source_size: tuple[int, int] | None) -> SessionInfo:
        return SessionInfo(
            session_id=msg["session_id"],
            media_port=msg["media_port"],
            uplink_token=msg["uplink_token"],
            downlink_token=msg["downlink_token"],
            downlink_codec=msg["downlink_codec"],
            downlink_extradata=base64.b64decode(msg["downlink_extradata_b64"])
            if msg.get("downlink_extradata_b64")
            else None,
            downlink_width=msg["downlink_width"],
            downlink_height=msg["downlink_height"],
            downlink_container=msg.get("downlink_container"),
            source=msg.get("source", cfg.source),
            time_base=Fraction(*msg["time_base"]) if msg.get("time_base") else None,
            duration_s=msg.get("duration_s"),
            avg_rate=Fraction(*msg["avg_rate"]) if msg.get("avg_rate") else None,
            fit_mode=msg.get("fit_mode", cfg.fit_mode),
            resize_algorithm=msg.get("resize_algorithm", cfg.resize_algorithm),
            chapters=msg.get("chapters") or None,
            aux_tracks=msg.get("aux_tracks", "external"),
            aux_attachments=msg.get("aux_attachments", "embedded"),
            attachment_manifest=msg.get("attachment_manifest") or None,
            attachment_token=msg.get("attachment_token"),
            source_has_audio=(
                msg["source_has_audio"] if type(msg.get("source_has_audio")) is bool else None
            ),
            source_has_auxiliary=(
                msg["source_has_auxiliary"]
                if type(msg.get("source_has_auxiliary")) is bool else None
            ),
            model=model,
            model_skipped_by_bounds=msg.get("model_skipped_by_bounds") is True,
            source_size=source_size,
            downlink_bit_depth=(
                msg["downlink_bit_depth"] if msg.get("downlink_bit_depth") in (8, 10) else 8
            ),
            downlink_color=(
                msg["downlink_color"] if isinstance(msg.get("downlink_color"), dict) else None
            ),
            downlink_dolby_vision=msg.get("downlink_dolby_vision") is True,
            source_bit_depth=(
                msg["source_bit_depth"] if type(msg.get("source_bit_depth")) is int else None
            ),
            display_target=cfg.display_target if "display_target" in fields else None,
            downlink_mapping=(
                msg["downlink_mapping"] if isinstance(msg.get("downlink_mapping"), dict) else None
            ),
            buffer_target_ms=_confirmed_buffer_target_ms(msg.get("buffer_target_ms")),
            **_confirmed_resume(msg, asked="resume" in fields),
        )

    async def prepare_attachments(self, cache_root: Path) -> Path | None:
        """Materialize negotiated cached fonts before mpv loads the epoch."""
        if self._closing:
            raise ConnectionError("client is closing")
        session = self.session
        if session is None or session.aux_attachments != "cached":
            return None
        token = session.attachment_token
        if not token:
            raise RuntimeError("cached attachment session omitted its token")
        previous_view = self._attachment_view_dir
        self._attachment_view_dir = None
        await remove_attachment_view(previous_view)
        if self._closing or self.session is not session:
            raise ConnectionError("client closed while preparing attachments")
        view = await materialize_attachment_cache(
            self._http,
            self.base_url,
            session.session_id,
            session.attachment_manifest or [],
            token,
            Path(cache_root),
        )
        if self._closing or self.session is not session:
            # close() may have finished while a disk worker created this view.
            # It never owned that unpublished lease, so the opening operation
            # must release it rather than assigning it to an already closed client.
            await remove_attachment_view(view)
            raise ConnectionError("client closed while preparing attachments")
        self._attachment_view_dir = view
        return self._attachment_view_dir

    async def fetch_library_page(
        self, path: str = "", *, cursor: str | None = None, limit: int = 100,
        sort: str | None = None,
    ) -> dict:
        """Fetch one page of a directory's immediate children."""
        params = {"path": path, "limit": str(limit)}
        if sort is not None:
            params["sort"] = sort
        if cursor is not None:
            params["cursor"] = cursor
        async with self._http.get(
            f"{self.base_url}/library", params=params,
        ) as response:
            if response.status == 401:
                raise ServerError("pairing_required", "this device is no longer paired with the server")
            response.raise_for_status()
            payload = await response.json()
            return {
                "tree": payload["tree"],
                "next_cursor": payload.get("next_cursor"),
            }

    def media_url(self, relative_path: str) -> str:
        path = quote(relative_path, safe="/")
        return f"{self.base_url}/media/{path}"

    # -- media ------------------------------------------------------------------

    async def attach_media(self) -> None:
        await self._connect_media()
        self._report_task = asyncio.create_task(self._buffer_report_loop())

    async def _connect_media(self) -> None:
        assert self.session is not None
        up_r = up_w = None
        if self.session.uplink_token is not None:
            up_r, up_w = await asyncio.open_connection(self.host, self.session.media_port)
            try:
                up_w.write(build_handshake(DIR_UPLINK, self.session.uplink_token))
                await up_w.drain()
                if await up_r.readexactly(1) != b"\x00":
                    raise MediaRejectedError("uplink handshake rejected")
            except BaseException:
                up_w.transport.abort()
                raise
            self._uplink_writer = up_w
        self._downlink_stop = threading.Event()
        self._downlink_over = False
        self._downlink_ready = self._loop.create_future()
        self._downlink_thread = threading.Thread(
            target=self._downlink_receiver_work,
            args=(self._downlink_stop, self._downlink_ready),
            name="relay-downlink",
            daemon=True,
        )
        self._downlink_thread.start()
        try:
            await asyncio.wait_for(asyncio.shield(self._downlink_ready), timeout=30)
            if up_r is not None and (up_r.at_eof() or up_r.exception() is not None):
                raise ConnectionError("the uplink was lost before the downlink was there")
        except BaseException:
            if not self._downlink_ready.done():
                self._downlink_ready.cancel()
            elif not self._downlink_ready.cancelled():
                self._downlink_ready.exception()  # retrieved, if a cancellation came first
            self._drop_media()
            raise
        if up_r is not None:
            self._uplink_watch = asyncio.create_task(self._watch_uplink(up_r, up_w))

    async def start_uplink(self, from_pts: int | None = None, discontinuity: bool = False,
                           epoch: int | None = None) -> None:
        if self.track is None:
            return
        if epoch is None:
            epoch = self.epoch
        # The demuxer is single-threaded state: the old task must be fully done
        # before we seek it and start a new epoch's iteration.
        if self._uplink_task is not None:
            self._uplink_task.cancel()
            try:
                await self._uplink_task
            except (asyncio.CancelledError, Exception):
                pass
        # Bind the epoch NOW, not when the task first runs: a rapid follow-up
        # seek can bump self.epoch before the task is scheduled, and a stale
        # task stamping the new epoch interleaves two streams of one epoch
        # (docs/PROTOCOL.md §4 forbids exactly this).
        if (epoch != self.epoch or self.track is None or self._closing
                or self.reattaching):  # the seek that follows starts it
            return
        # Claim the demux iterator here, on the event loop, never on a worker.
        # packets() only takes a new iterator generation (the seek and every
        # read run later, on the pump's worker), but a cancelled to_thread
        # keeps running: an obsolete pump whose worker claimed its iterator
        # after this one superseded it, and this epoch's stream ended early.
        self._uplink_generation += 1
        iterator = self.track.packets(from_pts)
        self._uplink_task = asyncio.create_task(
            self._uplink_loop(iterator, self._uplink_generation, discontinuity, epoch))

    async def _uplink_loop(self, iterator, generation: int, discontinuity: bool,
                           epoch: int) -> None:
        assert self.track is not None and self._uplink_writer is not None
        first = True

        def next_batch() -> list:
            batch = []
            for info in iterator:
                batch.append(info)
                if len(batch) >= _UPLINK_BATCH:
                    break
            return batch

        def current() -> bool:
            # VideoTrack ends a superseded iterator quietly, just as it ends at
            # the end of the file. Only the newest pump of the current epoch
            # may take a short batch for the end of the source.
            return (epoch == self.epoch and generation == self._uplink_generation
                    and not self._closing)

        async def send(data: bytes) -> bool:
            try:
                self._uplink_writer.write(data)
                await self._uplink_writer.drain()
            except OSError as err:
                # The server closed the uplink (its session is ending, which
                # the control channel reports) or the connection dropped: not
                # a source failure, whatever errno the socket gave.
                log.info("uplink closed: %r", err)
                if current():
                    # Left to the control channel to explain, unless a resume
                    # follows: a server blocked feeding its pipeline may not
                    # have noticed, and its snapshot still reports the uplink.
                    # Nor may one already resumed: if nothing ends the session
                    # shortly, the downlink would wait for input for ever.
                    self._uplink_lost = True
                    if not self._start_reattach():
                        self._loop.call_later(_UPLINK_LOSS_GRACE_S, self._uplink_loss_check)
                return False
            return True

        try:
            while True:
                # One thread hop + one drain per batch: per-packet round-trips
                # need ~2 loop turns each and starve the server when the GUI
                # loop is slow (see _UPLINK_BATCH above).
                self._source_reading = True
                try:
                    batch = await asyncio.to_thread(next_batch)
                finally:
                    self._source_reading = False
                if not current():
                    return
                buf = bytearray()
                for info in batch:
                    pkt = self.track.media_packet(info, epoch,
                                                  discontinuity=discontinuity and first)
                    first = False
                    buf += encode_packet(pkt)
                if buf and not await send(bytes(buf)):
                    return
                if len(batch) < _UPLINK_BATCH:  # iterator exhausted
                    break
            if current():
                await send(encode_packet(MediaPacket(payload=b"", flags=FLAG_EOS, epoch=epoch)))
        except asyncio.CancelledError:
            raise
        except Exception as err:
            # Reading the source failed (an SMB read, a damaged file). PyAV
            # raises OSError subclasses, ConnectionResetError among them, so
            # only the call site tells this apart from a closed uplink. A pump
            # a seek already replaced stays quiet: its successor reads anew.
            if current():
                self._fail_source(err)

    async def _watch_uplink(self, reader: asyncio.StreamReader,
                            writer: asyncio.StreamWriter) -> None:
        """Notice a lost uplink that nothing is being written to: the pump may
        have handed its last packets to the socket, and the server then waits
        for ever for what was lost on the way."""
        try:
            await reader.read(1)  # the server sends nothing here: this is the end
        except OSError:
            pass
        if writer is self._uplink_writer:
            self._start_reattach()

    def _uplink_loss_check(self) -> None:
        if (self._uplink_lost and self.session is not None and not self._closing
                and not self._tearing_down and not self.resuming):
            self._end_media("A media connection to the server was lost")

    def _fail_source(self, err: Exception) -> None:
        """End this session's media after reading the local source failed.

        The server would otherwise wait for packets indefinitely. Record why
        and end the downlink queue (get() returns None, without EOS): its
        consumer stops playback and the session's owner tears down, as for
        any ended downlink.
        """
        log.warning("source read failed, ending playback: %r", err, exc_info=err)
        self.source_error = f"Could not read the source file: {str(err) or type(err).__name__}"
        self._down_q.close()

    @staticmethod
    def _finish_downlink_setup(future: asyncio.Future, error: Exception | None = None) -> None:
        if future.done():
            return
        if error is None:
            future.set_result(None)
        else:
            future.set_exception(error)

    def _downlink_receiver_work(self, stop: threading.Event, opened: asyncio.Future) -> None:
        """Blocking high-throughput media receiver, isolated from qasync.

        ``stop`` and ``opened`` are this connection's: it can still be
        connecting when it was given up on and a newer one has its own."""
        assert self.session is not None
        sock: socket.socket | None = None
        ready = False
        batch: list[MediaPacket | None] = []
        try:
            sock = socket.create_connection(
                (self.host, self.session.media_port), timeout=30
            )
            sock.settimeout(None)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _DOWNLINK_SOCKET_BUFFER)
            except OSError:
                pass  # platform buffer limits vary; blocking large reads still fix qasync pacing
            with self._downlink_socket_lock:
                if stop.is_set():
                    return
                self._downlink_socket = sock
            sock.sendall(build_handshake(DIR_DOWNLINK, self.session.downlink_token))
            reply = sock.recv(1)
            if not reply:
                raise ConnectionError("the server closed the downlink during its handshake")
            if reply != b"\x00":
                raise MediaRejectedError("downlink handshake rejected")
            ready = True
            try:
                self._loop.call_soon_threadsafe(self._finish_downlink_setup, opened)
            except RuntimeError:
                return

            def received(count: int) -> None:
                # Also of a packet that is not complete yet: one can take
                # longer than a silent connection is given (_check_silence).
                with self._downlink_stats_lock:
                    self._downlink_bytes_total += count

            while not stop.is_set():
                pkt = read_packet_sync(sock, received)
                if pkt.eos:
                    self._downlink_eos_epoch = pkt.epoch
                with self._downlink_stats_lock:
                    self._downlink_packets_total += 1
                    self._downlink_media_total += not pkt.discontinuity
                ready_batch = _take_downlink_batch(batch, pkt, self.epoch)
                if ready_batch is not None:
                    if not self._down_q.put_batch_from_thread(ready_batch):
                        return
        except (EOFError, OSError, ConnectionError, RuntimeError, ValueError) as err:
            if not ready:
                try:
                    self._loop.call_soon_threadsafe(self._finish_downlink_setup, opened, err)
                except RuntimeError:
                    pass
            elif not stop.is_set():
                log.info("downlink closed: %r", err)
        finally:
            if ready and batch and not stop.is_set():
                current = self.epoch
                batch = [p for p in batch if p is None or p.epoch >= current]
                self._down_q.put_batch_from_thread(batch)
            if ready and not stop.is_set():
                try:
                    self._loop.call_soon_threadsafe(self._downlink_ended, stop)
                except RuntimeError:
                    pass  # event loop already closed
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            with self._downlink_socket_lock:
                if self._downlink_socket is sock:
                    self._downlink_socket = None

    def _downlink_ended(self, stop: threading.Event) -> None:
        if stop.is_set():
            return
        self._downlink_over = True
        if not self._start_reattach():
            self._down_q.finish()

    def _stop_downlink_receiver(self) -> None:
        self._down_q.close()
        self._abandon_downlink()

    def _abandon_downlink(self) -> None:
        """End the receiver without a word to the consumer."""
        with self._downlink_socket_lock:
            self._downlink_stop.set()
            sock = self._downlink_socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    async def _buffer_report_loop(self) -> None:
        # First report goes out immediately so the server knows the buffer
        # state before the pipeline outruns it.
        while True:
            try:
                # Sampled after any resume in progress, not before it.
                await self._await_resume()
                self._check_silence()
                fields = {"buffered_ms": int(self.buffered_ms)}
                # Normalised like the server reads it; an unusable value is
                # left out rather than ending the reports.
                target_ms = parse_buffer_target_ms(self.buffer_target_ms)
                if target_ms is not None:
                    fields["buffer_target_ms"] = target_ms
                await self._send("buffer_report", **fields)
            except (ConnectionError, RuntimeError) as err:
                # Only a dead control WS lands here. A resumed session goes on
                # reporting on its new connection; otherwise the session is
                # over. The server's pacing decays a silent client's last
                # report, so a lost reporter no longer wedges it, but make the
                # exit loud.
                if await self._control_resumed():
                    continue
                log.warning("buffer report loop exiting: %r", err)
                return
            await asyncio.sleep(0.5)

    async def _control_resumed(self, reader: asyncio.Task | None = None) -> bool:
        """After a failed send: whether the control connection came back.
        ``reader`` is the reader of the connection the send went to (by
        default the current one): a replacement may already be running."""
        deciding = self._deciding
        if deciding is not None and not deciding.done():
            await asyncio.wait([deciding])  # a loss right after session_opened
        if not self.resuming and not self._can_resume():
            return False  # nothing to wait for: fail at once
        if reader is None:
            reader = self._reader_task
        if reader is not None and not reader.done() and not self.resuming:
            # The write saw the connection end before its reader did.
            await asyncio.wait([reader], timeout=CONTROL_HEARTBEAT_S * 1.5)
            if not reader.done():
                return False  # it did not end: the write failed for another reason
        try:
            await self._await_resume(waited=True)
        except ConnectionError:
            return False
        return self.connected and not self._closing

    def downlink_queue(self) -> _ThreadBridgeQueue:
        return self._down_q

    def downlink_stats(self) -> dict:
        """Snapshot receive throughput and the pre-consumer bridge depth."""
        now = time.monotonic()
        with self._downlink_stats_lock:
            total_bytes = self._downlink_bytes_total
            total_packets = self._downlink_packets_total
            elapsed = max(0.001, now - self._downlink_sample_at)
            mbps = (total_bytes - self._downlink_sample_bytes) * 8 / elapsed / 1_000_000
            self._downlink_sample_bytes = total_bytes
            self._downlink_sample_at = now
        return {
            "mbps": mbps,
            "queue_packets": self._down_q.qsize(),
            "total_bytes": total_bytes,
            "total_packets": total_packets,
        }

    # -- transport-level commands --------------------------------------------------

    async def play(self) -> None:
        self._playback_intent = "playing"
        await self._send("play")

    async def pause(self) -> None:
        self._playback_intent = "paused"
        await self._send("pause")

    async def seek(self, target_pts: int, display_target: DisplayTarget | None = None) -> None:
        """Full docs/PROTOCOL.md §4 seek dance. On a session that negotiated
        display mapping (§3.6), every seek names the display for its epoch:
        ``display_target``, else the one already asked for."""
        if self._epoch_complete:
            self._replaced = None  # nothing was missing: that brought no video either
            if self.reattaching:
                self._notify("on_media_lost")  # not missed while all had arrived
        self.epoch += 1
        epoch = self.epoch
        fields = {}
        session = self.session
        if session is not None and session.display_target is not None:
            if display_target is not None:
                session.display_target = display_target
            fields["display_target"] = session.display_target.to_wire()
        # The server may acknowledge only the newest seek. Retire old waiters
        # immediately; an old acknowledgement must never resolve the new one.
        for key, future in list(self._pending.items()):
            if isinstance(key, tuple) and key[0] == "seek_ready":
                self._pending.pop(key)
                if not future.done():
                    future.set_result({"type": "seek_ready", "epoch": key[1]})
        if self._uplink_task is not None:
            self._uplink_task.cancel()
        if self._media_gone:
            self._start_reattach()
        # Drop already-received downlink data.
        try:
            while True:
                self._down_q.get_nowait()
        except asyncio.QueueEmpty:
            pass
        self.buffered_ms = 0
        self._last_seek = (epoch, {"target_pts": target_pts, **fields})
        # keepalive: during a dropout the seek waits for the session to be
        # resumed, and each resume attempt refreshes the deadline.
        msg = await self._request("seek_ready", "seek", keepalive=True,
                                  target_pts=target_pts, epoch=epoch, **fields)
        if msg["epoch"] < self.epoch:
            return  # superseded by a newer seek
        if session is not None and session is self.session:
            self._apply_epoch_mapping(msg)
        if self.track is not None:
            await self.start_uplink(from_pts=target_pts, discontinuity=True, epoch=epoch)

    async def epoch_described(self, epoch: int) -> None:
        """Wait until seek_ready for ``epoch`` has been read, so that the
        session describes that epoch (its colour and display mapping, PROTOCOL
        §3.6). The media connection can deliver the epoch's first bytes
        sooner: a server starts a library file's source before it answers.
        Returns at once when no seek for ``epoch`` is pending, and when the
        seek fails or times out (its caller reports that)."""
        fut = self._pending.get(("seek_ready", epoch))
        if fut is not None and not fut.done():
            await asyncio.wait([fut])

    def _apply_epoch_mapping(self, msg: dict) -> None:
        """A mapped session's epoch may switch between PQ and SDR (PROTOCOL
        §3.6): take seek_ready's downlink_mapping and downlink_color for the
        current epoch. Idempotent; the control reader and seek() both call it."""
        session = self.session
        if session is None or msg.get("epoch") != self.epoch or "downlink_mapping" not in msg:
            return
        mapping = msg.get("downlink_mapping")
        session.downlink_mapping = mapping if isinstance(mapping, dict) else None
        if isinstance(msg.get("downlink_color"), dict):
            session.downlink_color = msg["downlink_color"]

    async def teardown(self) -> None:
        self._tearing_down = True
        for task in (self._uplink_task, getattr(self, "_report_task", None), self._reattach_task):
            if task is not None:
                task.cancel()
        # close() forgets the session; an unacknowledged teardown names it.
        session = getattr(self, "session", None)
        session_id = session.session_id if session is not None else None
        barrier_error: BaseException | None = None
        resume = self._resume_task
        if resume is not None and not resume.done():
            # Not waited for: the next connection takes the session over and
            # tears it down (wait_session_released with the resume token).
            resume.cancel()
            try:
                await asyncio.gather(resume, return_exceptions=True)
            except asyncio.CancelledError:
                self._begin_close()  # local cleanup still runs, as below
                raise
            barrier_error = ConnectionError(
                "control connection was lost and the session not yet resumed"
            )
        elif self._has_server_session and self._ws is not None and not self._ws.closed:
            try:
                await self._request(
                    "closed", "teardown", timeout=TEARDOWN_TIMEOUT_S,
                )
            except asyncio.CancelledError:
                # Cancelling the acknowledgement wait must still release local
                # sockets, demux and fonts. Start the shared cleanup owner now;
                # a slow mounted-file close need not hold the cancelled caller.
                self._begin_close()
                raise
            except (asyncio.TimeoutError, ConnectionError, ConnectionResetError,
                    RuntimeError) as err:
                barrier_error = err
        elif self._has_server_session:
            barrier_error = ConnectionError(
                "control connection was already closed before teardown"
            )
        local_close_failed = False
        try:
            await self.close()
        except BaseException:
            local_close_failed = True
            raise
        finally:
            if barrier_error is not None:
                # /status can report the server's session gone; it cannot
                # clear a server that asked for a restart, nor vouch for a
                # local owner that did not close.
                restart_required = any(
                    error.get("code") == "server_restart_required"
                    for error in getattr(self, "errors", ())
                )
                raise TeardownNotConfirmedError(
                    "server did not confirm native session resource release; "
                    "do not open a replacement session until the server is checked",
                    session_id=(
                        None if local_close_failed or restart_required else session_id
                    ),
                    # Another connection owns the session now: releasing it
                    # with the token would end that owner's playback.
                    resume_token=(
                        session.resume_token
                        if session is not None and not self._taken_over else None),
                    server_id=self._session_server_id,
                ) from barrier_error

    async def wait_session_released(
        self, session_id: str, *, timeout: float = SESSION_RELEASE_TIMEOUT_S,
        interval: float = SESSION_RELEASE_POLL_S,
        request_timeout: float = STATUS_REQUEST_TIMEOUT_S,
        resume_token: str | None = None, resume_server_id: str | None = None,
    ) -> None:
        """Return once the server's /status no longer lists ``session_id``.

        For the connection that replaces one whose teardown went
        unacknowledged (``TeardownNotConfirmedError.session_id``): nothing may
        open a session on that server until this has returned. The server
        lists a session until its native close has returned, and reports a
        close that failed as ``restart_required``; an absent id with that flag
        clear therefore means its encoder and inference owners are released.

        The first poll is immediate, later ones ``interval`` apart. Raises
        TeardownNotConfirmedError when the server says otherwise or cannot
        say: ``restart_required`` is set (checked first, whichever session
        failed), the session is still listed ``timeout`` seconds after the
        first poll, or /status is not a readable answer. Raises
        ConnectionError when the request itself failed (refused, reset, timed
        out): that is no verdict, and the question stays open for the next
        connection.

        With the session's ``resume_token`` (a resumable session, PROTOCOL
        §1.2), this connection first takes the session over and tears it
        down: a session the server holds for a resume would otherwise stay
        listed past ``timeout``. The server then ends this connection, as
        after any teardown. A refused resume only means that takeover
        failed: /status, polled either way, gives the verdict.
        ``resume_server_id`` is the issuing server's server_id
        (``TeardownNotConfirmedError.server_id``): the token goes to no
        server reporting another one.
        """
        capabilities = self.capabilities or {}
        if (resume_token is not None and self.connected
                and capabilities.get("session_resume") is True
                and _same_server(resume_server_id, capabilities)):
            # Either way /status has the last word: after `closed` its first
            # poll no longer lists the session, and it still says whether
            # the server needs a restart (another session's close failed).
            await self._release_by_resume(session_id, resume_token)
        await self._poll_session_released(
            session_id, timeout=timeout, interval=interval, request_timeout=request_timeout)

    async def _release_by_resume(self, session_id: str, resume_token: str) -> None:
        """Resume and tear down; /status, polled next, says what came of it.

        This connection is retired either way once the resume may have
        reached the server: left open, it could own the session it was
        asked to release (a normal close ends a session at once).
        """
        try:
            try:
                await self._request(
                    "session_resumed", "resume_session",
                    session_id=session_id, resume_token=resume_token,
                )
            except ServerError:
                return  # the takeover failed: /status gives the verdict
            except (asyncio.TimeoutError, ConnectionError) as err:
                raise ConnectionError(
                    f"could not ask the server to release session {session_id}: "
                    f"{str(err) or type(err).__name__}"
                ) from err
            self._released_by_resume = True
            try:
                await self._request("closed", "teardown", timeout=TEARDOWN_TIMEOUT_S)
            except (asyncio.TimeoutError, ConnectionError, RuntimeError) as err:
                # No verdict: if the teardown never arrived, the server holds
                # the session again, and the next connection asks again.
                raise ConnectionError(
                    f"the server did not confirm releasing session {session_id}: "
                    f"{str(err) or type(err).__name__}"
                ) from err
        except BaseException:
            await asyncio.shield(self._retire_control())
            raise
        await self._retire_control()

    async def _retire_control(self) -> None:
        """Close this control connection; `connected` reads False after."""
        self._released_by_resume = True  # its end is no lost connection
        ws, reader = self._ws, self._reader_task
        if ws is not None and not ws.closed:
            try:
                await asyncio.wait_for(ws.close(), 2.0)
            except (asyncio.TimeoutError, OSError, aiohttp.ClientError, RuntimeError):
                pass
        if reader is not None and not reader.done():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    async def _poll_session_released(
        self, session_id: str, *, timeout: float, interval: float, request_timeout: float,
    ) -> None:
        """Poll /status for wait_session_released."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        while True:
            status = await self._read_status(session_id, request_timeout)
            restart_required = status.get("restart_required", False)
            if restart_required is True:
                raise TeardownNotConfirmedError(
                    "the server reports a native session teardown that did not "
                    "complete; restart the relay server before opening another session",
                    session_id=session_id,
                )
            if restart_required is not False:
                raise _unreadable_status(session_id, "restart_required is not true or false")
            sessions = status.get("sessions")
            if not isinstance(sessions, list):
                raise _unreadable_status(session_id, "it has no session list")
            listed = False
            for entry in sessions:
                if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                    raise _unreadable_status(session_id, "it lists a session without an id")
                listed = listed or entry["id"] == session_id
            if not listed:
                return
            waited = loop.time() - started
            if waited >= timeout:
                raise TeardownNotConfirmedError(
                    f"the server still lists session {session_id} {waited:.0f} s after its "
                    "teardown went unacknowledged; do not open a replacement session "
                    "until the server is checked",
                    session_id=session_id,
                )
            await asyncio.sleep(interval)

    async def _read_status(self, session_id: str, request_timeout: float) -> dict:
        try:
            async with self._http.get(
                f"{self.base_url}/status", allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=request_timeout),
            ) as response:
                http_status = response.status
                body = await response.read()
        except aiohttp.ClientResponseError as err:
            # Something answered, and not with HTTP a relay server speaks.
            raise _unreadable_status(session_id, f"malformed response: {err.message}") from err
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as err:
            raise ConnectionError(
                f"could not ask the server whether session {session_id} was released: "
                f"{str(err) or type(err).__name__}"
            ) from err
        if not 200 <= http_status < 300:
            raise _unreadable_status(session_id, f"HTTP {http_status}")
        try:
            status = json.loads(body)
        except ValueError as err:  # not JSON, or not text at all
            raise _unreadable_status(session_id, "it is not JSON") from err
        if not isinstance(status, dict):
            raise _unreadable_status(session_id, "it is not a JSON object")
        return status

    def _begin_close(self) -> asyncio.Task:
        self._closing = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        return self._close_task

    async def close(self) -> None:
        await asyncio.shield(self._begin_close())

    async def _close(self) -> None:
        tasks = [t for t in (self._resume_task, self._reattach_task, self._uplink_task,
                             self._uplink_watch, self._reader_task,
                             getattr(self, "_report_task", None)) if t is not None]
        for task in tasks:
            task.cancel()
        # The uplink task may be inside a blocking demux call on a worker
        # thread; the container must not be closed underneath it (libav
        # use-after-free). Wait for full task termination first.
        await asyncio.gather(*tasks, return_exceptions=True)
        # A seek kept waiting for a resume that was cancelled with them.
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(ConnectionError("client closed"))
        self._pending.clear()
        self._stop_downlink_receiver()
        thread = self._downlink_thread
        if thread is not None and thread.is_alive():
            await asyncio.to_thread(thread.join, 5.0)
        if self._uplink_writer is not None:
            self._uplink_writer.close()
        if self.track is not None:
            track = self.track
            self.track = None
            await asyncio.to_thread(track.close)
        if self._ws is not None:
            await self._ws.close()
        await remove_attachment_view(self._attachment_view_dir)
        self._attachment_view_dir = None
        await self._http.close()
        self.session = None
        self._has_server_session = False
