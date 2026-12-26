"""Server-side media pipeline: uplink packets -> decode -> [upscale] -> [fit]
-> encode -> downlink packets.

Three worker threads (decode / inference / fit+encode) connected by bounded
queues so the CPU stages overlap the GPU ones -- the serial version capped
throughput at the *sum* of stage times instead of the max. PyAV, numpy and
onnxruntime all release the GIL during their heavy work.

Flush/seek (docs/PROTOCOL.md S4): the session drains `in_q` and enqueues a
_FlushCmd, which flows through all three stages in order; each stage resets
its own state (decoder / discard window / encoder). Stale-epoch items are
dropped at every stage boundary.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Mapping

import av
import numpy as np

from relay_media import AuxiliaryPacketInfo, matroska_template
from relay_protocol import (
    DEFAULT_BUFFER_TARGET_MS,
    FLAG_DISCONTINUITY,
    FLAG_EOS,
    FLAG_KEYFRAME,
    MAX_PAYLOAD_BYTES,
    NO_TS,
    MediaPacket,
    MIN_BUFFER_TARGET_MS,
)
from upscale_cli.auto_config import AutoConfig, select_auto_chain
from upscale_cli.color import VideoColor, color_tags_of, fill_unspecified
from upscale_cli.encode import (
    DEFAULT_LOSSLESS_HEVC_PROFILE,
    add_video_encoder_stream,
    select_encoder,
)
from relay_media.hdr import (
    DolbyVisionConfig,
    DynamicHdr,
    StaticHdr,
    dynamic_hdr_nals,
    extract_dynamic_hdr,
    hevc_nal_length_size,
    inject_hevc_metadata,
    tags_to_wire,
)
from upscale_cli.fit import (
    DEFAULT_RESIZE_ALGORITHM,
    aligned_target_dimensions,
    cover_crop_box,
    fit_dimensions,
    interpolation_for_algorithm,
)
from upscale_cli.infer_worker import WorkerNotStopped
from .display_mapping import (
    DisplayMapper,
    DisplayTarget,
    EpochMapping,
    MapperError,
    MapperProcess,
    SourceDynamics,
    container_fill,
    decide,
)
from .held_frames import HeldFrames
from .source_color import bitstream_color

log = logging.getLogger("relay.pipeline")

# Top-off pacing: pause above HIGH, resume as soon as the buffer dips below
# RESUME. The gap is one buffer_report interval (~500 ms) — just enough to
# stop the pause flag flapping on every report, while keeping the client
# buffer pinned near HIGH instead of sawtoothing down to a low watermark.
# HIGH is the client's buffer target (open_session and buffer_report
# buffer_target_ms), or this default.
HIGH_WATERMARK_MS = DEFAULT_BUFFER_TARGET_MS
_RESUME_BAND_MS = 500

_QUEUE_DEPTH = 4  # frames buffered between stages
_WORKER_OUT_SLOTS = 3  # ring slots in shm_out: 1 inferring + 1 queued + 1 packing
# Compressed input waiting for the decode stage. A wire packet may carry up to
# MAX_PAYLOAD_BYTES, so the packet count alone allowed 256 x 64 MiB per
# session while decoding was paused or behind. Mirrors the downlink budget.
_INPUT_QUEUE_PACKETS = 256
_INPUT_QUEUE_MAX_BYTES = 128 * 1024 * 1024
# Part of the client-visible GET /status timing (docs/PROTOCOL.md 1.1).
PIPELINE_CLOSE_TIMEOUT_S = 15.0
MUX_MAX_INTERLEAVE_DELTA_US = 100_000
# A file's muxer may wait longer for a sparse track, which keeps the tracks in
# order. It holds the encoded video meanwhile: about 60 MB of a lossless one.
FILE_MAX_INTERLEAVE_DELTA_US = 1_000_000
# Keyframes about this far apart in a file, at most. A seek in it decodes from one,
# where a relay seek starts a new stream at the exact frame.
FILE_KEYFRAME_INTERVAL_S = 4
HIGH_BIT_DEPTH_MODES = ("hdr", "all")
# Dynamic HDR metadata waiting for its frame (decode thread) or its encoded
# packet (finish thread). Entries leave within a reorder window; the bound
# only matters for streams whose frames never come out (corrupt input).
_PENDING_HDR_LIMIT = 256
# What a software decoder raises for a damaged packet: invalid data nearly
# always, the others now and then (damaged HEVC and VP9 packets gave them).
_DAMAGED_PACKET_ERRORS = (
    av.error.InvalidDataError,
    av.error.PatchWelcomeError,
    av.error.ArgumentError,
    av.error.BlockingIOError,
)
# Packets refused (or, on a display-mapped epoch, without a frame) with no frame
# decoded in between before the source counts as undecodable. One damaged
# keyframe can spoil everything up to the next one, so this is longer than a
# keyframe interval (~40 s at 24 fps). A refused packet costs next to nothing,
# so an undecodable source still gets there quickly.
MAX_REFUSED_PACKETS = 1000
_DROP_LOG_INTERVAL_S = 10.0
# FFmpeg's decoder named like the format decodes only on a GPU for these.
# A client may still send that name (Android does), so software decoding takes
# the first of these that the build has.
_SOFTWARE_DECODERS = {"av1": ("libdav1d", "libaom-av1")}


def _remember(pending: dict, pts: int, value) -> None:
    if len(pending) >= _PENDING_HDR_LIMIT:
        pending.pop(next(iter(pending)))
    pending[pts] = value


def _software_decoder(codec: str) -> str:
    """The FFmpeg decoder that decodes ``open_session.video.codec`` in software."""
    for name in _SOFTWARE_DECODERS.get(codec, ()):
        with contextlib.suppress(av.codec.codec.UnknownCodecError):
            return av.Codec(name, "r").name
    return codec


def output_bit_depth(request: str | None, color: VideoColor | None) -> int:
    """Downlink sample depth (docs/PROTOCOL.md ``open_session.high_bit_depth``).

    8 unless the client asked for deep colour: "hdr" keeps PQ and HLG sources
    at 10 bits, "all" streams every source at 10 bits, 8-bit ones included.
    Without a request the stream is what older clients have always received.
    """
    if request not in HIGH_BIT_DEPTH_MODES:
        return 8
    if request == "all" or (color is not None and color.is_hdr):
        return 10
    return 8


class SourceDecodeError(RuntimeError):
    """The source video cannot be decoded; the message is for the user."""


class PipelineCloseError(RuntimeError):
    """A pipeline worker failed to release its native owner before timeout."""


class PipelineConstructionError(PipelineCloseError):
    """Construction failed and rollback could not confirm native release."""

    def __init__(self, message: str, pipeline):
        super().__init__(message)
        self.pipeline = pipeline  # retain ownership until the server restarts


def _runtime_setup_hint() -> str:
    if sys.platform.startswith("linux"):
        return ("Run relay-server --install-nvidia-runtime, then restart the server "
                "(or quit and relaunch relay-server-gui).")
    return ("Re-run the first-launch NVIDIA setup or install the .[nvidia] "
            "source extra.")


def _should_use_tensorrt(ep: str, available_providers: set[str]) -> bool:
    provider = "TensorrtExecutionProvider"
    if ep == "tensorrt" and provider not in available_providers:
        raise RuntimeError(
            "TensorRT execution provider is not available in this build; "
            f"installed providers: {sorted(available_providers)}. "
            + _runtime_setup_hint()
        )
    return ep == "tensorrt" or (ep == "auto" and provider in available_providers)


def _require_gpu_session(upscaler, ep: str) -> None:
    """Refuse to stream from a session that landed on the CPU provider.

    `--ep cpu` stays an explicit opt-in for offline experimentation. See
    `upscale_cli.infer_worker.require_gpu_provider`, which a TensorRT worker
    facade also applies to every replacement worker it starts.
    """
    from upscale_cli.infer_worker import require_gpu_provider

    require_gpu_provider(getattr(upscaler, "active_provider", None), ep)


@dataclass
class SeekTrace:
    """Timing record for one seek, filled in as the flush walks the stages.

    docs/SEEK_LATENCY_PLAN.md step 1: attribute the post-seek gap before
    changing anything. Every duration is milliseconds since ``requested_at``
    (the moment ``Pipeline.flush`` ran), so the fields read as a timeline.

    Written by two threads — decode fills everything except ``first_packet_ms``
    (finish thread) — but each field has exactly one writer, and readers
    (/status, the seek_progress ticker) tolerate partial records.
    """

    epoch: int
    target_pts: int
    requested_at: float  # perf_counter at flush()
    mode: str = "accurate"  # "keyframe" when the discard window was skipped
    flush_seen_ms: float | None = None  # -> decode stage dequeued the flush
    keyframe_pts: int | None = None  # first frame the source seek landed on
    keyframe_gap_s: float | None = None  # (target - keyframe) in seconds
    frames_discarded: int = 0
    discard_decode_ms: float = 0.0  # decode time spent on the discard window
    first_frame_ms: float | None = None  # -> first frame that survived
    first_frame_pts: int | None = None
    first_packet_ms: float | None = None  # -> first downlink payload bytes

    def report(self) -> dict:
        def ms(v):
            return None if v is None else round(v, 1)

        return {
            "epoch": self.epoch,
            "target_pts": self.target_pts,
            "mode": self.mode,
            "keyframe_pts": self.keyframe_pts,
            "keyframe_gap_s": (
                None if self.keyframe_gap_s is None else round(self.keyframe_gap_s, 3)
            ),
            "frames_discarded": self.frames_discarded,
            "discard_decode_ms": ms(self.discard_decode_ms),
            "flush_seen_ms": ms(self.flush_seen_ms),
            "first_frame_ms": ms(self.first_frame_ms),
            "first_frame_pts": self.first_frame_pts,
            "first_packet_ms": ms(self.first_packet_ms),
        }


@dataclass(slots=True)
class _FlushCmd:
    epoch: int
    target_pts: int
    trace: SeekTrace | None = None
    mapping: EpochMapping | None = None  # the new epoch's (display mapping)


@dataclass(slots=True)
class _Eos:
    epoch: int


@dataclass(slots=True)
class _Frame:
    """A decoded/processed frame in flight between stages."""

    epoch: int
    pts: int | None
    frame: av.VideoFrame | None = None  # passthrough path
    rgb: object | None = None  # ndarray path (RGB input or upscaled output)
    release_rgb: Callable[[], None] | None = None  # frees leased shm_out slot
    hdr: DynamicHdr | None = None  # source dynamic metadata to write back
    static_hdr: StaticHdr | None = None  # the frame's static metadata, ditto
    # The picture is that of the frame before in the same epoch: no pixels here.
    repeats: bool = False

    def release(self) -> None:
        self.rgb = None
        rel, self.release_rgb = self.release_rgb, None
        if rel is not None:
            rel()


@dataclass(slots=True)
class _AuxPacket:
    """Original audio/subtitle packet moving unchanged to the mux thread."""

    epoch: int
    info: AuxiliaryPacketInfo


class _ByteBudgetQueue(queue.Queue):
    """Thread queue bounding queued payload bytes as well as item count.

    A put waits until the item fits both limits. An item larger than the
    whole budget is still accepted into a queue holding no payload, so one
    maximum-size packet can always make progress.
    """

    def __init__(self, maxsize: int, max_bytes: int):
        super().__init__(maxsize)
        self.max_bytes = max_bytes
        self.payload_bytes = 0

    @staticmethod
    def _payload_size(item) -> int:
        if isinstance(item, MediaPacket):
            return len(item.payload)
        if isinstance(item, _AuxPacket):
            return item.info.packet.size
        return 0  # commands and the stop sentinel

    def _fits(self, size: int) -> bool:
        if 0 < self.maxsize <= self._qsize():
            return False
        return self.payload_bytes == 0 or self.payload_bytes + size <= self.max_bytes

    def put(self, item, block: bool = True, timeout: float | None = None) -> None:
        size = self._payload_size(item)
        with self.not_full:
            if not block:
                if not self._fits(size):
                    raise queue.Full
            elif timeout is None:
                while not self._fits(size):
                    self.not_full.wait()
            else:
                deadline = time.monotonic() + max(0.0, timeout)
                while not self._fits(size):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Full
                    self.not_full.wait(remaining)
            self._put(item)
            self.unfinished_tasks += 1
            self.not_empty.notify()

    def _put(self, item) -> None:
        super()._put(item)
        self.payload_bytes += self._payload_size(item)

    def _get(self):
        item = super()._get()
        self.payload_bytes -= self._payload_size(item)
        # Freed bytes may admit more than the one waiter Queue.get notifies.
        self.not_full.notify_all()
        return item


class _SinkBuffer:
    """Write target for the output muxer. Deliberately has no seek/tell so
    the Matroska muxer runs in streaming (non-seekable) mode."""

    def __init__(self):
        self._chunks: list[bytes] = []

    def write(self, data) -> int:
        self._chunks.append(bytes(data))
        return len(data)

    def drain(self) -> bytes:
        if not self._chunks:
            return b""
        out = b"".join(self._chunks)
        self._chunks.clear()
        return out


class GrowingFile:
    """Write target for a muxer whose file others read while it is written.

    Unbuffered: what ``size`` counts, another reader of the file can see. The
    Matroska muxer appends, and goes back only to complete what it wrote
    before the first cluster; ``rewritten_to`` is the end of the last such
    write, measured. After a failed write the file is ``closed``, which makes
    PyAV release the muxer without writing a trailer to it.
    """

    def __init__(self, path: Path):
        self._file = open(
            path, "xb", buffering=0,
            opener=lambda name, flags: os.open(name, flags, 0o600),
        )
        self._position = 0
        self.size = 0
        self.rewritten_to = 0
        self.error: OSError | None = None

    @property
    def closed(self) -> bool:
        return self._file.closed

    def write(self, data: bytes) -> int:
        rest = memoryview(data)
        if self._position < self.size:
            self.rewritten_to = max(
                self.rewritten_to, min(self._position + len(rest), self.size))
        try:
            while rest:
                written = self._file.write(rest)
                self._position += written
                rest = rest[written:]
        except OSError as error:
            self.error = error
            self.close()
            raise
        self.size = max(self.size, self._position)
        return len(data)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self._position = self._file.seek(offset, whence)
        return self._position

    def tell(self) -> int:
        return self._position

    def close(self) -> None:
        self._file.close()


@dataclass
class VideoConfig:
    codec: str
    extradata: bytes | None
    width: int
    height: int
    time_base: Fraction
    avg_rate: Fraction | None = None
    # Stored pixel width over height (open_session.video.sample_aspect_ratio);
    # 1 for square pixels and for clients that do not send it.
    sample_aspect_ratio: Fraction = Fraction(1)
    # FFmpeg colour tags (matrix, range, primaries, transfer) as the source
    # container declares them, known before any media flows; they decide the
    # downlink's depth. None: unknown until the first decoded frame.
    color_tags: tuple[int, int, int, int] | None = None
    # Uplinks: the first decoded frame's tags win where it specifies them, as
    # they always have for uplinks, and color_tags fill in only the rest.
    # FFmpeg applies an alternative transfer SEI (HLG broadcast over
    # BT.2020-10 signalling) to frames, never to the demuxer's tags. Uplinks
    # carry no muxed auxiliary tracks, so the encoder can wait for the frame.
    color_from_first_frame: bool = False
    # Deep-colour inputs (open_session.video.bit_depth / hdr / dolby_vision):
    # None and empty mean unknown.
    bit_depth: int | None = None
    hdr_static: StaticHdr = field(default_factory=StaticHdr)
    dolby_vision: DolbyVisionConfig | None = None
    # The first keyframe carries HDR10+ (open_session.video.hdr10plus).
    hdr10plus: bool = False


@dataclass(frozen=True)
class AutoPreset:
    """The server's Auto table and the models its ranges may name (name -> path).

    A session given one picks its chain from its source and display at
    construction (``upscale_cli.auto_config.select_auto_chain``).
    """

    config: AutoConfig
    model_paths: Mapping[str, str]


@dataclass
class PipelineStats:
    frames_in: int = 0
    frames_out: int = 0
    # Damaged source packets the decoder refused; on a display-mapped epoch
    # the packets whose frame never came out of the mapper's decoder.
    packets_dropped: int = 0
    frames_reused: int = 0  # repeats of a held frame that the model was spared
    frames_modelled: int = 0
    last_pts_out: int = NO_TS
    fps: float = 0.0
    paused_for_backpressure: bool = False
    stage_ms: dict = field(default_factory=dict)  # stage -> [count, total_ms]
    last_seek: "SeekTrace | None" = None
    dovi_rpu_frames: int = 0  # encoded packets given a Dolby Vision RPU
    hdr10plus_frames: int = 0  # ... given HDR10+ SEI
    _window_start: float = field(default_factory=time.perf_counter)
    _window_frames: int = 0

    def add_stage_time(self, stage: str, ms: float) -> None:
        entry = self.stage_ms.setdefault(stage, [0, 0.0])
        entry[0] += 1
        entry[1] += ms

    def stage_report(self) -> dict[str, float]:
        return {s: round(t / c, 1) for s, (c, t) in self.stage_ms.items() if c}

    def tick_out(self, pts: int) -> None:
        self.frames_out += 1
        self.last_pts_out = pts
        self._window_frames += 1
        now = time.perf_counter()
        if now - self._window_start >= 2.0:
            self.fps = self._window_frames / (now - self._window_start)
            self._window_start = now
            self._window_frames = 0


class Pipeline:
    """One per session. Feed via in_q; results arrive via emit callback.

    With an ``output`` file (downloads.py) it makes one finished, seekable
    Matroska file of the whole source instead, tracks, attachments and
    chapters of ``aux_source_path`` included, and emits only the EOS, once the
    file is complete. There are no seeks then.
    """

    _output: GrowingFile | None = None

    def __init__(
        self,
        video: VideoConfig,
        model_path: str | None,
        quality_tier: str,
        display: tuple[int, int],
        emit: Callable[[MediaPacket], None],
        on_error: Callable[[str], None],
        ep: str = "auto",
        fit_mode: str = "fit",
        resize_algorithm: str = DEFAULT_RESIZE_ALGORITHM,
        lossless_hevc_profile: str = DEFAULT_LOSSLESS_HEVC_PROFILE,
        seek_discard_max_s: float | None = None,
        aux_source_path: str | None = None,
        embed_aux_attachments: bool = True,
        high_bit_depth: str | None = None,
        display_mapper: DisplayMapper | None = None,
        display_target: DisplayTarget | None = None,
        buffer_target_ms: int = HIGH_WATERMARK_MS,
        auto: AutoPreset | None = None,
        reuse_held_frames: bool = False,
        cancel: threading.Event | None = None,
        output: GrowingFile | None = None,
    ):
        """``cancel`` abandons a construction that waits for its inference
        worker to start (a first TensorRT engine build takes minutes): the
        worker is killed and the constructor raises. A close() cannot do that,
        with no Pipeline to call it on yet."""
        # close() is a native-resource barrier. Install its coordination before
        # constructing any native state so every fully published Pipeline has
        # one observable, idempotent shutdown attempt.
        self._close_lock = threading.Lock()
        self._close_complete = threading.Event()
        self._close_started = False
        self._close_error: BaseException | None = None
        self._finish_cleanup_error: BaseException | None = None
        self._threads = []
        self.upscaler = None
        self._mux = None
        self._enc_stream = None
        self._aux_template_container = None
        self._aux_streams = {}
        self._decoder = None
        self._mapper_proc: MapperProcess | None = None
        self._spare_mapper: MapperProcess | None = None
        self._closed = threading.Event()
        try:
            if video.width <= 0 or video.height <= 0 or video.time_base <= 0:
                raise ValueError("source dimensions and time base must be positive")
            aligned_target_dimensions(*display)
            interpolation_for_algorithm(resize_algorithm)
            if fit_mode not in ("fit", "cover"):
                raise ValueError(f"unknown fit mode {fit_mode!r}")
            self.video = video
            # One colour description per session drives every YUV<->RGB
            # conversion and the encoder tags (upscale_cli.color).
            self._open_color: VideoColor | None = (
                VideoColor.resolve_values(*video.color_tags, video.width, video.height)
                if video.color_tags is not None else None
            )
            # The source's own colour (an uplink's from its first frame); an
            # epoch mapped for a display has the mapping's instead.
            self._native_color = None if video.color_from_first_frame else self._open_color
            self._source_color = self._native_color
            # Display mapping (docs/PROTOCOL.md §3.6), decided here for every
            # epoch's target: None on a session that is never mapped. The
            # latest decided (asyncio thread, flush) is what session_opened and
            # seek_ready report; the decode stage applies it per epoch.
            self._display_mapper = display_mapper
            self._dynamics = SourceDynamics(video.codec, video.dolby_vision, video.hdr10plus)
            self._mapping: EpochMapping | None = (
                decide(self._dynamics, display_target)
                if display_mapper is not None and high_bit_depth in HIGH_BIT_DEPTH_MODES
                else None
            )
            # The container's colour for the mapper's frames where the
            # bitstream has none, as _put_decoded fills an unmapped epoch's.
            self._mapper_prefilter = (
                container_fill(
                    bitstream_color(video.extradata, video.width, video.height),
                    video.color_tags,
                )
                if self._mapping is not None else None
            )
            # Deep colour: 10-bit 4:2:0 out, rgb48 through the model. Decided
            # here, before the encoder, the model's I/O and session_opened.
            self.bit_depth = output_bit_depth(high_bit_depth, self._open_color)
            if self._mapping is not None:
                # Every epoch is 10-bit, mapped to SDR or not: one encoder and
                # model I/O per session. (A profile 5 source may declare no
                # HDR transfer of its own.) A tier with no 10-bit encoder
                # streams all of them at 8 bits instead, below.
                self.bit_depth = 10
            self.lossless_hevc_profile = lossless_hevc_profile
            self.quality_tier = quality_tier
            try:
                self._enc_codec, self._enc_pix_fmt, self._enc_options = select_encoder(
                    quality_tier, lossless_hevc_profile=lossless_hevc_profile,
                    bit_depth=self.bit_depth,
                )
            except RuntimeError:
                if self.bit_depth == 8:
                    raise
                # Deep colour is a preference (session_opened reports the
                # outcome): stream what a client that did not ask receives.
                log.warning("no 10-bit encoder for tier %s; streaming 8 bits", quality_tier)
                self.bit_depth = 8
                self._enc_codec, self._enc_pix_fmt, self._enc_options = select_encoder(
                    quality_tier, lossless_hevc_profile=lossless_hevc_profile,
                )
            self._rgb_format = "rgb48le" if self.bit_depth > 8 else "rgb24"
            self.emit = emit
            self.on_error = on_error
            self.stats = PipelineStats()
            self.in_q = _ByteBudgetQueue(_INPUT_QUEUE_PACKETS, _INPUT_QUEUE_MAX_BYTES)
            self._q_dec: queue.Queue = queue.Queue(maxsize=_QUEUE_DEPTH)
            self._q_up: queue.Queue = queue.Queue(maxsize=_QUEUE_DEPTH)

            self.upscaler = None
            self.active_stages: tuple = ()
            self.active_stage_names: list[str] = []
            self.model_skipped_by_bounds = False
            # /status pipeline.auto for an Auto session: the range it picked.
            self.auto: dict | None = None
            scale = 1
            active_stages = None  # None: passthrough was asked for
            if auto is not None:
                # Auto (model_path is unused): the range for this source names
                # the model, whose chain is trimmed to what the display needs.
                # The output is 2-pixel aligned, so trim to the aligned size: a
                # 1921x1081 display enlarges a 1920x1080 frame no further.
                selection = select_auto_chain(
                    auto.config, auto.model_paths, video.width, video.height,
                    aligned_target_dimensions(*display), fit_mode, video.sample_aspect_ratio,
                )
                self.auto = {
                    "range_max_height": selection.range.max_height,
                    "model": selection.range.model,
                }
                model_path = auto.model_paths.get(selection.range.model)
                active_stages = selection.stages
                self.model_skipped_by_bounds = selection.skipped_by_bounds
                bound = selection.range.max_height
                log.info(
                    "Auto: %dx%d on a %dx%d display (%s) uses %s (range %s); running %s",
                    video.width, video.height, display[0], display[1], fit_mode,
                    selection.range.model,
                    f"up to {bound} lines" if bound is not None else "above the last bound",
                    ", ".join(s.model_path.name for s in active_stages) or "passthrough",
                )
            elif model_path:
                from upscale_cli.manifest import resolve_stages

                active_stages = resolve_stages(model_path, video.width, video.height)
                if not active_stages:
                    self.model_skipped_by_bounds = True
                    log.info(
                        "model %s skipped for %dx%d (exceeds max_height/max_width bounds); running passthrough",
                        Path(model_path).name, video.width, video.height,
                    )
            if active_stages is not None:
                self.active_stages = tuple(active_stages)
                self.active_stage_names = [
                    f"{s.model_path.stem} ({s.channels})" if s.channels != "rgb" else s.model_path.stem
                    for s in active_stages
                ]
                if active_stages:
                    # Fixed tiling decision from known input dims: no "auto" probing
                    # (which shells out to nvidia-smi) in the streaming hot path.
                    tile = None if (video.height <= 1440 and video.width <= 2560) else 1024
                    try:
                        import onnxruntime as _ort
                    except ModuleNotFoundError as error:
                        raise RuntimeError(
                            "ONNX Runtime is not installed; model sessions need it. "
                            + _runtime_setup_hint()
                        ) from error

                    use_trt = _should_use_tensorrt(ep, set(_ort.get_available_providers()))
                    io_bits = 16 if self.bit_depth > 8 else 8
                    if use_trt:
                        # The ORT TensorRT EP corrupts the process heap on this stack
                        # (see upscale_cli/infer_worker.py) — run it out-of-process.
                        from upscale_cli.infer_worker import SubprocessUpscaler, require_gpu_provider

                        # Whole source frames cross into the worker, which tiles
                        # them. A worker that crashed is replaced mid-stream; the
                        # replacement must meet the same GPU requirement.
                        self.upscaler = SubprocessUpscaler(
                            model_path, ep="tensorrt", tile_size=tile,
                            max_input_hw=(video.height, video.width),
                            accept_provider=functools.partial(require_gpu_provider, ep=ep),
                            io_bits=io_bits,
                            stages=active_stages,
                            out_slots=_WORKER_OUT_SLOTS,
                            cancel=cancel,
                        )
                    else:
                        from upscale_cli.infer import ChainedUpscaler, OnnxUpscaler

                        if len(active_stages) == 1:
                            self.upscaler = OnnxUpscaler(
                                str(active_stages[0].model_path), ep=ep, tile_size=tile,
                                io_bits=io_bits, channels=active_stages[0].channels,
                            )
                        else:
                            self.upscaler = ChainedUpscaler(
                                active_stages, ep=ep, tile_size=tile, io_bits=io_bits,
                            )
                    if self.upscaler.scale_factor is None:
                        raise ValueError(f"model {model_path} needs a manifest with scale_factor")
                    _require_gpu_session(self.upscaler, ep)
                    scale = self.upscaler.scale_factor

            # "fit" preserves the full image inside the display. "cover" crops the
            # post-ONNX frame centrally before resizing to the display dimensions.
            # Both work in the source's displayed shape: the model sees stored
            # (possibly anamorphic) pixels, and the final resize produces square
            # ones, so the encoder needs no aspect signalling.
            if fit_mode not in ("fit", "cover"):
                raise ValueError(f"unknown fit mode {fit_mode!r}")
            self.fit_mode = fit_mode
            self.resize_algorithm = resize_algorithm
            self._interpolation = interpolation_for_algorithm(resize_algorithm)
            processed_w, processed_h = video.width * scale, video.height * scale
            if fit_mode == "cover":
                self.out_w, self.out_h = aligned_target_dimensions(*display)
                self._crop_box = cover_crop_box(
                    processed_w, processed_h, self.out_w, self.out_h,
                    sample_aspect_ratio=video.sample_aspect_ratio,
                )
            else:
                self.out_w, self.out_h = fit_dimensions(
                    processed_w, processed_h, display[0], display[1],
                    sample_aspect_ratio=video.sample_aspect_ratio,
                )
                self._crop_box = None

            self.encoder_name = self._enc_codec
            self.downlink_codec = {
                "hevc_nvenc": "hevc", "libx265": "hevc", "libx264": "h264",
            }.get(self._enc_codec, self._enc_codec)
            # HDR signalling the encoder cannot write (relay_media.hdr): static
            # metadata on every keyframe, HDR10+ and the Dolby Vision RPU per
            # frame, copied from the HEVC source packet with the same PTS.
            self._deep_hevc = self.bit_depth > 8 and self.downlink_codec == "hevc"
            dovi = video.dolby_vision
            # A profile 8 RPU maps whatever base layer it has, SDR (8.2) too.
            self._native_dovi_rpu = (
                self._deep_hevc and video.codec == "hevc"
                and dovi is not None and dovi.rpu_survives_reencode
            )
            if dovi is not None and not dovi.rpu_survives_reencode and self._mapping is None and (
                self.bit_depth > 8 or dovi.profile == 5
            ):
                log.warning(
                    "Dolby Vision profile %d: its RPU cannot describe the re-encoded "
                    "base layer and is dropped%s", dovi.profile,
                    "; profile 5 has no HDR10 or SDR base layer, so colours will be wrong"
                    if dovi.profile == 5 else "",
                )
            # Colour and HDR signalling of epoch 0 (and of each later epoch,
            # applied as its flush reaches the decode stage).
            self._epoch_mapping: EpochMapping | None = None
            self._apply_epoch_mapping(self._mapping)
            self._nal_length_size = hevc_nal_length_size(video.extradata)
            self._pending_dynamic: dict[int, DynamicHdr] = {}  # decode thread
            # (dynamic, static) of each frame handed to the encoder, until
            # its packet comes out (finish thread).
            self._pending_out_hdr: dict[
                int, tuple[DynamicHdr | None, StaticHdr | None]
            ] = {}
            # The static metadata last written, and its SEI (finish thread).
            self._static_hdr: StaticHdr | None = None
            self._static_hdr_nals: list[bytes] = []
            self._mux = None
            self._enc_stream = None
            self._aux_template_container = (
                av.open(aux_source_path) if aux_source_path is not None else None
            )
            self._embed_aux_attachments = embed_aux_attachments
            self._output = output
            self._aux_streams: dict[int, av.stream.Stream] = {}
            self._sink_buf = _SinkBuffer()
            self._open_mux()
            self.downlink_container = "matroska"
            self.downlink_extradata_b64 = None  # container is self-describing

            # Persistent reformatters: swscale context setup (filter tables) is
            # expensive at multi-megapixel sizes; rebuild-per-frame costs ~5x more
            # than the conversion itself (worst with 10-bit sources). One instance
            # per stage thread -- they are not thread-safe.
            self._reformatter = av.video.reformatter.VideoReformatter()  # finish thread
            self._crop_reformatter = av.video.reformatter.VideoReformatter()  # finish thread
            self._finish_rgb_frame: av.VideoFrame | None = None  # finish thread scratch RGB frame
            self._in_reformatter = av.video.reformatter.VideoReformatter()  # decode thread (_put_decoded)
            self._hw_decode_failed = False
            self._decoder_is_hw = False
            # A mapped epoch decodes in its mapper (_ensure_mapper).
            self._decoder = None if self._mapped_epoch else self._open_decoder()
            # Damaged source packets (decode thread).
            self._refused_in_a_row = 0
            self._source_decoded = False  # any frame yet, in any epoch
            self._next_drop_log = 0.0
            self._epoch = 0  # decode-stage epoch (authoritative for stale drops)
            self._discard_until: int | None = None
            # Post-seek accuracy knob (docs/SEEK_LATENCY_PLAN.md step 2). None keeps
            # seeks frame-accurate: every frame between the source keyframe and the
            # target is decoded and dropped, which costs one GOP of decode time. A
            # number caps that — when the keyframe lands further than this many
            # seconds before the target the stream is emitted from the keyframe
            # instead, so the client lands early rather than waiting.
            self.seek_discard_max_s = seek_discard_max_s
            # Spares the model a frame that repeats the one before. The
            # lossless tiers promise the source's own picture: exact ones only.
            self._held = (
                HeldFrames(exact=quality_tier.startswith("lossless"))
                if reuse_held_frames and self.upscaler is not None else None)
            self._last_out: av.VideoFrame | None = None  # finish thread, for repeats
            self._seek_trace: SeekTrace | None = None  # decode thread
            self._finish_trace: SeekTrace | None = None  # finish thread
            self._seek_keyframe_seen = False  # decode thread
            self._need_discontinuity = True
            self.client_buffered_ms = 0  # last buffer_report value (raw)
            # The client buffer to keep topped off (docs/PROTOCOL.md §5).
            self.buffer_target_ms = HIGH_WATERMARK_MS
            self.set_buffer_target(buffer_target_ms)
            self._client_buffered_at = time.monotonic()
            self.playing = False  # session mirrors PLAYING state here
            # Set while the session has no control connection and is held for
            # a resume (PROTOCOL §1.2): no reports arrive, so production holds
            # at the watermark rather than refilling a buffer it cannot see.
            self.client_detached = False
            self._flush_pending = threading.Event()
            self._threads = [
                threading.Thread(target=self._guard(self._decode_work), daemon=True, name="pl-decode"),
                threading.Thread(target=self._guard(self._infer_work), daemon=True, name="pl-infer"),
                threading.Thread(target=self._guard(self._finish_work), daemon=True, name="pl-finish"),
            ]
            for t in self._threads:
                t.start()
        except BaseException as construction_error:
            try:
                self._rollback_construction()
                if isinstance(construction_error, WorkerNotStopped):
                    raise construction_error
            except BaseException as cleanup_error:
                self.construction_failed = True
                failure = PipelineConstructionError(
                    f"pipeline initialization failed: {construction_error!r}; "
                    f"native rollback failed: {cleanup_error!r}", self,
                )
                # A partially initialized object cannot run the ordinary
                # shutdown path. Subsequent close calls observe this failed
                # barrier, allowing the server to latch restart_required.
                self._close_error = failure
                self._close_started = True
                self._close_complete.set()
                raise failure from construction_error
            raise

    def _rollback_construction(self) -> None:
        """Unwind owners even when __init__ never publishes a Pipeline.

        Until stage threads start, native state belongs to this constructor.
        If starting a later thread fails, use the normal shutdown barrier for
        the threads which did start before releasing their state.
        """
        self._threads = [thread for thread in self._threads if thread.ident is not None]
        if self._threads:
            self.close()  # failure must retain live native owners, not touch them
        errors = []
        for name in ("_mux", "_aux_template_container", "upscaler"):
            owner = getattr(self, name, None)
            try:
                if owner is not None and hasattr(owner, "close"):
                    owner.close()
            except BaseException as error:
                # Continue releasing independent owners while retaining the
                # failed owner and making the failure observable to Session.
                errors.append(error)
                log.exception("pipeline construction rollback failed for %s", name)
            else:
                setattr(self, name, None)
        if errors:
            raise PipelineCloseError(f"construction cleanup failed: {errors[0]!r}") from errors[0]
        self._enc_stream = None
        self._aux_streams = {}
        self._decoder = None

    # -- codec management ----------------------------------------------------

    def _open_decoder(self) -> av.CodecContext:
        # NVDEC is OPT-IN (RELAY_NVDEC=1): running NVDEC decode concurrently
        # with NVENC encode in this process crashed with a native AV in the
        # decode thread (field report, lossless-hevc tier). Software decode
        # is ~6 ms/frame and was never the pipeline bottleneck.
        import os

        self._decoder_is_hw = False
        if os.environ.get("RELAY_NVDEC") and not self._hw_decode_failed:
            try:
                from av.codec.hwaccel import HWAccel

                ctx = av.CodecContext.create(
                    self.video.codec, "r",
                    hwaccel=HWAccel(device_type="cuda", allow_software_fallback=False),
                )
                self._describe_source(ctx)
                self._decoder_is_hw = True
                return ctx
            except Exception:
                self._hw_decode_failed = True
                log.info("NVDEC unavailable for %s; using software decode", self.video.codec)
        ctx = av.CodecContext.create(_software_decoder(self.video.codec), "r")
        self._describe_source(ctx)
        # Threaded software decode is OPT-IN (RELAY_DECODE_THREADS=1): with
        # PyAV 18's bundled ffmpeg 8, frame-threaded decode under sustained
        # paced streaming crashes with a heap read-AV inside avcodec-62
        # (captured by relay_server.crashinfo). Single-threaded decode is
        # ~15-25 ms for 10-bit HEVC 1080p — within pipeline budget.
        if os.environ.get("RELAY_DECODE_THREADS"):
            ctx.thread_count = 0
            ctx.thread_type = "AUTO"
        else:
            ctx.thread_count = 1
            ctx.thread_type = "NONE"
        return ctx

    @property
    def _mapped_epoch(self) -> bool:
        """The decode stage's epoch is made by a display mapper."""
        return self._epoch_mapping is not None and self._epoch_mapping.mapped

    def _ensure_mapper(self, epoch: int) -> MapperProcess:
        """The mapped epoch's mapper, started with its first packet (decode
        thread): the spare when it was made for the same mapping. A spare for
        the next epoch starts meanwhile, so a seek finds its Vulkan device
        ready (~0.4 s to the first frame instead of ~0.65)."""
        proc = self._mapper_proc
        if proc is not None:
            return proc
        if self._closed.is_set():
            raise RuntimeError("pipeline closed")
        mapping = self._epoch_mapping
        spare, self._spare_mapper = self._spare_mapper, None
        if spare is not None and spare.mapping == mapping and spare.alive:
            proc = spare
        else:
            if spare is not None:
                spare.close()
            proc = self._spawn_mapper(mapping)
        self._mapper_proc = proc
        proc.needs_every_frame = self._output is not None
        proc.start(
            on_frame=lambda frame: self._put_decoded(frame, epoch),
            on_item=lambda item: self._safe_put(self._q_dec, item),
            on_error=self._mapper_failed,
            on_lost=self._mapper_lost,
        )
        if self._output is not None:
            return proc  # a file has one epoch
        try:
            self._spare_mapper = self._spawn_mapper(mapping)
        except MapperError as error:  # this epoch maps; the next spawns its own
            log.warning("%s", error)
        return proc

    def _spawn_mapper(self, mapping: EpochMapping) -> MapperProcess:
        return self._display_mapper.spawn(
            mapping, codec=self.video.codec, extradata=self.video.extradata,
            width=self.video.width, height=self.video.height, time_base=self.video.time_base,
            prefilter=self._mapper_prefilter,
        )

    @contextlib.contextmanager
    def _abandoned_mapper_ok(self):
        """A mapper that a seek or close killed fails whatever the decode
        stage was doing with it: that epoch is over, and its flush (or the
        stop) is next in the queue. A failure of its own goes on, unless
        its reader reported it already."""
        proc = self._mapper_proc
        try:
            yield
        except MapperError:
            if self._flush_pending.is_set() or self._closed.is_set():
                return
            proc = proc or self._mapper_proc
            if proc is not None and not proc.claim_failure():
                return
            raise

    def _release_mapper(self) -> None:
        proc, self._mapper_proc = self._mapper_proc, None
        if proc is not None:
            proc.close()

    def _mapper_failed(self, message: str) -> None:
        """A mapper's subprocess failed mid-epoch (its reader thread)."""
        if not self._closed.is_set():
            log.error("%s", message)
            self.on_error(message)

    def _mapper_lost(self, count: int, pts: int) -> None:
        """``count`` packets, the first at ``pts``, gave no frame: a mapper's
        decoder skips damage without telling (its reader thread, or the
        decode thread once that epoch is given up)."""
        self.stats.packets_dropped += count
        if self._drop_log_due():
            log.warning(
                "%d %s packet(s) from %s on gave no frame to map (%d so far)",
                count, self.video.codec, self._source_time(pts), self.stats.packets_dropped,
            )

    def _describe_source(self, ctx: av.CodecContext) -> None:
        """Give a decoder what a demuxer would: extradata and coded size.

        Codecs such as FFV1 keep their dimensions in the container rather than
        the bitstream and refuse to open without them.
        """
        if self.video.extradata:
            ctx.extradata = self.video.extradata
        ctx.width = self.video.width
        ctx.height = self.video.height

    def _safe_put(self, q: queue.Queue, item, stop: threading.Event | None = None) -> bool:
        """Bounded-queue put that never deadlocks a closing pipeline: wakes
        every 200 ms to re-check _closed. A put blocked forever on a dead
        consumer left zombie threads (and their codec state) alive across
        sessions."""
        while not (self._closed.is_set() or (stop is not None and stop.is_set())):
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _open_mux(self) -> None:
        """(Re)create the output container + encoder stream. One container per
        epoch: its byte stream is the downlink payload (docs/PROTOCOL.md S3.2)."""
        if self._mux is not None:
            try:
                self._mux.close()
            except Exception:
                pass
            self._sink_buf.drain()  # discard any trailer of the abandoned epoch
        options = dict(self._enc_options)
        # Frequent keyframes keep post-seek startup fast on the client.
        options.setdefault("g", "48")
        if self._output is not None:
            self._open_file_mux(options)
        else:
            self._mux = av.open(
                self._sink_buf, mode="w", format="matroska",
                container_options={
                    "cluster_time_limit": "100",
                    # libavformat otherwise waits seconds for sparse subtitle
                    # streams before releasing the first playable Cluster.
                    "max_interleave_delta": str(MUX_MAX_INTERLEAVE_DELTA_US),
                },
            )
        self._enc_stream = add_video_encoder_stream(
            self._mux, self._enc_codec,
            width=self.out_w, height=self.out_h, pix_fmt=self._enc_pix_fmt,
            time_base=self.video.time_base, rate=self.video.avg_rate, options=options,
            color=self._source_color,
        )
        if self._output is not None:
            source = self._aux_template_container.streams.video[0]
            self._enc_stream.metadata.update({
                # Not the statistics mkvmerge writes: they describe the source.
                key: value for key, value in source.metadata.items()
                if key.lower() in ("language", "title")
            })
            self._enc_stream.disposition = source.disposition
        # Tags must be on the encoder before it opens (first encode or mux).
        self._enc_tagged = self._source_color is not None
        self._aux_streams = {}
        if self._aux_template_container is not None:
            for template in self._aux_template_container.streams:
                if template.type not in ("audio", "subtitle"):
                    continue
                codec = template if self._output is None else matroska_template(template)
                if codec is None:
                    continue  # its packets are not in the feed either
                stream = self._mux.add_stream_from_template(codec)
                stream.metadata.update({
                    key: value for key, value in template.metadata.items()
                    if key.upper() != "DURATION"
                })
                stream.disposition = template.disposition
                self._aux_streams[template.index] = stream
            if self._embed_aux_attachments:
                for attachment in self._aux_template_container.streams.attachments:
                    metadata = dict(attachment.metadata)
                    name = metadata.get("filename") or attachment.name or f"attachment-{attachment.index}"
                    mimetype = attachment.mimetype or metadata.get("mimetype") or "application/octet-stream"
                    self._mux.add_attachment(name, mimetype, attachment.data)

    def _open_file_mux(self, options: dict[str, str]) -> None:
        """The container of an ``output`` file, with what only a finished file
        has. ``options`` are the encoder's."""
        source = self._aux_template_container
        rate = self.video.avg_rate
        if rate:
            options["g"] = str(min(
                int(options["g"]), max(1, round(rate * FILE_KEYFRAME_INTERVAL_S))))
        container_options = {"max_interleave_delta": str(FILE_MAX_INTERLEAVE_DELTA_US)}
        chapters = source.chapters()
        if source.start_time and source.start_time > 0:
            # A transport stream starts anywhere; a player counts a file's
            # duration from zero. The muxer moves the packets, not the chapters.
            start_s = source.start_time / av.time_base
            container_options["output_ts_offset"] = f"{-start_s:.6f}"
            for chapter in chapters:
                moved = round(start_s / float(chapter["time_base"]))
                for edge in ("start", "end"):
                    chapter[edge] = max(0, chapter[edge] - moved)
        self._mux = av.open(
            self._output, mode="w", format="matroska",
            container_options=container_options, buffer_size=1024 * 1024,
        )
        if title := source.metadata.get("title"):
            self._mux.metadata["title"] = title
        self._mux.set_chapters(chapters)

    # -- public API (called from asyncio thread) ------------------------------

    def feed(self, pkt: MediaPacket, stop: threading.Event | None = None) -> None:
        """Blocking put -- caller runs it in an executor for natural backpressure.

        Returns without queueing once the pipeline is closed: nothing drains
        the input queue after that. ``stop`` ends the wait too, for a caller
        that is to close the pipeline itself.
        """
        self._safe_put(self.in_q, pkt, stop)

    def feed_aux(
        self, info: AuxiliaryPacketInfo, epoch: int, stop: threading.Event | None = None,
    ) -> None:
        """Queue one original audio/subtitle packet for stream-copy muxing."""
        self._safe_put(self.in_q, _AuxPacket(epoch=epoch, info=info), stop)

    def set_buffer_target(self, buffer_target_ms: int) -> None:
        """The client buffer to keep topped off from now on. One attribute
        the decode stage reads on each check, so no lock."""
        self.buffer_target_ms = max(MIN_BUFFER_TARGET_MS, int(buffer_target_ms))

    def note_buffer_report(self, buffered_ms: int) -> None:
        self.client_buffered_ms = buffered_ms
        self._client_buffered_at = time.monotonic()

    def buffered_ms_now(self) -> float:
        """Estimate of the client buffer right now: the last report, decayed
        by wall time while playing (the client consumes in real time).
        Reports can stall or stop entirely — a busy client event loop, a
        saturated link, a dead reporter task — and pacing on the raw last
        value wedged the backpressure pause while the real buffer drained
        to zero. If reports stop for good the estimate floors out and the
        pipeline free-runs; the down_q gate in Session bounds that."""
        ms = float(self.client_buffered_ms)
        if self.playing:
            ms -= (time.monotonic() - self._client_buffered_at) * 1000.0
        return ms

    def flush(
        self, epoch: int, target_pts: int, display_target: DisplayTarget | None = None,
    ) -> SeekTrace:
        """Drain pending input and schedule a reset. Called on seek.

        ``display_target`` (PROTOCOL §3.6) remaps a mapped session from this
        epoch on when its transfer changes; None keeps the mapping.

        Returns the (initially empty) trace the stages fill in; the session
        polls it to narrate progress, and /status reports the last one.
        """
        trace = SeekTrace(epoch=epoch, target_pts=target_pts,
                          requested_at=time.perf_counter())
        self.stats.last_seek = trace
        if (self._mapping is not None and display_target is not None
                and display_target.transfer != self._mapping.transfer):
            self._mapping = decide(self._dynamics, display_target)
            log.info("display mapping from epoch %d: %s", epoch, self._mapping.to_wire())
        self._flush_pending.set()  # breaks the backpressure wait immediately
        self._epoch = epoch  # downstream stages start dropping stale items now
        proc = self._mapper_proc
        if proc is not None:
            # Its socket and ffmpeg hold seconds of packets already written: a
            # decode stage waiting to write more would see this flush only
            # after all of them were mapped (~7 s, on an uplink that runs ahead).
            proc.kill()
        try:
            while True:
                self.in_q.get_nowait()
        except queue.Empty:
            pass
        self.in_q.put(_FlushCmd(epoch=epoch, target_pts=target_pts, trace=trace,
                                mapping=self._mapping))
        return trace

    @staticmethod
    def _drain_frames(q: queue.Queue) -> None:
        """Drop any remaining queued items and release leased buffers."""
        try:
            while True:
                item = q.get_nowait()
                if isinstance(item, _Frame):
                    item.release()
        except queue.Empty:
            pass

    @classmethod
    def _replace_queue_with_stop(cls, q: queue.Queue) -> None:
        """Discard stale work and wake a worker blocked in Queue.get()."""
        cls._drain_frames(q)
        q.put_nowait(None)

    def close(self, timeout: float = PIPELINE_CLOSE_TIMEOUT_S) -> None:
        """Synchronously release every stage-owned native resource.

        Exactly one caller initiates shutdown. Concurrent/subsequent callers
        wait for and observe that same result, making this the barrier used by
        the control protocol before it sends ``closed``.
        """
        with self._close_lock:
            owner = not self._close_started
            if owner:
                self._close_started = True

        if not owner:
            if not self._close_complete.wait(timeout=max(0.0, timeout)):
                raise PipelineCloseError("pipeline close barrier timed out")
            if self._close_error is not None:
                raise self._close_error
            return

        started = time.perf_counter()
        deadline = started + max(0.0, timeout)
        survivors: list[str] = []
        try:
            self.playing = False
            self._closed.set()
            self._flush_pending.set()
            # Wake every stage directly. A stage can be inside a native call;
            # after it returns _safe_put sees _closed and cannot repopulate the
            # queues that were retired here.
            for q in (self.in_q, self._q_dec, self._q_up):
                self._replace_queue_with_stop(q)
            if self.upscaler is not None and hasattr(self.upscaler, "cancel_leases"):
                self.upscaler.cancel_leases()
            # A decode stage writing to a mapper, or its reader handing on a
            # frame, wakes once the subprocess is gone. Its owner (the
            # decode thread) releases the rest as it exits.
            for proc in (self._mapper_proc, self._spare_mapper):
                if proc is not None:
                    proc.kill()

            for thread in self._threads:
                remaining = max(0.0, deadline - time.perf_counter())
                thread.join(remaining)
            survivors = [thread.name for thread in self._threads if thread.is_alive()]
            if survivors:
                raise PipelineCloseError(
                    "pipeline close timed out; surviving workers: "
                    + ", ".join(survivors)
                )
            if self._finish_cleanup_error is not None:
                raise PipelineCloseError(
                    f"finish-stage native cleanup failed: {self._finish_cleanup_error!r}"
                ) from self._finish_cleanup_error

            # Every producer thread has exited; drain any frame that raced into
            # _q_dec/_q_up after the initial stop pass so no numpy view on
            # shm_out survives into upscaler.close() (which would BufferError).
            for q in (self._q_dec, self._q_up):
                self._drain_frames(q)

            # The inference owner is gone, so its native/subprocess state can
            # now be closed without racing an in-flight inference call.
            upscaler = self.upscaler
            if upscaler is not None and hasattr(upscaler, "close"):
                close_errors: list[BaseException] = []

                def close_upscaler() -> None:
                    try:
                        upscaler.close()
                    except BaseException as err:
                        close_errors.append(err)

                close_thread = threading.Thread(
                    target=close_upscaler,
                    daemon=True,
                    name="pl-upscaler-close",
                )
                close_thread.start()
                close_thread.join(max(0.0, deadline - time.perf_counter()))
                if close_thread.is_alive():
                    survivors.append(close_thread.name)
                    raise PipelineCloseError(
                        "pipeline close timed out; surviving workers: "
                        + ", ".join(survivors)
                    )
                if close_errors:
                    raise close_errors[0]
            self.upscaler = None

            # Their owner threads have exited. Clear remaining references so
            # PyAV/FFmpeg contexts are destructed before the barrier opens.
            self._decoder = None
            self._reformatter = None
            self._crop_reformatter = None
            self._finish_rgb_frame = None
            self._last_out = None
            self._in_reformatter = None
            elapsed = time.perf_counter() - started
            log.info(
                "pipeline close complete tier=%s encoder=%s duration=%.3fs workers=all-stopped",
                self.quality_tier, self.encoder_name, elapsed,
            )
        except BaseException as err:
            self._close_error = err
            elapsed = time.perf_counter() - started
            log.error(
                "pipeline close failed tier=%s encoder=%s duration=%.3fs survivors=%s: %s",
                self.quality_tier, self.encoder_name, elapsed,
                survivors or [t.name for t in self._threads if t.is_alive()], err,
            )
            raise
        finally:
            self._close_complete.set()

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def downlink_color(self) -> dict | None:
        """Resolved colour of the downlink (``session_opened.downlink_color``)
        for the latest epoch: a mapped epoch's, else the source's (an
        uplink's as its client described it until its first frame decodes),
        None while nothing is known."""
        mapping = self._mapping
        if mapping is not None and mapping.mapped:
            return tags_to_wire(mapping.tags)
        color = self._native_color or self._open_color
        return tags_to_wire(color.tags) if color is not None else None

    @property
    def downlink_mapping(self) -> dict | None:
        """``downlink_mapping`` for the latest epoch (PROTOCOL §3.6): None on a
        session that is never mapped."""
        return self._mapping.to_wire() if self._mapping is not None else None

    def _apply_epoch_mapping(self, mapping: EpochMapping | None) -> None:
        """The colour and HDR signalling of the epoch about to start (decode
        thread, before its flush goes downstream; or construction). A mapped
        epoch's frames come from the mapper in the mapping's colour, with
        nothing dynamic left to carry."""
        self._epoch_mapping = mapping
        if mapping is not None and mapping.mapped:
            self._source_color = VideoColor.resolve_values(
                *mapping.tags, self.video.width, self.video.height,
            )
            self.dolby_vision_rpu = False
            # Static metadata only: a PQ epoch (profile 5) keeps the source's.
            self._hdr_signalling = self._deep_hevc and self._source_color.is_hdr
            self._dynamic_hdr = False
            return
        self._source_color = self._native_color
        self.dolby_vision_rpu = self._native_dovi_rpu
        # Both are decided again on the first frame when the source's colour
        # comes from it (_put_decoded); until then any HEVC packet may hold
        # metadata to keep.
        self._hdr_signalling = self._deep_hevc and (
            self.dolby_vision_rpu
            or (self._source_color is not None and self._source_color.is_hdr)
        )
        self._dynamic_hdr = self._deep_hevc and self.video.codec == "hevc" and (
            self._hdr_signalling or self._source_color is None
        )

    def held_frames_report(self) -> dict | None:
        """How many frames repeated the one before; None: they are not looked for."""
        if self._held is None:
            return None
        reused = self.stats.frames_reused
        total = reused + self.stats.frames_modelled
        return {"reused": reused, "rate": round(reused / total, 3) if total else 0.0}

    def hdr_metadata_report(self) -> dict | None:
        """HDR metadata written into the downlink, for GET /status."""
        if not self._hdr_signalling:
            return None
        static = self._static_hdr
        return {
            "static": static.to_wire() if static else None,
            "dolby_vision_rpu": self.dolby_vision_rpu,
            "dovi_rpu_frames": self.stats.dovi_rpu_frames,
            "hdr10plus_frames": self.stats.hdr10plus_frames,
        }

    def queue_depths(self) -> dict[str, int]:
        return {"in": self.in_q.qsize(), "decoded": self._q_dec.qsize(), "upscaled": self._q_up.qsize()}

    # -- worker threads -----------------------------------------------------------

    def _guard(self, fn):
        downstream = {"_decode_work": self._q_dec, "_infer_work": self._q_up}.get(fn.__name__)

        def run():
            try:
                fn()
            except Exception as err:  # pragma: no cover - defensive
                if not self._closed.is_set():
                    log.exception("pipeline stage %s failed", fn.__name__)
                    if fn.__name__ == "_finish_work" and "avcodec_open2" in str(err):
                        self._log_encoder_open_failure()
                    self.on_error(
                        str(err) if isinstance(err, SourceDecodeError) else f"pipeline: {err!r}"
                    )
            finally:
                if downstream is not None:
                    try:
                        downstream.put_nowait(None)  # make sure the next stage exits
                    except queue.Full:
                        pass
                elif fn.__name__ == "_finish_work":
                    # The finish thread is the sole owner after construction.
                    # Close native mux/template state here, never from the
                    # asyncio thread racing a still-running worker.
                    if self._mux is not None:
                        if self._output is not None:
                            # Unfinished, so it gets no trailer: writing one
                            # to a full disk would fail the native close.
                            self._output.close()
                        try:
                            self._mux.close()
                        except Exception as err:
                            self._finish_cleanup_error = err
                        self._mux = None
                    # A PyAV Stream retains its CodecContext. Drop it only
                    # after the finish owner has closed the container.
                    self._enc_stream = None
                    self._aux_streams = {}
                    if self._aux_template_container is not None:
                        try:
                            self._aux_template_container.close()
                        except Exception as err:
                            if self._finish_cleanup_error is None:
                                self._finish_cleanup_error = err
                        self._aux_template_container = None
        return run

    def _log_encoder_open_failure(self) -> None:
        """Record why the encoder would not open (finish thread only).

        The stream's encoder opens lazily on the first frame, long after
        select_encoder's cached probe passed, and libav's reason never
        reaches the exception. Ask libav again with its log captured, and
        drop the cached probe so the next session fails at selection with
        that reason instead of after it reports "playing".
        """
        from upscale_cli.encode import diagnose_encoder_open, forget_probe

        try:
            forget_probe(self._enc_codec, self._enc_pix_fmt, self._enc_options)
            said = diagnose_encoder_open(
                self._enc_codec, self._enc_options, self.out_w, self.out_h, self._enc_pix_fmt,
            )
        except Exception:
            log.exception("encoder open diagnosis failed")
            return
        if said:
            log.error(
                "encoder %s %dx%d would not open; libav says: %s",
                self._enc_codec, self.out_w, self.out_h, " | ".join(said),
            )
        else:
            log.error(
                "encoder %s %dx%d failed to open but opened on retry (transient)",
                self._enc_codec, self.out_w, self.out_h,
            )

    # Stage 1: packets -> decoded frames (+ discard window + backpressure)

    def _decode_work(self) -> None:
        try:
            self._decode_packets()
        finally:
            # The decode thread owns the mappers' writers (close() only kills).
            self._release_mapper()
            if self._held is not None:
                self._held.reset()  # it keeps a decoded frame alive
            spare, self._spare_mapper = self._spare_mapper, None
            if spare is not None:
                spare.close()

    def _decode_packets(self) -> None:
        while True:
            item = self.in_q.get()
            if item is None:
                self._q_dec.put(None)
                return
            if isinstance(item, _FlushCmd):
                # The old epoch's mapper delivers nothing more once released,
                # so the flush goes downstream after all of its frames.
                self._release_mapper()
                self._pending_dynamic.clear()
                self._discard_until = item.target_pts
                self._seek_trace = item.trace
                self._seek_keyframe_seen = False
                self._refused_in_a_row = 0
                if self._held is not None:
                    self._held.reset()
                if item.trace is not None:
                    item.trace.flush_seen_ms = (
                        time.perf_counter() - item.trace.requested_at
                    ) * 1000.0
                self._flush_pending.clear()
                self.stats.paused_for_backpressure = False
                self._apply_epoch_mapping(item.mapping)
                self._decoder = None if self._mapped_epoch else self._open_decoder()
                self._safe_put(self._q_dec, item)
                continue

            if isinstance(item, _AuxPacket):
                if item.epoch >= self._epoch:
                    if self._mapped_epoch:
                        # Behind the mapped frames written before it.
                        with self._abandoned_mapper_ok():
                            self._ensure_mapper(item.epoch).hold(item)
                    else:
                        self._safe_put(self._q_dec, item)
                continue

            pkt: MediaPacket = item
            if pkt.epoch < self._epoch:
                continue
            if pkt.eos:
                if self._mapped_epoch:
                    proc = self._mapper_proc
                    if proc is not None:
                        with self._abandoned_mapper_ok():
                            proc.finish()  # its frames are all out
                        self._release_mapper()
                        if proc.decoded_nothing and not self._source_decoded:
                            raise SourceDecodeError(
                                f"the source video cannot be decoded: the {self.video.codec} "
                                "decoder gave no frame"
                            )
                else:
                    failure = None
                    try:
                        frames = self._decoder.decode(None)
                    except _DAMAGED_PACKET_ERRORS as err:
                        frames, failure = [], err  # the last frames are lost
                        log.warning("could not drain the %s decoder: %s", self.video.codec, err)
                    for frame in frames:
                        self._put_decoded(frame, pkt.epoch)
                    if (failure or self._refused_in_a_row) and not self._source_decoded:
                        raise SourceDecodeError(
                            f"the source video cannot be decoded: the {self.video.codec} "
                            "decoder gave no frame"
                        ) from failure
                    self._decoder = self._open_decoder()  # spent after drain
                self._safe_put(self._q_dec, _Eos(epoch=pkt.epoch))
                continue

            # Backpressure: keep the client buffer topped off (docs/PROTOCOL.md S5).
            if self.client_detached or self.buffered_ms_now() > self.buffer_target_ms:
                self.stats.paused_for_backpressure = True
                while (
                    (self.client_detached
                     or self.buffered_ms_now() > self.buffer_target_ms - _RESUME_BAND_MS)
                    and not self._closed.is_set()
                    and not self._flush_pending.is_set()
                ):
                    time.sleep(0.05)
                self.stats.paused_for_backpressure = False

            if self._mapped_epoch:
                t0 = time.perf_counter()
                self.stats.frames_in += 1
                # Its frames reach _put_decoded on the mapper's reader thread.
                with self._abandoned_mapper_ok():
                    proc = self._ensure_mapper(pkt.epoch)
                    proc.send(
                        pkt.payload, pkt.pts if pkt.pts != NO_TS else None, pkt.keyframe,
                    )
                    if not proc.gives_frames(MAX_REFUSED_PACKETS):
                        proc.write_off()
                        raise SourceDecodeError(
                            f"the source video cannot be decoded: {MAX_REFUSED_PACKETS} "
                            f"{self.video.codec} packets in a row gave no frame"
                        )
                send_ms = (time.perf_counter() - t0) * 1000
                # Handing a packet over; while the mapper is the slowest stage
                # this is its time per frame (the write waits for it).
                self.stats.add_stage_time("map", send_ms)
                trace = self._seek_trace
                if trace is not None and trace.first_frame_ms is None:
                    trace.discard_decode_ms += send_ms
                continue

            if self._dynamic_hdr and pkt.pts != NO_TS:
                dynamic = extract_dynamic_hdr(
                    pkt.payload, self._nal_length_size, dovi_rpu=self.dolby_vision_rpu,
                )
                if dynamic is not None:
                    _remember(self._pending_dynamic, pkt.pts, dynamic)

            t0 = time.perf_counter()
            # av.Packet(bytes) in PyAV >= 18 wraps the bytes buffer zero-copy
            # WITHOUT ffmpeg's required AV_INPUT_BUFFER_PADDING_SIZE; decoder
            # bitstream readers overread past size by design, so payloads
            # ending near a page boundary crash with a read-AV inside
            # avcodec (captured at avcodec-62+0x351118, intermittent).
            # Packet(size) uses av_new_packet, which allocates padded and
            # zeroed; update() copies the payload in.
            av_pkt = av.Packet(len(pkt.payload))
            av_pkt.update(pkt.payload)
            av_pkt.pts = pkt.pts if pkt.pts != NO_TS else None
            av_pkt.dts = pkt.dts if pkt.dts != NO_TS else None
            av_pkt.time_base = self.video.time_base
            self.stats.frames_in += 1
            frames = self._decode(av_pkt, pkt.keyframe)
            decode_ms = (time.perf_counter() - t0) * 1000
            self.stats.add_stage_time("decode", decode_ms)
            trace = self._seek_trace
            if trace is not None and trace.first_frame_ms is None:
                # Everything decoded before the first surviving frame is the
                # discard window's cost, whether or not the packet produced
                # output (reordering delay counts too).
                trace.discard_decode_ms += decode_ms
            for frame in frames:
                self._put_decoded(frame, pkt.epoch)

    def _decode(self, av_pkt: av.Packet, keyframe: bool) -> list[av.VideoFrame]:
        """Frames completed by a source packet.

        A packet the software decoder refuses as damaged is dropped and the
        decoder kept: it goes on from the next packet, whose frames keep their
        timestamps. Only a source that stays undecodable ends the session.
        """
        try:
            frames = self._decoder.decode(av_pkt)
        except Exception as err:
            if self._decoder_is_hw:
                # NVDEC opened but failed at runtime: retry in software.
                self._hw_decode_failed = True
                log.info("NVDEC decode failed at runtime; falling back to software")
                self._decoder = self._open_decoder()
                return self._decode(av_pkt, keyframe)
            if not isinstance(err, _DAMAGED_PACKET_ERRORS):
                raise
            frames = self._restart_at(av_pkt) if keyframe else None
            if frames is None:
                self._drop_damaged(av_pkt, err)
                return []
        if frames:
            self._refused_in_a_row = 0
        return frames

    def _restart_at(self, keyframe: av.Packet) -> list[av.VideoFrame] | None:
        """A refused keyframe in a new decoder; None if that refuses it too.

        A keyframe needs nothing before it, so the decoder may be at fault:
        earlier damage can jam FFmpeg's VP9 decoder for good. The old decoder
        stays when the keyframe itself is damaged, for the frames after it.
        """
        decoder = self._open_decoder()
        try:
            frames = decoder.decode(keyframe)
        except _DAMAGED_PACKET_ERRORS:
            return None
        log.info("restarted the %s decoder at a keyframe", self.video.codec)
        self._decoder = decoder
        return frames

    def _drop_damaged(self, av_pkt: av.Packet, err: Exception) -> None:
        self.stats.packets_dropped += 1
        self._refused_in_a_row += 1
        pts = av_pkt.pts
        if pts is not None:
            self._pending_dynamic.pop(pts, None)
        if self._drop_log_due():
            log.warning(
                "dropped a damaged %s packet at %s (%d so far): %s",
                self.video.codec, self._source_time(pts), self.stats.packets_dropped, err,
            )
        if self._refused_in_a_row >= MAX_REFUSED_PACKETS:
            raise SourceDecodeError(
                f"the source video cannot be decoded: the {self.video.codec} decoder "
                f"refused {self._refused_in_a_row} packets in a row"
            ) from err

    def _drop_log_due(self) -> bool:
        """Whether to log a loss now: the first, then one per interval."""
        now = time.monotonic()
        if now < self._next_drop_log:
            return False
        self._next_drop_log = now + _DROP_LOG_INTERVAL_S
        return True

    def _source_time(self, pts: int | None) -> str:
        return f"{float(pts * self.video.time_base):.3f} s" if pts is not None else "an unknown time"

    _HW_PIX_FMTS = {"cuda", "d3d11", "d3d11va_vld", "vaapi", "qsv"}

    def _note_seek_keyframe(self, pts: int) -> None:
        """First frame out of the decoder after a flush: this is where the
        source seek actually landed. Decide here whether the keyframe-to-target
        span is worth decoding at all."""
        self._seek_keyframe_seen = True
        gap_s = float((self._discard_until - pts) * self.video.time_base)
        trace = self._seek_trace
        if trace is not None:
            trace.keyframe_pts = pts
            trace.keyframe_gap_s = gap_s
        if self.seek_discard_max_s is not None and gap_s > self.seek_discard_max_s:
            if trace is not None:
                trace.mode = "keyframe"
            log.info(
                "seek: keyframe %.2fs before target (> %.2fs) — emitting from "
                "the keyframe instead of decoding the discard window",
                gap_s, self.seek_discard_max_s,
            )
            self._discard_until = None

    def _put_decoded(self, frame: av.VideoFrame, epoch: int) -> None:
        self._source_decoded = True
        # Claimed before the discard window so dropped frames free theirs.
        dynamic = (
            self._pending_dynamic.pop(frame.pts, None)
            if self._pending_dynamic and frame.pts is not None else None
        )
        if frame.pts is not None and self._discard_until is not None:
            if not self._seek_keyframe_seen:
                self._note_seek_keyframe(frame.pts)
            if self._discard_until is not None:
                if frame.pts < self._discard_until:
                    if self._seek_trace is not None:
                        self._seek_trace.frames_discarded += 1
                    return
                self._discard_until = None
        trace = self._seek_trace
        if trace is not None and trace.first_frame_ms is None:
            trace.first_frame_ms = (time.perf_counter() - trace.requested_at) * 1000.0
            trace.first_frame_pts = frame.pts
        if self._source_color is None:
            tags = color_tags_of(frame)
            if self.video.color_tags is not None:
                tags = fill_unspecified(tags, self.video.color_tags)
            # Published before the frame is queued, so later stages see them.
            # (Never on a mapped epoch: its colour is the mapping's.)
            self._source_color = VideoColor.resolve_values(*tags, self.video.width, self.video.height)
            self._native_color = self._source_color
            self._hdr_signalling = self._deep_hevc and (
                self.dolby_vision_rpu or self._source_color.is_hdr
            )
            self._dynamic_hdr = self._hdr_signalling and self.video.codec == "hevc"
        static = None
        if self._hdr_signalling:
            # The bitstream's mastering display / light level SEI, which the
            # decoder exports on each frame, else the container's. Read
            # before a hardware download, whose frame has no side data.
            static = StaticHdr.from_side_data(frame.side_data).or_else(self.video.hdr_static)
        if frame.format.name in self._HW_PIX_FMTS:
            # Download NVDEC frames on the decode thread (parallel with infer).
            cpu = frame.reformat(format="p010le" if self.bit_depth > 8 else "nv12")
            cpu.pts = frame.pts
            cpu.time_base = frame.time_base
            frame = cpu
        if epoch < self._epoch:
            return
        if self.upscaler is not None:
            if self._held is not None and self._held.repeats(frame):
                self._safe_put(self._q_dec, _Frame(
                    epoch=epoch, pts=frame.pts, repeats=True, hdr=dynamic, static_hdr=static,
                ))
                return
            # Convert to RGB on the decode thread so swscale runs in parallel
            # with GPU inference instead of idling the worker between frames.
            t_rgb = time.perf_counter()
            rgb_frame = self._source_color.to_rgb(self._in_reformatter, frame, self._rgb_format)
            rgb = rgb_frame.to_ndarray(format=self._rgb_format)
            self.stats.add_stage_time("rgb", (time.perf_counter() - t_rgb) * 1000)
            self._safe_put(self._q_dec, _Frame(
                epoch=epoch, pts=frame.pts, rgb=rgb, hdr=dynamic, static_hdr=static,
            ))
            return
        self._safe_put(self._q_dec, _Frame(
            epoch=epoch, pts=frame.pts, frame=frame, hdr=dynamic, static_hdr=static,
        ))

    # Stage 2: decoded frames -> upscaled rgb (GPU inference)

    def _infer_work(self) -> None:
        while True:
            item = self._q_dec.get()
            if item is None:
                self._q_up.put(None)
                return
            if isinstance(item, (_FlushCmd, _Eos, _AuxPacket)):
                self._safe_put(self._q_up, item)
                continue
            if item.epoch < self._epoch:
                item.release()
                continue
            if item.repeats:
                self.stats.frames_reused += 1
            elif self.upscaler is not None:
                self.stats.frames_modelled += 1
                t0 = time.perf_counter()
                src_rgb = item.rgb
                item.rgb = None
                item.frame = None
                if hasattr(self.upscaler, "infer_leased"):
                    try:
                        item.rgb, item.release_rgb = self.upscaler.infer_leased(src_rgb)
                    except RuntimeError:
                        if self._closed.is_set():
                            return
                        raise
                else:
                    item.rgb = self.upscaler._infer_with_fallback(src_rgb)
                self.stats.add_stage_time("infer", (time.perf_counter() - t0) * 1000)
            if not self._safe_put(self._q_up, item):
                item.release()

    def _rgb_to_video_frame(self, rgb: np.ndarray) -> av.VideoFrame:
        """Pack an HWC uint8/uint16 RGB array into an ``av.VideoFrame`` without
        holding the GIL across a 50+ MB copy or page-faulting a fresh 4K buffer
        every frame. Only reuses the scratch frame when ``to_output`` will
        immediately convert it into a separate encoder frame."""
        oh, ow = rgb.shape[:2]
        will_reformat = (ow, oh, self._rgb_format) != (self.out_w, self.out_h, self._enc_pix_fmt)
        if will_reformat:
            frame = self._finish_rgb_frame
            if frame is None or (frame.width, frame.height, frame.format.name) != (ow, oh, self._rgb_format):
                frame = av.VideoFrame(ow, oh, self._rgb_format)
                self._finish_rgb_frame = frame
        else:
            frame = av.VideoFrame(ow, oh, self._rgb_format)
        plane = frame.planes[0]
        itemsize = rgb.dtype.itemsize
        dst = np.ndarray(
            shape=(oh, ow, 3),
            dtype=rgb.dtype,
            buffer=plane,
            strides=(plane.line_size, 3 * itemsize, itemsize),
        )
        np.copyto(dst, rgb)
        return frame

    # Stage 3: upscaled frames -> fit -> encode -> downlink packets

    def _finish_work(self) -> None:
        while True:
            item = self._q_up.get()
            if item is None:
                return
            if isinstance(item, _FlushCmd):
                self._open_mux()  # abandon the old epoch's container
                self._pending_out_hdr.clear()
                self._last_out = None
                self._finish_trace = item.trace
                self._need_discontinuity = True
                continue
            if isinstance(item, _Eos):
                if item.epoch < self._epoch:
                    continue
                # Drain encoder, finalize the container, ship the trailer.
                for av_pkt in self._enc_stream.encode(None):
                    self._mux.mux(self._with_hdr_signalling(av_pkt))
                self._mux.close()
                self._mux = None
                self._flush_chunk(item.epoch, NO_TS, keyframe=False)
                self.emit(MediaPacket(payload=b"", flags=FLAG_EOS, epoch=item.epoch))
                if self._output is None:
                    self._open_mux()  # ready in case another epoch follows
                continue
            if item.epoch < self._epoch:
                if isinstance(item, _Frame):
                    item.release()
                continue
            if isinstance(item, _AuxPacket):
                stream = self._aux_streams.get(item.info.stream_index)
                if stream is None:
                    continue
                packet = item.info.packet
                packet.stream = stream
                self._mux.mux(packet)
                if not self._need_discontinuity:
                    # Audio after the last video frame, or across a long gap
                    # in it, must not wait in the sink for the next frame or
                    # EOS. Until the epoch's first video chunk has gone out it
                    # does wait: that chunk opens the epoch (discontinuity +
                    # keyframe) and ends the seek's progress narration.
                    self._flush_chunk(item.epoch, None, keyframe=False)
                continue

            t0 = time.perf_counter()
            if item.repeats:
                # Encoded again as its own frame. Its pixels are libav's, not
                # the model's buffer, which the first use released.
                out = self._last_out
            else:
                out = self._fit(item)
                if self._held is not None:
                    self._last_out = out
            out.pts = item.pts
            out.time_base = self.video.time_base
            t1 = time.perf_counter()
            self.stats.add_stage_time("fit", (t1 - t0) * 1000)
            if not self._enc_tagged:
                self._source_color.tag(self._enc_stream.codec_context)
                self._enc_tagged = True
            if self._hdr_signalling and item.pts is not None and (
                item.hdr is not None or item.static_hdr
            ):
                _remember(self._pending_out_hdr, item.pts, (item.hdr, item.static_hdr))
            keyframe = False
            for av_pkt in self._enc_stream.encode(out):
                keyframe = keyframe or bool(av_pkt.is_keyframe)
                self._mux.mux(self._with_hdr_signalling(av_pkt))
            self.stats.add_stage_time("encode", (time.perf_counter() - t1) * 1000)
            self.stats.tick_out(item.pts if item.pts is not None else NO_TS)
            self._flush_chunk(item.epoch, item.pts, keyframe)

    def _fit(self, item: _Frame) -> av.VideoFrame:
        """The picture as the encoder takes it, in a frame of its own; the
        item's leased buffer is released."""
        try:
            if item.rgb is not None:
                rgb = item.rgb
            elif self._crop_box is not None:
                # Inferred frames are already RGB. Passthrough+cover needs one
                # conversion before the array crop; keep its swscale context
                # separate from the final scale/format conversion.
                crop_source = self._source_color.to_rgb(
                    self._crop_reformatter, item.frame, self._rgb_format,
                )
                rgb = crop_source.to_ndarray(format=self._rgb_format)
            else:
                rgb = None
            if rgb is not None:
                if self._crop_box is not None:
                    x, y, crop_w, crop_h = self._crop_box
                    rgb = rgb[y:y + crop_h, x:x + crop_w]
                out = self._rgb_to_video_frame(rgb)
                # _rgb_to_video_frame copied into libav's buffer; release any leased
                # shm_out slot before swscale and encode so the worker can reuse it.
                del rgb
                item.release()
            else:
                out = item.frame
        finally:
            item.release()
        if (out.width, out.height, out.format.name) != (self.out_w, self.out_h, self._enc_pix_fmt):
            # Single swscale pass: scale + pixel format together.
            out = self._source_color.to_output(
                self._reformatter, out, width=self.out_w, height=self.out_h,
                pix_fmt=self._enc_pix_fmt, interpolation=self._interpolation,
            )
        return out

    def _with_hdr_signalling(self, av_pkt: av.Packet) -> av.Packet:
        """The encoded packet with the HDR metadata its encoder cannot write:
        the source frame's static SEI if it is a keyframe, its HDR10+ SEI and
        Dolby Vision RPU on every packet (finish thread)."""
        if not self._hdr_signalling:
            return av_pkt
        dynamic, static = (
            self._pending_out_hdr.pop(av_pkt.pts, (None, None))
            if self._pending_out_hdr and av_pkt.pts is not None else (None, None)
        )
        prefix, suffix = dynamic_hdr_nals(dynamic) if dynamic is not None else ([], [])
        if av_pkt.is_keyframe:
            # A frame whose metadata went untracked keeps the last written.
            if static and static != self._static_hdr:
                self._static_hdr, self._static_hdr_nals = static, static.sei_nals()
            prefix = self._static_hdr_nals + prefix
        if not prefix and not suffix:
            return av_pkt
        data = inject_hevc_metadata(bytes(av_pkt), prefix=prefix, suffix=suffix)
        if data is None:
            return av_pkt
        if dynamic is not None:
            self.stats.dovi_rpu_frames += dynamic.dovi_rpu is not None
            self.stats.hdr10plus_frames += bool(dynamic.hdr10plus)
        out = av.Packet(len(data))
        out.update(data)
        out.stream = av_pkt.stream
        out.time_base = av_pkt.time_base
        out.pts, out.dts, out.duration = av_pkt.pts, av_pkt.dts, av_pkt.duration
        out.is_keyframe = av_pkt.is_keyframe
        return out

    def _log_seek_trace(self, trace: SeekTrace) -> None:
        log.info(
            "seek epoch=%d target_pts=%d mode=%s: flush_seen=%.0fms "
            "keyframe_gap=%s discarded=%d frames (%.0fms decode) "
            "first_frame=+%.0fms first_packet=+%.0fms",
            trace.epoch, trace.target_pts, trace.mode,
            trace.flush_seen_ms or 0.0,
            "n/a" if trace.keyframe_gap_s is None else f"{trace.keyframe_gap_s:.2f}s",
            trace.frames_discarded, trace.discard_decode_ms,
            trace.first_frame_ms or 0.0, trace.first_packet_ms or 0.0,
        )

    def _flush_chunk(self, epoch: int, pts: int | None, keyframe: bool) -> None:
        """Ship whatever container bytes the muxer has produced so far."""
        data = self._sink_buf.drain()
        if not data:
            return
        trace = self._finish_trace
        if trace is not None and trace.first_packet_ms is None and epoch >= trace.epoch:
            trace.first_packet_ms = (time.perf_counter() - trace.requested_at) * 1000.0
            self._log_seek_trace(trace)
        flags = FLAG_KEYFRAME if keyframe else 0
        if self._need_discontinuity:
            flags |= FLAG_DISCONTINUITY
            self._need_discontinuity = False
        # Mux flushes can include a large audio tail or many subtitle events.
        # Container chunk boundaries are arbitrary: split without changing any
        # bytes, and mark only the first fragment as the epoch discontinuity.
        for offset in range(0, len(data), MAX_PAYLOAD_BYTES):
            self.emit(MediaPacket(
                payload=data[offset:offset + MAX_PAYLOAD_BYTES],
                flags=flags,
                epoch=epoch,
                pts=pts if pts is not None else NO_TS,
                dts=NO_TS,
            ))
            flags = 0
