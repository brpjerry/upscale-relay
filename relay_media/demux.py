"""Thread-safe video demux used by uplink clients and server-hosted media."""

from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import io
import logging
import os
import re
import threading
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator

import av

from relay_protocol import FLAG_KEYFRAME, NO_TS, MediaPacket
from .hdr import DolbyVisionConfig, StaticHdr, has_hdr10plus, tags_to_wire
from .subtitles import INDEXABLE_SUBTITLE_CODECS, SubtitleIndex

log = logging.getLogger("relay.media")


_AUDIO_PREROLL_S = 0.25
# An unseen forward seek indexes subtitle events from at most this far before
# the target. Scanning the whole unplayed prefix instead read nearly the entire
# file on every far seek (minutes over SMB for a long remux). Dialogue lasts a
# few seconds; an event that started earlier than this and is still on screen
# at the target is not replayed.
_SUBTITLE_LOOKBACK_S = 10.0
_SAFE_ATTACHMENT_CHAR = re.compile(r"[^A-Za-z0-9._-]+")
_FONT_MIME_TYPES = {
    "application/x-truetype-font",
    "application/x-font-ttf",
    "application/vnd.ms-opentype",
    "application/x-font-opentype",
    "font/ttf",
    "font/otf",
}
_MAX_CACHED_ATTACHMENT_BYTES = 64 * 1024 * 1024
_MAX_CACHED_MANIFEST_BYTES = 256 * 1024 * 1024
_SERVER_ATTACHMENT_CACHE_BYTES = 512 * 1024 * 1024
_SERVER_ATTACHMENT_CACHE_ENTRIES = 1024
_ATTACHMENT_INFO_CACHE: OrderedDict[
    tuple[str, int, int], tuple["AttachmentInfo", ...]
] = OrderedDict()
_ATTACHMENT_INFO_CACHE_SIZE = 0
_ATTACHMENT_INFO_CACHE_LOCK = threading.Lock()


@dataclass
class PacketInfo:
    payload: bytes
    pts: int
    dts: int
    keyframe: bool


@dataclass
class AuxiliaryPacketInfo:
    """One original audio/subtitle packet retained for stream-copy muxing.

    The packet itself is handed off intact so codec side data (notably audio
    skip samples and Matroska block additions) is not lost by serializing it
    through bytes. Ownership moves from the demux worker to the pipeline finish
    thread; no container or codec is shared between those threads.
    """

    packet: av.Packet
    stream_index: int
    order_s: float


@dataclass(frozen=True, slots=True)
class AttachmentInfo:
    name: str
    mimetype: str
    size: int
    sha256: str
    data: bytes

    @property
    def cache_supported(self) -> bool:
        return self.mimetype.lower() in _FONT_MIME_TYPES

    def manifest_entry(self) -> dict:
        return {
            "name": self.name,
            "mimetype": self.mimetype,
            "size": self.size,
            "sha256": self.sha256,
        }


def sanitize_attachment_name(name: str, fallback: str = "attachment") -> str:
    """Return a bounded basename safe for a client-side cache directory."""
    basename = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    basename = "".join(ch for ch in basename if ch >= " " and ch != "\x7f")
    basename = _SAFE_ATTACHMENT_CHAR.sub("_", basename).strip(" ._")
    if not basename or basename in (".", ".."):
        basename = fallback
    return basename[:128]


def in_source_order(
    video: Iterator[PacketInfo], auxiliary: Iterator[AuxiliaryPacketInfo],
    video_time_base: Fraction,
) -> Iterator[tuple[str, PacketInfo | AuxiliaryPacketInfo]]:
    """``("video" | "aux", packet)`` from two independently read demuxers,
    merged by source timestamp."""
    sentinel = object()
    next_video, next_aux = next(video, sentinel), next(auxiliary, sentinel)
    while next_video is not sentinel or next_aux is not sentinel:
        if next_video is sentinel:
            video_first = False
        elif next_aux is sentinel:
            video_first = True
        else:
            stamp = next_video.dts if next_video.dts != NO_TS else next_video.pts
            video_s = float(stamp * video_time_base) if stamp != NO_TS else float("inf")
            video_first = video_s <= next_aux.order_s
        if video_first:
            yield "video", next_video
            next_video = next(video, sentinel)
        else:
            yield "aux", next_aux
            next_aux = next(auxiliary, sentinel)


def coded_side_data(codec_context) -> dict:
    """A stream's side data by name; empty on PyAV releases without
    ``CodecContext.coded_side_data`` (pyproject allows them), where container
    HDR metadata and Dolby Vision records simply go unread."""
    return dict(getattr(codec_context, "coded_side_data", None) or {})


def _source_identity(path: str) -> tuple[str, int, int]:
    stat = os.stat(path)
    return os.path.abspath(path), stat.st_size, stat.st_mtime_ns


# MP4's text subtitles, which Matroska has no codec id for.
_MP4_TEXT = "mov_text"


def matroska_template(stream: av.stream.Stream) -> av.stream.Stream | None:
    """What to copy ``stream`` into Matroska from: itself, a plain-text track
    for MP4 text subtitles (``AuxiliaryTrack`` converts their packets), or
    None for a track that Matroska cannot hold."""
    if stream.codec_context is not None and stream.codec_context.name == _MP4_TEXT:
        # The template keeps its container alive.
        return av.open(io.BytesIO(b"1\n00:00:00,000 --> 00:00:01,000\n-\n"), format="srt").streams[0]
    try:
        with av.open(io.BytesIO(), "w", format="matroska") as probe:
            probe.add_stream_from_template(stream)
            probe.start_encoding()  # some are only refused by the header
    except (av.FFmpegError, ValueError):
        return None
    return stream


def _plain_text(packet: av.Packet) -> av.Packet | None:
    """An MP4 text subtitle as plain text; None for the empty ones that fill
    the gaps. The sample is a 16-bit length, the text, then its styling."""
    data = bytes(packet)
    text = data[2:2 + int.from_bytes(data[:2], "big")]
    if text.startswith((b"\xfe\xff", b"\xff\xfe")):
        text = text.decode("utf-16", "replace").encode()
    if not text:
        return None
    plain = av.Packet(len(text))
    plain.update(text)
    plain.pts, plain.dts, plain.duration = packet.pts, packet.dts, packet.duration
    plain.time_base = packet.time_base
    return plain


# SMPTE ST 2084 (PQ), the transfer HDR10+ accompanies.
_PQ_TRANSFER = 16
# Packets an HDR10+ check reads looking for the first keyframe (normally the
# first packet; a file starting mid-GOP has its keyframe within a few).
_HDR10PLUS_SCAN_PACKETS = 16


class VideoTrack:
    """Wrap a media file's first video stream for packet-level streaming."""

    def __init__(self, path: str):
        self.path = path
        self._container = av.open(path)
        if not self._container.streams.video:
            self._container.close()
            raise ValueError("The file has no video")
        self._stream = self._container.streams.video[0]
        # Snapshot auxiliary presence while this worker owns the open container;
        # GUI startup decisions must not inspect native stream lists mid-demux.
        self.has_audio_tracks = bool(self._container.streams.audio)
        self.has_subtitle_tracks = bool(self._container.streams.subtitles)
        self.has_auxiliary_tracks = self.has_audio_tracks or self.has_subtitle_tracks
        # FFmpeg colour tags (matrix, range, primaries, transfer) as probed.
        cc = self._stream.codec_context
        self.color_tags = (
            int(cc.colorspace), int(cc.color_range), int(cc.color_primaries), int(cc.color_trc),
        )
        # What a deep-colour (HDR / 10-bit) session needs before any frame is
        # decoded: sample depth, container HDR10 metadata (Matroska Colour,
        # MP4 mdcv/clli) and the Dolby Vision configuration record.
        fmt = cc.format
        self.bit_depth = max((c.bits for c in fmt.components), default=0) if fmt else 0
        side_data = coded_side_data(cc)
        self.hdr_static = StaticHdr.from_side_data(side_data)
        self.dolby_vision = DolbyVisionConfig.from_side_data(side_data.get("dovi_conf", b""))
        # Serializes native demux/seek calls: a cancelled asyncio task's
        # in-flight to_thread(next, ...) keeps running on its worker thread,
        # and concurrent libav access is a native crash, not an exception.
        self._lock = threading.Lock()
        # Iterator invalidation must never wait for a potentially slow native
        # demux/seek holding _lock (e.g. an outstanding SMB read). Callers may
        # create the replacement iterator on the asyncio/GUI thread.
        self._generation_lock = threading.Lock()
        self._iter_gen = 0

    @property
    def time_base(self) -> Fraction:
        return self._stream.time_base

    @property
    def average_rate(self) -> Fraction | None:
        return self._stream.average_rate

    def open_session_video_dict(self) -> dict:
        cc = self._stream.codec_context
        extradata = bytes(cc.extradata) if cc.extradata else None
        avg = self._stream.average_rate
        video = {
            "codec": cc.name,
            "extradata_b64": base64.b64encode(extradata).decode() if extradata else None,
            "width": cc.width,
            "height": cc.height,
            "time_base": [self.time_base.numerator, self.time_base.denominator],
            "avg_rate": [avg.numerator, avg.denominator] if avg else None,
        }
        # Pixel shape of anamorphic sources; unknown (0/1) is left out, which
        # the server reads as square pixels. The stream's value includes a
        # container override such as Matroska display dimensions.
        sar = self._stream.sample_aspect_ratio or cc.sample_aspect_ratio
        if sar and sar > 0:
            sar = Fraction(sar.numerator, sar.denominator)
            video["sample_aspect_ratio"] = [sar.numerator, sar.denominator]
        # Colour as the container declares it: the server's decoder sees only
        # the bitstream, which may leave tags unspecified that the container
        # sets. The rest decides and describes a deep-colour downlink.
        video["color"] = tags_to_wire(self.color_tags)
        if self.bit_depth:
            video["bit_depth"] = self.bit_depth
        if self.hdr_static:
            video["hdr"] = self.hdr_static.to_wire()
        if self.dolby_vision is not None:
            video["dolby_vision"] = self.dolby_vision.to_wire()
        return video

    def first_keyframe_hdr10plus(self) -> bool:
        """Whether the first keyframe carries HDR10+ (ST 2094-40): an uplink's
        ``open_session.video.hdr10plus`` (PROTOCOL §3.6). Only a PQ HEVC
        stream is read, through a container of its own, so the packets()
        iterators keep their place. A failed read is False."""
        cc = self._stream.codec_context
        if cc.name != "hevc" or self.color_tags[3] != _PQ_TRANSFER:
            return False
        extradata = bytes(cc.extradata) if cc.extradata else None
        try:
            with av.open(self.path) as probe:
                stream = probe.streams.video[0]
                for count, packet in enumerate(probe.demux(stream)):
                    if count >= _HDR10PLUS_SCAN_PACKETS:
                        break
                    if packet.is_keyframe and packet.size:
                        return has_hdr10plus(bytes(packet), cc.name, extradata)
        except (av.FFmpegError, OSError) as err:
            log.warning("could not read HDR10+ from %s: %r", self.path, err)
        return False

    def packets(self, from_pts: int | None = None) -> Iterator[PacketInfo]:
        """Iterate packets, optionally seeking to a keyframe before ``from_pts``.

        Each new iterator invalidates older iterators. This is load-bearing:
        cancelled ``asyncio.to_thread`` calls keep running and must not steal
        packets from a newer post-seek iterator that shares the container.
        """
        with self._generation_lock:
            self._iter_gen = gen = self._iter_gen + 1
        return self._packet_iter(gen, from_pts)

    def _packet_iter(self, gen: int, from_pts: int | None) -> Iterator[PacketInfo]:
        with self._lock:
            if self._iter_gen != gen:
                return
            if from_pts is not None:
                self._container.seek(from_pts, stream=self._stream, backward=True, any_frame=False)
            iterator = self._container.demux(self._stream)
        while True:
            with self._lock:
                if self._iter_gen != gen:
                    return
                try:
                    packet = next(iterator)
                except StopIteration:
                    return
            if packet.pts is None and packet.size == 0:
                continue
            yield PacketInfo(
                payload=bytes(packet),
                pts=packet.pts if packet.pts is not None else NO_TS,
                dts=packet.dts if packet.dts is not None else NO_TS,
                keyframe=bool(packet.is_keyframe),
            )

    def media_packet(self, info: PacketInfo, epoch: int, discontinuity: bool = False) -> MediaPacket:
        flags = FLAG_KEYFRAME if info.keyframe else 0
        if discontinuity:
            from relay_protocol import FLAG_DISCONTINUITY

            flags |= FLAG_DISCONTINUITY
        return MediaPacket(payload=info.payload, flags=flags, epoch=epoch, pts=info.pts, dts=info.dts)

    def chapters(self) -> list[dict]:
        """Chapter list as wire-format dicts (docs/PROTOCOL.md session_opened).

        Each entry: {"start_s": float, "end_s": float | None, "title": str | None},
        sorted by start. Empty when the container has no chapters.
        """
        with self._lock:
            raw = self._container.chapters()
        chapters = []
        for chapter in raw:
            time_base = chapter.get("time_base")
            if not time_base:  # PyAV 19+ reads a missing time base as 0/1, not None
                continue
            start_s = float(chapter["start"] * time_base)
            end = chapter.get("end")
            end_s = float(end * time_base) if end is not None else None
            title = (chapter.get("metadata") or {}).get("title")
            chapters.append({
                "start_s": max(0.0, start_s),
                "end_s": end_s,
                "title": title or None,
            })
        chapters.sort(key=lambda c: c["start_s"])
        return chapters

    def duration_seconds(self) -> float | None:
        if self._stream.duration:
            return float(self._stream.duration * self.time_base)
        if self._container.duration:
            return self._container.duration / av.time_base
        return None

    def close(self) -> None:
        with self._generation_lock:
            self._iter_gen += 1
        with self._lock:
            self._container.close()


class AuxiliaryTrack:
    """Seekable audio/subtitle demuxer for a server-hosted source.

    It deliberately owns a second input container. The video demuxer can be
    blocked or cancelled independently during an epoch change without two
    threads ever touching one native container. Source reads may therefore be
    duplicated, but only the compact selected packets are sent to the client.

    ``seekable=False`` is for a file that is read once, from its start: with
    no seek there is no display state to restore, so every track that Matroska
    can hold is there, bitmap subtitles included, and nothing is indexed.
    ``left_out`` names the tracks it cannot hold.
    """

    def __init__(self, path: str, *, seekable: bool = True):
        self.path = path
        self._container = av.open(path)
        self._streams = [
            stream for stream in self._container.streams
            if stream.type in ("audio", "subtitle")
        ]
        self.left_out: list[str] = []
        if not seekable:
            held = {s.index for s in self._streams if matroska_template(s) is not None}
            self.left_out = [
                f"{s.type} track {s.index}" + (f" ({s.codec_context.name})" if s.codec_context else "")
                for s in self._streams if s.index not in held
            ]
            self._streams = [s for s in self._streams if s.index in held]
        # Matroska normally indexes video keyframes, not every audio packet.
        # Seeking this auxiliary-only demuxer against an audio stream can make
        # libav scan from a much earlier cue before packets() yields anything
        # (7 s on a real 23-minute anime file).  Anchor on the video's cue
        # index while still asking demux() for audio/subtitle packets only.
        self._seek_stream = next(
            iter(self._container.streams.video),
            next((stream for stream in self._streams if stream.type == "audio"), None),
        )
        self._subtitle_streams = [  # those to index for a seek
            stream for stream in self._streams if stream.type == "subtitle" and seekable
        ]
        if self._subtitle_streams and (
            not hasattr(av.Packet, "iter_sidedata")
            or any(stream.codec_context.name not in INDEXABLE_SUBTITLE_CODECS
                   for stream in self._subtitle_streams)
        ):
            self._container.close()
            raise ValueError("subtitle codec needs external media for complete post-seek display state")
        self._subtitle_index: SubtitleIndex | None = None
        self._index_covered_s = float("-inf")
        self._index_eof = False
        # Non-contiguous [start, end) spans indexed by bounded seek lookbacks.
        self._index_windows: list[tuple[float, float]] = []
        self.subtitle_index_progress: tuple[float, float] | None = None
        self.attachments: tuple[AttachmentInfo, ...] = ()
        if seekable:  # the pipeline copies them into a file from the source itself
            self.attachments = self._cached_attachment_info(
                path, list(self._container.streams.attachments))
        self.attachment_bytes = sum(attachment.size for attachment in self.attachments)
        self._lock = threading.Lock()
        # Iterator invalidation must never wait for a potentially slow native
        # demux/seek holding _lock (e.g. an outstanding SMB read). Callers may
        # create the replacement iterator on the asyncio/GUI thread.
        self._generation_lock = threading.Lock()
        self._iter_gen = 0
        if not seekable:
            return
        try:
            self._validate_matroska_mux(self.attachments)
        except Exception:
            self._container.close()
            raise

    @staticmethod
    def _attachment_info(attachment) -> AttachmentInfo:
        metadata = dict(attachment.metadata)
        raw_name = metadata.get("filename") or attachment.name or f"attachment-{attachment.index}"
        name = sanitize_attachment_name(raw_name, f"attachment-{attachment.index}")
        mimetype = attachment.mimetype or metadata.get("mimetype") or "application/octet-stream"
        data = bytes(attachment.data)
        return AttachmentInfo(
            name=name,
            mimetype=str(mimetype),
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            data=data,
        )

    @classmethod
    def _cached_attachment_info(cls, path: str, raw: list) -> tuple[AttachmentInfo, ...]:
        """Cache immutable hashes/bodies by path, size, and nanosecond mtime."""
        global _ATTACHMENT_INFO_CACHE_SIZE
        identity = _source_identity(path)
        with _ATTACHMENT_INFO_CACHE_LOCK:
            cached = _ATTACHMENT_INFO_CACHE.get(identity)
            if cached is not None:
                _ATTACHMENT_INFO_CACHE.move_to_end(identity)
                return cached
        created = tuple(cls._attachment_info(attachment) for attachment in raw)
        created_size = sum(item.size for item in created)
        # Do not let one pathological file evict the whole reusable cache; the
        # active AuxiliaryTrack still owns this tuple for its session.
        if created_size > _SERVER_ATTACHMENT_CACHE_BYTES:
            return created
        with _ATTACHMENT_INFO_CACHE_LOCK:
            existing = _ATTACHMENT_INFO_CACHE.get(identity)
            if existing is not None:
                _ATTACHMENT_INFO_CACHE.move_to_end(identity)
                return existing
            _ATTACHMENT_INFO_CACHE[identity] = created
            _ATTACHMENT_INFO_CACHE_SIZE += created_size
            while (
                (
                    _ATTACHMENT_INFO_CACHE_SIZE > _SERVER_ATTACHMENT_CACHE_BYTES
                    or len(_ATTACHMENT_INFO_CACHE) > _SERVER_ATTACHMENT_CACHE_ENTRIES
                )
                and _ATTACHMENT_INFO_CACHE
            ):
                _old_key, old = _ATTACHMENT_INFO_CACHE.popitem(last=False)
                _ATTACHMENT_INFO_CACHE_SIZE -= sum(item.size for item in old)
        return created

    def _validate_matroska_mux(self, attachments: tuple[AttachmentInfo, ...]) -> None:
        """Fail early when any source auxiliary codec cannot be remuxed.

        Server libraries also accept containers such as MP4. A codec like
        mov_text may be valid there but unsupported by Matroska; negotiation
        must downgrade that file to the external path before a pipeline/model
        is built, not fail playback minutes later.
        """
        if not self._streams and not attachments:
            return
        target = io.BytesIO()
        with av.open(target, "w", format="matroska") as output:
            for stream in self._streams:
                output.add_stream_from_template(stream)
            for attachment in attachments:
                output.add_attachment(attachment.name, attachment.mimetype, attachment.data)

    @property
    def has_streams(self) -> bool:
        return bool(self._streams)

    @property
    def attachment_cache_supported(self) -> bool:
        return (
            all(
                attachment.cache_supported
                and attachment.size <= _MAX_CACHED_ATTACHMENT_BYTES
                for attachment in self.attachments
            )
            and self.attachment_bytes <= _MAX_CACHED_MANIFEST_BYTES
        )

    def attachment_manifest(self) -> list[dict]:
        return [attachment.manifest_entry() for attachment in self.attachments]

    def attachment_by_hash(self, digest: str) -> AttachmentInfo | None:
        return next((item for item in self.attachments if item.sha256 == digest), None)

    def _remember_subtitle_progress(self, packet, *, contiguous: bool) -> None:
        if not self._subtitle_streams:
            return
        if packet.stream.type == "subtitle" and packet.size:
            if self._subtitle_index is None:
                self._subtitle_index = SubtitleIndex()
            self._subtitle_index.remember(packet)
        if (contiguous and self._seek_stream is not None
                and packet.stream.index == self._seek_stream.index):
            stamp = packet.dts if packet.dts is not None else packet.pts
            if stamp is not None and packet.time_base:
                self._index_covered_s = max(self._index_covered_s, float(stamp * packet.time_base))

    def _catch_up_subtitles(self, target_s: float, gen: int) -> bool:
        """Index subtitles overlapping an unseen forward seek; never decode.

        Reads at most ``_SUBTITLE_LOOKBACK_S`` of source before the target, not
        the whole unplayed prefix. The caller holds _lock. Cancellation
        invalidates gen without acquiring that native lock, so each completed
        read can end the old scan promptly.
        """
        if not self._subtitle_streams or self._index_eof or self._index_covered_s > target_s:
            return True
        window_start = max(0.0, target_s - _SUBTITLE_LOOKBACK_S)
        if any(start <= window_start and end > target_s for start, end in self._index_windows):
            return True
        # Extend the contiguous prefix when it already reaches the window, so
        # normal playback bookkeeping stays exact; otherwise index a detached
        # window without claiming the gap before it.
        contiguous = self._index_covered_s >= window_start
        scan_from = max(0.0, self._index_covered_s) if contiguous else window_start
        scanned_s = scan_from
        log.info("indexing subtitles %.2fs..%.2fs for seek", scan_from, target_s)
        self.subtitle_index_progress = (target_s, scan_from)
        try:
            # This epoch has invalidated the previous auxiliary iterator, so
            # reuse its native owner for catchup. A fourth input container
            # would duplicate large embedded font bundles in memory.
            anchor = self._seek_stream
            if anchor is not None and anchor.time_base:
                self._container.seek(
                    int(scan_from / float(anchor.time_base)),
                    stream=anchor, backward=True, any_frame=False,
                )
            else:
                self._container.seek(int(scan_from * av.time_base), backward=True, any_frame=False)
            index_iterator = iter(self._container.demux([
                *([anchor] if anchor is not None else []), *self._subtitle_streams,
            ]))
            while scanned_s <= target_s:
                if gen != self._iter_gen:
                    return False
                try:
                    packet = next(index_iterator)
                except StopIteration:
                    if contiguous:
                        self._index_eof = True
                    scanned_s = float("inf")
                    break
                self._remember_subtitle_progress(packet, contiguous=contiguous)
                if anchor is not None and packet.stream.index == anchor.index:
                    stamp = packet.dts if packet.dts is not None else packet.pts
                    if stamp is not None and packet.time_base:
                        scanned_s = max(scanned_s, float(stamp * packet.time_base))
                self.subtitle_index_progress = (target_s, scanned_s)
            if not contiguous and gen == self._iter_gen:
                self._index_windows.append((window_start, scanned_s))
            return gen == self._iter_gen
        finally:
            self.subtitle_index_progress = None

    def reserve(self) -> int:
        """Claim the next iterator generation without choosing a target yet.

        Claiming invalidates every older iterator, as ``packets()`` does. A
        caller that only learns its target inside cancellable worker code
        claims on its own thread first and passes the generation to
        ``packets()``: a cancelled worker that keeps running then gets an
        already-retired iterator instead of retiring its replacement's.
        """
        with self._generation_lock:
            self._iter_gen = gen = self._iter_gen + 1
        return gen

    def packets(
        self, target_s: float | None = None, *, generation: int | None = None,
    ) -> Iterator[AuxiliaryPacketInfo]:
        """Iterate original auxiliary packets, optionally from ``target_s``.

        A small audio preroll is retained and subtitle packets whose declared
        duration overlaps the target survive. mpv's initial audio sync trims
        samples before the first video PTS; keeping them is safer than starting
        codecs such as Opus/AAC without decoder preroll.

        ``generation`` is one returned by ``reserve()``; without it the call
        claims a new one. An iterator whose generation is no longer current
        yields nothing.
        """
        gen = self.reserve() if generation is None else generation
        return self._packet_iter(gen, target_s)

    def _packet_iter(
        self, gen: int, target_s: float | None,
    ) -> Iterator[AuxiliaryPacketInfo]:
        if not self._streams:
            return
        with self._lock:
            if self._iter_gen != gen:
                return
            replay = None
            if target_s is not None:
                if not self._catch_up_subtitles(target_s, gen):
                    return
                if self._subtitle_index is not None:
                    replay = self._subtitle_index.overlapping(target_s)
                # Always name an indexed anchor: omitting the stream lets
                # libav choose a sparse subtitle index, while naming audio is
                # also slow for Matroska files whose cues index video only.
                anchor = self._seek_stream
                if anchor is not None and anchor.time_base:
                    self._container.seek(
                        max(0, int(target_s / float(anchor.time_base))),
                        stream=anchor,
                        backward=True,
                        any_frame=False,
                    )
                else:
                    self._container.seek(
                        max(0, int(target_s * av.time_base)),
                        backward=True,
                        any_frame=False,
                    )
            # Seeing video timestamps lets normal playback progressively index
            # the source prefix even with sparse subtitles or no audio track.
            iterator = self._container.demux([
                *self._streams,
                *([self._seek_stream] if self._subtitle_streams
                  and self._seek_stream is not None and self._seek_stream.type == "video" else []),
            ])
        replayed = set()
        if replay is not None:
            try:
                while True:
                    with self._lock:
                        if self._iter_gen != gen:
                            return
                        row = replay.fetchone()
                        if row is None:
                            break
                        identity, packet = SubtitleIndex.restore(row, self._container.streams)
                        replayed.add(identity)
                    stamp = packet.dts if packet.dts is not None else packet.pts
                    yield AuxiliaryPacketInfo(packet, packet.stream.index, float(stamp * packet.time_base))
            finally:
                with self._lock:
                    if self._subtitle_index is not None:
                        self._subtitle_index.close_cursor(replay)
        while True:
            with self._lock:
                if self._iter_gen != gen:
                    return
                try:
                    packet = next(iterator)
                except StopIteration:
                    if target_s is None:
                        self._index_eof = True
                    return
                self._remember_subtitle_progress(packet, contiguous=target_s is None)
                if packet.stream.type == "video":
                    continue
                if (packet.stream.type == "subtitle" and replayed
                        and SubtitleIndex.identity(packet) in replayed):
                    continue
            if packet.pts is None and packet.dts is None and packet.size == 0:
                continue
            time_base = packet.time_base or packet.stream.time_base
            stamp = packet.dts if packet.dts is not None else packet.pts
            order_s = float(stamp * time_base) if stamp is not None and time_base else float("inf")
            if target_s is not None and packet.pts is not None and time_base:
                start_s = float(packet.pts * time_base)
                duration_s = float((packet.duration or 0) * time_base)
                end_s = start_s + duration_s
                if packet.stream.type == "audio":
                    if start_s < target_s - _AUDIO_PREROLL_S and end_s <= target_s:
                        continue
                elif start_s < target_s and end_s <= target_s:
                    continue
            stream_index = packet.stream.index
            if packet.stream.codec_context.name == _MP4_TEXT:
                packet = _plain_text(packet)
                if packet is None:
                    continue
            yield AuxiliaryPacketInfo(
                packet=packet,
                stream_index=stream_index,
                order_s=order_s,
            )

    def close(self) -> None:
        with self._generation_lock:
            self._iter_gen += 1
        with self._lock:
            try:
                self._container.close()
            finally:
                if self._subtitle_index is not None:
                    self._subtitle_index.close()
                    self._subtitle_index = None
