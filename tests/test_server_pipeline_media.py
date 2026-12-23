"""Real decode -> encode -> mux runs of the server pipeline on generated media.

Each test writes a small source file, feeds its packets through a CPU
passthrough Pipeline exactly as the session does, and decodes the downlink
Matroska stream it produced.
"""

from __future__ import annotations

import base64
import io
import logging
import queue
import threading
import time
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from relay_media import VideoTrack
from relay_protocol import FLAG_EOS, MediaPacket
from relay_server.pipeline import Pipeline, VideoConfig
from relay_server.session import Session


def _config(video: dict) -> VideoConfig:
    """Build the VideoConfig the session builds from open_session.video."""
    return VideoConfig(
        codec=video["codec"],
        extradata=base64.b64decode(video["extradata_b64"]) if video.get("extradata_b64") else None,
        width=video["width"],
        height=video["height"],
        time_base=Fraction(*video["time_base"]),
        avg_rate=Fraction(*video["avg_rate"]) if video.get("avg_rate") else None,
    )


def run_passthrough(source, display, tier="lossless-ffv1", **pipeline_kwargs) -> bytes:
    """Relay one epoch of ``source`` and return the downlink container bytes."""
    downlink, errors, _pipeline = relay_epoch(source, display, tier, **pipeline_kwargs)
    assert errors == []
    return downlink


def relay_epoch(
    source, display, tier="lossless-ffv1", *, payload=lambda index, data: data, eos=True,
    codec=None, **pipeline_kwargs,
) -> tuple[bytes, list[str], Pipeline]:
    """Relay one epoch until its EOS or a fatal error: the downlink bytes, the
    errors reported to the client and the closed pipeline. ``payload`` may
    replace a source packet's bytes; without ``eos`` the source never ends.
    ``codec`` stands in for the name this client's demuxer gives."""
    track = VideoTrack(str(source))
    emitted: list[MediaPacket] = []
    errors: list[str] = []
    done = threading.Event()

    def emit(packet: MediaPacket) -> None:
        emitted.append(packet)
        if packet.eos:
            done.set()

    def on_error(message: str) -> None:
        errors.append(message)
        done.set()

    video = track.open_session_video_dict()
    pipeline = Pipeline(
        _config({**video, "codec": codec or video["codec"]}), None, tier, display,
        emit, on_error, ep="cpu", **pipeline_kwargs,
    )
    try:
        for index, info in enumerate(track.packets()):
            packet = track.media_packet(info, 0)
            packet.payload = payload(index, bytes(packet.payload))
            pipeline.feed(packet)
        if eos:
            pipeline.feed(MediaPacket(payload=b"", flags=FLAG_EOS, epoch=0))
        assert done.wait(30), "pipeline produced no EOS"
    finally:
        pipeline.close()
        track.close()
    return b"".join(packet.payload for packet in emitted), errors, pipeline


def test_ffv1_source_decodes_with_container_dimensions(tmp_path):
    # FFV1 carries no frame dimensions in its bitstream; the decoder needs the
    # container's width/height, which reach the server as open_session fields.
    source = tmp_path / "ffv1.mkv"
    expected = []
    with av.open(str(source), "w") as output:
        stream = output.add_stream("ffv1", rate=24)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for position in range(12):
            frame = av.VideoFrame(32, 32, "yuv420p")
            for index, plane in enumerate(frame.planes):
                plane.update(bytes([16 + position * 8 + index]) * plane.buffer_size)
            frame.pts, frame.time_base = position, Fraction(1, 24)
            expected.append(frame.to_ndarray().copy())
            output.mux(stream.encode(frame))
        output.mux(stream.encode(None))

    downlink = run_passthrough(source, (32, 32))

    with av.open(io.BytesIO(downlink)) as relayed:
        actual = [frame.to_ndarray() for frame in relayed.decode(video=0)]
    assert len(actual) == len(expected)
    assert all(np.array_equal(a, b) for a, b in zip(actual, expected))


# Millisecond timestamps that no constant frame rate grid reproduces.
_VFR_PTS_MS = [0, 33, 83, 117, 167, 200, 250, 283, 333, 367, 417, 450]


def _write_vfr_h264(path) -> None:
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=24, options={"bf": "0", "tune": "zerolatency"})
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for index, pts in enumerate(_VFR_PTS_MS):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), index * 20, np.uint8), format="rgb24",
            )
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            output.mux(stream.encode(frame))
        output.mux(stream.encode(None))


def _video_pts_seconds(source) -> list[float]:
    with av.open(source) as container:
        stream = container.streams.video[0]
        return sorted(
            round(float(packet.pts * stream.time_base), 3)
            for packet in container.demux(stream) if packet.pts is not None
        )


def test_variable_frame_rate_timestamps_survive_the_relay(tmp_path):
    source = tmp_path / "vfr.mkv"
    _write_vfr_h264(source)
    expected = [pts / 1000 for pts in _VFR_PTS_MS]
    assert _video_pts_seconds(str(source)) == expected

    downlink = run_passthrough(source, (32, 32))

    assert _video_pts_seconds(io.BytesIO(downlink)) == expected


_GOP = 24


def _write_gop_clip(path, encoder: str, frames: int = 3 * _GOP) -> list[float]:
    """A clip with B-frames and a keyframe every ``_GOP`` frames; its frame times."""
    options = {"bf": "2"}
    if encoder == "libx265":
        options = {"x265-params": f"bframes=2:keyint={_GOP}:min-keyint={_GOP}:scenecut=0:log-level=none"}
    elif encoder == "libsvtav1":
        options = {"preset": "12"}
    picture = np.random.default_rng(1).integers(0, 255, (64 + frames, 64, 3), np.uint8)
    with av.open(str(path), "w") as output:
        stream = output.add_stream(encoder, rate=24, options=options)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = _GOP
        for index in range(frames):
            frame = av.VideoFrame.from_ndarray(picture[index:index + 64].copy(), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 24)
            output.mux(stream.encode(frame))
        output.mux(stream.encode(None))
    times = _video_pts_seconds(str(path))
    assert len(times) == frames
    return times


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("codec", ["av1", "libdav1d"])
def test_av1_decodes_in_software_under_every_name_clients_send(tmp_path, monkeypatch, codec):
    # Android names the format; a client that demuxes with FFmpeg sends the
    # name of its decoder. FFmpeg's own "av1" decoder needs a GPU.
    if "libsvtav1" not in av.codecs_available:
        pytest.skip("this PyAV has no AV1 encoder")
    monkeypatch.delenv("RELAY_NVDEC", raising=False)
    source = tmp_path / "source.mkv"
    expected = _write_gop_clip(source, "libsvtav1")

    downlink, errors, pipeline = relay_epoch(source, (64, 64), codec=codec)

    assert errors == []
    assert _video_pts_seconds(io.BytesIO(downlink)) == expected
    assert pipeline.stats.packets_dropped == 0


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("encoder", ["libx264", "libx265"])
def test_one_damaged_source_packet_costs_only_nearby_frames(tmp_path, monkeypatch, caplog, encoder):
    monkeypatch.delenv("RELAY_NVDEC", raising=False)
    source = tmp_path / "damaged.mkv"
    expected = _write_gop_clip(source, encoder)
    damaged = _GOP + 6  # inside the middle GOP

    with caplog.at_level(logging.INFO, logger="relay.pipeline"):
        downlink, errors, pipeline = relay_epoch(
            source, (64, 64),
            payload=lambda index, data: bytes(len(data)) if index == damaged else data,
        )

    assert errors == []
    actual = _video_pts_seconds(io.BytesIO(downlink))
    assert set(actual) < set(expected)  # some frames lost, none retimed
    assert len(actual) == len(set(actual))
    # The GOPs on either side are complete.
    assert set(expected[:_GOP] + expected[2 * _GOP:]) <= set(actual)
    status = Session._pipeline_status(SimpleNamespace(down_q=queue.Queue()), pipeline)
    assert status["packets_dropped"] == 1  # GET /status
    assert "dropped a damaged" in caplog.text
    assert "NVDEC" not in caplog.text


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("ends", [True, False])
def test_source_with_only_damaged_packets_fails_with_a_clear_error(tmp_path, monkeypatch, ends):
    # A short source is refused at its end, a long one after a run of packets.
    source = tmp_path / "undecodable.mkv"
    packets = len(_write_gop_clip(source, "libx264"))
    if not ends:
        monkeypatch.setattr("relay_server.pipeline.MAX_REFUSED_PACKETS", packets)

    _downlink, errors, pipeline = relay_epoch(
        source, (64, 64), payload=lambda _index, data: bytes(len(data)), eos=ends,
    )

    assert len(errors) == 1
    assert "the source video cannot be decoded" in errors[0] and "h264" in errors[0]
    assert pipeline.stats.packets_dropped == packets


class FaultyDecoder:
    """A software decoder that ``fault(decoder, packet)`` can make fail; the
    packet is None when it is drained."""

    def __init__(self, decoder, fault):
        self._decoder, self._fault = decoder, fault
        self.jammed = False

    def decode(self, packet):
        self._fault(self, packet)
        return self._decoder.decode(packet)


def _install_fault(monkeypatch, fault) -> None:
    monkeypatch.delenv("RELAY_NVDEC", raising=False)
    open_decoder = Pipeline._open_decoder
    monkeypatch.setattr(
        Pipeline, "_open_decoder", lambda self: FaultyDecoder(open_decoder(self), fault),
    )


# Bugs caught: 0, False positives: 0
def test_a_decoder_jammed_by_a_damaged_packet_recovers(tmp_path, monkeypatch):
    # FFmpeg's VP9 decoder did this: after some damaged packets it answered
    # every later one, healthy or not, with EAGAIN or EINVAL.
    source = tmp_path / "source.mkv"
    expected = _write_gop_clip(source, "libx264")
    damaged_ms = round(expected[_GOP + 6] * 1000)

    def fault(decoder, packet):
        if packet is not None and round(float(packet.pts * packet.time_base) * 1000) == damaged_ms:
            decoder.jammed = True
        if decoder.jammed:
            raise av.error.BlockingIOError(11, "Resource temporarily unavailable")

    _install_fault(monkeypatch, fault)
    downlink, errors, _pipeline = relay_epoch(source, (64, 64))

    assert errors == []
    actual = _video_pts_seconds(io.BytesIO(downlink))
    assert set(expected[:_GOP] + expected[2 * _GOP:]) <= set(actual) <= set(expected)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("decoded", [True, False])
def test_a_decoder_that_fails_at_the_end_of_the_source(tmp_path, monkeypatch, decoded):
    # The end only loses the frames still in the decoder, unless there never
    # was one: that must not look like a video that played to its end.
    source = tmp_path / "source.mkv"
    expected = _write_gop_clip(source, "libx264", frames=_GOP)

    def fault(_decoder, packet):
        if packet is None:
            raise av.error.InvalidDataError(1094995529, "Invalid data")

    _install_fault(monkeypatch, fault)
    if not decoded:
        monkeypatch.setattr(FaultyDecoder, "decode", lambda self, packet: (
            [] if packet is not None else fault(self, None)))
    downlink, errors, pipeline = relay_epoch(source, (64, 64))

    assert pipeline.stats.packets_dropped == 0
    if decoded:
        assert errors == []
        actual = _video_pts_seconds(io.BytesIO(downlink))
        assert actual and set(actual) <= set(expected)
    else:
        assert len(errors) == 1 and "the source video cannot be decoded" in errors[0]


# Bugs caught: 0, False positives: 0
def test_nvdec_failure_retries_the_packet_in_software(tmp_path, monkeypatch, caplog):
    source = tmp_path / "source.mkv"
    expected = _write_gop_clip(source, "libx264", frames=_GOP)
    open_software = Pipeline._open_decoder

    class FailingNvdec:
        def decode(self, _packet):
            raise av.error.ExternalError(-542398533, "NVDEC went away")

    def open_decoder(self):
        if self._hw_decode_failed:
            return open_software(self)
        self._decoder_is_hw = True
        return FailingNvdec()

    monkeypatch.setattr(Pipeline, "_open_decoder", open_decoder)
    with caplog.at_level(logging.INFO, logger="relay.pipeline"):
        downlink, errors, pipeline = relay_epoch(source, (64, 64))

    assert errors == []
    assert _video_pts_seconds(io.BytesIO(downlink)) == expected
    assert pipeline.stats.packets_dropped == 0
    assert "NVDEC decode failed" in caplog.text


def test_variable_frame_rate_timestamps_survive_offline_encoding(tmp_path):
    from upscale_cli.stages import FrameSink, FrameSource

    source = tmp_path / "vfr.mkv"
    _write_vfr_h264(source)
    output = tmp_path / "out.mkv"
    with FrameSource(str(source), hwaccel="none") as frames, FrameSink(
        str(output), frames.time_base, frames.average_rate, codec="ffv1", options={},
    ) as sink:
        for frame in frames:
            sink.write(frame)

    expected = [pts / 1000 for pts in _VFR_PTS_MS]
    assert sink.pts_written == expected
    assert _video_pts_seconds(str(output)) == expected


def _wait_until_stable(read, timeout=5.0):
    deadline = time.monotonic() + timeout
    last = read()
    while time.monotonic() < deadline:
        time.sleep(0.2)
        current = read()
        if current == last:
            return current
        last = current
    return last


def test_muxed_audio_after_the_last_video_frame_streams_before_eos(tmp_path):
    from relay_media import AuxiliaryTrack
    from relay_protocol import FLAG_DISCONTINUITY, FLAG_KEYFRAME, NO_TS

    source = tmp_path / "audio-tail.mkv"
    with av.open(str(source), "w") as output:
        video = output.add_stream("libx264", rate=24, options={"bf": "0", "tune": "zerolatency"})
        video.width = video.height = 32
        video.pix_fmt = "yuv420p"
        audio = output.add_stream("pcm_s16le", rate=48000)
        audio.layout = "stereo"
        for index in range(12):  # 0.5 s of video
            frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 24)
            output.mux(video.encode(frame))
        output.mux(video.encode(None))
        for index in range(120):  # 5.12 s of audio
            frame = av.AudioFrame.from_ndarray(
                np.zeros((1, 4096), np.int16), format="s16", layout="stereo",
            )
            frame.sample_rate = 48000
            frame.pts, frame.time_base = index * 2048, Fraction(1, 48000)
            output.mux(audio.encode(frame))
        output.mux(audio.encode(None))

    track = VideoTrack(str(source))
    auxiliary = AuxiliaryTrack(str(source))
    emitted: list[MediaPacket] = []
    done = threading.Event()

    def emit(packet):
        emitted.append(packet)
        if packet.eos:
            done.set()

    pipeline = Pipeline(
        _config(track.open_session_video_dict()), None, "lossless-ffv1", (32, 32),
        emit, lambda message: pytest.fail(message), ep="cpu", aux_source_path=str(source),
    )
    try:
        merged = sorted(
            [(float((i.dts if i.dts != NO_TS else i.pts) * track.time_base), 0, i)
             for i in track.packets()]
            + [(i.order_s, 1, i) for i in auxiliary.packets()],
            key=lambda item: (item[0], item[1]),
        )
        for _stamp, kind, info in merged:
            if kind == 0:
                pipeline.feed(track.media_packet(info, 0))
            else:
                pipeline.feed_aux(info, 0)
        tail = _wait_until_stable(lambda: sum(len(p.payload) for p in emitted))
        first_video_chunk = emitted[0]
        undrained = sum(len(chunk) for chunk in pipeline._sink_buf._chunks)
        pipeline.feed(MediaPacket(payload=b"", flags=FLAG_EOS, epoch=0))
        assert done.wait(10)
    finally:
        pipeline.close()
        auxiliary.close()
        track.close()

    total = sum(len(p.payload) for p in emitted)
    # The audio after the last frame streamed out under backpressure instead
    # of waiting in the mux buffer for end of stream.
    assert undrained < 64 * 1024
    assert tail > 0.9 * total
    # The epoch still opens on the first video chunk, which alone is marked.
    assert first_video_chunk.flags == FLAG_DISCONTINUITY | FLAG_KEYFRAME
    assert first_video_chunk.pts == 0
    assert sum(bool(p.flags & FLAG_DISCONTINUITY) for p in emitted) == 1
    # Audio-only chunks name no video frame.
    assert any(p.pts == NO_TS and not p.eos for p in emitted)
    with av.open(io.BytesIO(b"".join(p.payload for p in emitted))) as relayed:
        assert sum(f.samples for f in relayed.decode(audio=0)) == 120 * 2048
