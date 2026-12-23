"""Held frames: the model runs once for a drawing that the source repeats."""
from __future__ import annotations

import asyncio
import io
import json
import queue
import sys
from fractions import Fraction
from types import SimpleNamespace

import aiohttp
import av
import numpy as np
import pytest

import relay_server.pipeline as pipeline_module
import upscale_cli.infer_worker as worker_module
from ports import free_port_pair
from relay_client_core import RelayClient, SessionConfig
from relay_server.held_frames import HeldFrames
from relay_server.server import RelayServer, build_arg_parser

SIZE = 64
# Which drawing each frame shows: on twos and threes, one long hold, and one
# that comes back later (a repeat only of the frame right before it counts).
DRAWINGS = [0, 0, 0, 1, 1, 2, 3, 3, 3, 0, 0, 4, 5, 5, 5, 5, 5, 5, 6, 7]
# No constant frame rate gives these.
PTS_MS = [index * 100 + index % 3 * 7 for index in range(len(DRAWINGS))]


def _changes(drawings) -> int:
    return 1 + sum(now != before for now, before in zip(drawings[1:], drawings))


# -- which frames count as repeats -------------------------------------------------


def _picture(fmt: str, edit=None, size=(200, 104)) -> av.VideoFrame:
    """A gradient of 8-bit levels in ``fmt``; ``edit`` changes its luma first."""
    frame = av.VideoFrame(*size, fmt)
    unit = {"yuv420p": 1, "yuv420p10le": 4, "p010le": 256}[fmt]
    for index, plane in enumerate(frame.planes):
        samples = np.frombuffer(plane, np.uint8 if unit == 1 else np.uint16).reshape(plane.height, -1)
        levels = np.add.outer(np.arange(plane.height), np.arange(samples.shape[1])) / 4 + 60
        if index == 0 and edit is not None:
            edit(levels)
        samples[:] = np.rint(levels * unit)
    return frame


def _noise(levels):
    levels += np.random.default_rng(1).choice([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], levels.shape)


def _mouth(levels):
    levels[40:46, 80:92] -= 30


def _spark(levels):
    levels[51, 90] += 40


def _fade(levels):
    levels -= 0.75


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("fmt", ["yuv420p", "yuv420p10le", "p010le"])
@pytest.mark.parametrize("edit,repeat", [
    (None, True), (_noise, True),
    (_mouth, False), (_spark, False), (_fade, False),
    (lambda levels: levels.__setitem__(slice(None), np.roll(levels, 1, 1)), False),  # a pan
], ids=["same", "codec noise", "mouth", "spark", "fade", "pan"])
def test_codec_noise_is_a_repeat_and_small_movements_are_not(fmt, edit, repeat):
    held = HeldFrames(exact=False)
    assert not held.repeats(_picture(fmt))
    assert held.repeats(_picture(fmt, edit)) is repeat
    exact = HeldFrames(exact=True)
    assert not exact.repeats(_picture(fmt))
    assert exact.repeats(_picture(fmt, edit)) is (edit is None)


# Bugs caught: 0, False positives: 0
def test_slow_changes_add_up_against_the_frame_that_was_upscaled():
    # Each step alone is far below the limit.
    held = HeldFrames(exact=False)
    answers = []
    for step in range(9):
        def drift(levels):
            levels[40:48, 80:88] += step * 0.5
        answers.append(held.repeats(_picture("yuv420p10le", drift)))
    assert answers == [False, True, True] * 3


# Bugs caught: 1, False positives: 0
@pytest.mark.parametrize("rows,columns", [
    (slice(97, 100), slice(192, 196)), (slice(97, 100), slice(0, 4)), (slice(0, 3), slice(192, 196)),
], ids=["corner", "bottom", "right"])
def test_a_change_at_the_very_edge_is_seen(rows, columns):
    # Neither side is a multiple of the block's.
    frame, changed = av.VideoFrame(196, 100, "yuv420p"), av.VideoFrame(196, 100, "yuv420p")
    for picture in (frame, changed):
        for plane in picture.planes:
            np.frombuffer(plane, np.uint8)[:] = 100
    luma = changed.planes[0]
    np.frombuffer(luma, np.uint8).reshape(luma.height, -1)[rows, columns] += 8
    held = HeldFrames(exact=False)
    assert not held.repeats(frame)
    assert not held.repeats(changed)


# Bugs caught: 0, False positives: 0
def test_a_faint_change_along_two_edges_counts_for_the_whole_picture():
    # One level, which no block may exceed, in 11% of a plane of 68x68.
    frame, changed = _picture("yuv420p", size=(68, 68)), _picture("yuv420p", size=(68, 68))
    luma = changed.planes[0]
    samples = np.frombuffer(luma, np.uint8).reshape(luma.height, -1)
    samples[64:] += 1
    samples[:64, 64:] += 1
    held = HeldFrames(exact=False)
    assert not held.repeats(frame)
    assert not held.repeats(changed)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("exact", [True, False])
def test_a_change_of_colour_alone_is_seen(exact):
    held = HeldFrames(exact)
    assert not held.repeats(_picture("yuv420p"))
    tinted = _picture("yuv420p")
    np.frombuffer(tinted.planes[2], np.uint8)[:] += 2
    assert not held.repeats(tinted)
    # The same samples, but the chroma ones belong to other places.
    tinted.chroma_location = 1
    assert held.repeats(tinted) is False
    assert held.repeats(tinted)


# Bugs caught: 0, False positives: 0
def test_another_picture_size_or_format_is_never_a_repeat():
    held = HeldFrames(exact=False)
    for frame in (_picture("yuv420p"), _picture("yuv420p10le"), av.VideoFrame(64, 64, "yuv420p10le")):
        assert not held.repeats(frame)


def _upside_down() -> av.VideoFrame:
    """A frame whose rows are stored from the bottom up."""
    graph = av.filter.Graph()
    source = graph.add_buffer(width=64, height=64, format="yuv420p", time_base=Fraction(1, 10))
    flip, sink = graph.add("vflip"), graph.add("buffersink")
    source.link_to(flip)
    flip.link_to(sink)
    graph.configure()
    frame = av.VideoFrame(64, 64, "yuv420p")
    frame.pts = 0
    graph.push(frame)
    return graph.pull()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("fmt", ["rgb24", "gray16be", "gray32le", "gbrpf32le", "monob", "upside down"])
def test_a_layout_that_is_not_compared_is_never_a_repeat(fmt):
    frame = _upside_down() if fmt == "upside down" else av.VideoFrame(64, 64, fmt)
    held = HeldFrames(exact=False)
    assert not held.repeats(frame)
    assert not held.repeats(frame)


# -- through the server --------------------------------------------------------------


class FakeModel:
    """A 2x model with the worker's ring of three output buffers. A buffer
    that was given back is overwritten, as the next inference would."""

    scale_factor = 2
    active_provider = "TensorrtExecutionProvider"

    def __init__(self):
        self.runs = 0
        self._free = queue.Queue()
        for _ in range(3):
            self._free.put(np.empty((2 * SIZE, 2 * SIZE, 3), np.uint8))

    def infer_leased(self, rgb):
        self.runs += 1
        buffer = self._free.get(timeout=10)
        buffer[:] = rgb.repeat(2, 0).repeat(2, 1)
        leased = [buffer]

        def release():
            if leased:
                leased.pop()[:] = 255
                self._free.put(buffer)
        return buffer, release

    def cancel_leases(self):
        pass

    def close(self):
        pass


def _write_source(path, noisy: bool) -> None:
    rng = np.random.default_rng(3)
    pictures = [rng.integers(40, 200, (SIZE // 8, SIZE // 8), np.uint8).repeat(8, 0).repeat(8, 1)
                for _ in range(max(DRAWINGS) + 1)]
    with av.open(str(path), "w") as out:
        stream = out.add_stream("ffv1", rate=10, options={"g": "250"})  # one keyframe
        stream.width = stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for index, (drawing, pts) in enumerate(zip(DRAWINGS, PTS_MS)):
            frame = av.VideoFrame(SIZE, SIZE, "yuv420p")
            for plane in frame.planes:
                np.frombuffer(plane, np.uint8)[:] = 128
            luma = np.frombuffer(frame.planes[0], np.uint8).reshape(SIZE, -1)
            luma[:, :SIZE] = pictures[drawing]
            if noisy:
                luma[index, index] += 1
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))


@pytest.fixture
def play(tmp_path, monkeypatch):
    """Play the source from a server and return, per epoch, its decoded frames
    and the model's runs, and the held_frames of the last GET /status."""
    model = FakeModel()
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider"]))
    monkeypatch.setattr(worker_module, "SubprocessUpscaler", lambda *_a, **_k: model)
    models = tmp_path / "models"
    models.mkdir()
    (models / "2x_fake.onnx").touch()
    (models / "2x_fake.json").write_text(json.dumps({"scale_factor": 2}))

    async def epoch_frames(client, epoch):
        payload = b""
        while True:
            packet = await asyncio.wait_for(client.downlink_queue().get(), 20)
            assert packet is not None, client.source_error
            if packet.epoch != epoch:
                continue
            if packet.eos:
                break
            payload += bytes(packet.payload)
        with av.open(io.BytesIO(payload)) as downlink:
            return [(frame.pts, frame.to_ndarray(format="gray")) for frame in downlink.decode(video=0)]

    async def run(seek_to, noisy, tier, server_options):
        _write_source(tmp_path / "source.mkv", noisy)
        server = RelayServer(str(models), free_port_pair(), library_root=tmp_path, **server_options)
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            await client.connect()
            await client.open_session(SessionConfig(
                path="source.mkv", source="server_file", model="2x_fake",
                quality_tier=tier, display_w=2 * SIZE, display_h=2 * SIZE))
            await client.attach_media()
            await client.play()
            epochs = [(await epoch_frames(client, 0), model.runs)]
            if seek_to is not None:
                await client.seek(target_pts=seek_to)
                epochs.append((await epoch_frames(client, 1), model.runs - epochs[0][1]))
            async with aiohttp.ClientSession() as http:
                async with http.get(f"{client.base_url}/status") as response:
                    status = await response.json()
            return epochs, status["sessions"][0]["pipeline"]["held_frames"]
        finally:
            await client.teardown()
            await server.stop()

    return lambda seek_to=None, noisy=False, tier="lossless-ffv1", **options: asyncio.run(
        run(seek_to, noisy, tier, options))


# Bugs caught: 0, False positives: 0
def test_a_held_drawing_is_upscaled_once_and_every_frame_keeps_its_time(play):
    [(frames, runs)], status = play(reuse_held_frames=True)
    assert runs == _changes(DRAWINGS)
    assert [pts for pts, _picture in frames] == PTS_MS
    reused = len(DRAWINGS) - runs
    assert status == {"reused": reused, "rate": round(reused / len(DRAWINGS), 3)}
    # Every frame shows its own drawing, not what the buffer held by then.
    shown = {}
    for drawing, (_pts, picture) in zip(DRAWINGS, frames):
        assert np.array_equal(shown.setdefault(drawing, picture), picture)
    assert len({picture.tobytes() for picture in shown.values()}) == len(shown)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("target", [
    # In the middle of the long hold: the frames of that drawing before the
    # target are decoded and thrown away, so there is no picture to reuse.
    15,
    # The drawing that was upscaled last before the seek.
    len(DRAWINGS) - 1,
])
def test_a_seek_into_a_held_drawing_upscales_it_again(play, target):
    [_first, (frames, runs)], _status = play(seek_to=PTS_MS[target], reuse_held_frames=True)
    assert [pts for pts, _picture in frames] == PTS_MS[target:]
    assert runs == _changes(DRAWINGS[target:])


# Bugs caught: 0, False positives: 0
def test_the_model_runs_for_every_frame_unless_asked_not_to(play):
    [(frames, runs)], status = play()
    assert runs == len(frames) == len(DRAWINGS)
    assert status is None
    assert build_arg_parser().parse_args([]).reuse_held_frames is False


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("tier,expected_runs", [
    ("lossless-ffv1", len(DRAWINGS)), ("hevc-qp6", _changes(DRAWINGS)),
])
def test_a_lossless_tier_reuses_only_identical_frames(play, monkeypatch, tier, expected_runs):
    # The other tier would need a GPU encoder.
    monkeypatch.setattr(pipeline_module, "select_encoder", lambda *_a, **_k: ("ffv1", "yuv420p", {}))
    [(frames, runs)], _status = play(noisy=True, tier=tier, reuse_held_frames=True)
    assert [pts for pts, _picture in frames] == PTS_MS
    assert runs == expected_runs
