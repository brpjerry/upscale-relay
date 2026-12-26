"""Upscaled downloads (PROTOCOL §8): renders into a file that clients fetch while it grows."""
from __future__ import annotations

import asyncio
import errno
import io
import secrets
import sys
import threading
from fractions import Fraction
from pathlib import Path

import aiohttp
import av
import numpy as np
import pytest

from ports import free_port_pair
from test_display_mapping import _FakeMapper, _hdr10plus_file, _ReaderFailsProcess
from relay_media import AuxiliaryTrack
from relay_server import downloads as downloads_module
from relay_server.downloads import default_downloads_dir
from relay_server.library import LibraryPathError
from relay_server.pipeline import FILE_KEYFRAME_INTERVAL_S, GrowingFile, Pipeline, PipelineCloseError
from relay_server.server import RelayServer
from upscale_cli import encode as encode_module
from upscale_cli.sample import make_hdr_sample

SETTINGS = {"model": "passthrough", "quality_tier": "lossless-ffv1", "display": {"w": 320, "h": 180}}
FPS = 24
SECONDS = 12
# Larger than what a relay stream carries (MAX_MUXED_ATTACHMENT_BYTES).
FONT = secrets.token_bytes(5 * 1024 * 1024)
CHAPTERS = [("Intro", 0, 4000), ("Part A", 4000, 12000)]


def _pgs(display_s: float) -> bytes:
    """A PGS display set that clears the screen."""
    def segment(kind: int, payload: bytes) -> bytes:
        return (b"PG" + round(display_s * 90000).to_bytes(4, "big") + bytes(4) + bytes([kind])
                + len(payload).to_bytes(2, "big") + payload)

    return segment(0x16, bytes.fromhex("0140004010000080000000")) + segment(0x80, b"")


def _make_film(path: Path, bitmap_subtitles: bool = True) -> None:
    """H.264 with B-frames, AAC, text and bitmap subtitles, a font and chapters."""
    texts = av.open(io.BytesIO(
        b"1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:09,000 --> 00:00:10,000\nBye\n"),
        format="srt")
    bitmaps = av.open(io.BytesIO(_pgs(2) + _pgs(7)), format="sup")
    with av.open(str(path), "w", format="matroska") as out:
        out.metadata["title"] = "A film"
        out.set_chapters([
            {"id": index, "start": start, "end": end, "time_base": Fraction(1, 1000),
             "metadata": {"title": title}}
            for index, (title, start, end) in enumerate(CHAPTERS, 1)
        ])
        video = out.add_stream("libx264", rate=FPS, options={"preset": "ultrafast", "bf": "2"})
        video.width, video.height, video.pix_fmt = 320, 180, "yuv420p"
        video.metadata.update({"language": "jpn", "title": "Main", "BPS": "1234"})
        audio = out.add_stream("aac", rate=48000)
        audio.layout = "mono"
        audio.metadata.update({"language": "jpn", "title": "Stereo"})
        text = out.add_stream_from_template(texts.streams[0])
        text.metadata["language"] = "eng"
        text.disposition = av.stream.Disposition.default | av.stream.Disposition.forced
        sources = [(texts, text)]
        if bitmap_subtitles:
            bitmap = out.add_stream_from_template(bitmaps.streams[0])
            bitmap.metadata["language"] = "ger"
            sources.append((bitmaps, bitmap))
        out.add_attachment("Big Font.ttf", "font/ttf", FONT)
        subtitles = [(packet, target) for source, target in sources
                     for packet in source.demux() if packet.size]
        subtitles.sort(key=lambda item: item[0].pts * item[0].time_base)
        samples = 0
        # Noise, so that a file has a size worth fetching in parts.
        noise = np.random.default_rng(1).integers(0, 255, (180, 320, 3), dtype=np.uint8)
        for index in range(FPS * SECONDS):
            frame = av.VideoFrame.from_ndarray(
                np.roll(noise, index, axis=0), format="rgb24",
            ).reformat(format="yuv420p")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            out.mux(video.encode(frame))
            while samples < (index + 1) * 48000 // FPS:
                tone = np.full((1, 1024), (samples // 1024 % 9) / 50, dtype=np.float32)
                sound = av.AudioFrame.from_ndarray(tone, format="fltp", layout="mono")
                sound.sample_rate, sound.pts, sound.time_base = 48000, samples, Fraction(1, 48000)
                out.mux(audio.encode(sound))
                samples += 1024
            while subtitles and subtitles[0][0].pts * subtitles[0][0].time_base <= index / FPS:
                packet, target = subtitles.pop(0)
                packet.stream = target
                out.mux(packet)
        out.mux(video.encode(None))
        out.mux(audio.encode(None))


@pytest.fixture(scope="module")
def film(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("film") / "film.mkv"
    _make_film(path)
    return path


@pytest.fixture
def library(tmp_path, film) -> Path:
    folder = tmp_path / "library" / "Shows"
    folder.mkdir(parents=True)
    for name in ("One.mkv", "Two.mkv"):
        (folder / name).hardlink_to(film)
    return tmp_path / "library"


class Gate:
    """Holds renders once they have written this much, so that a test meets
    them half done however fast the machine is."""

    def __init__(self, monkeypatch, at: int):
        self.opened = threading.Event()
        write = GrowingFile.write

        def gated(file, data):
            if file.size > at:
                assert self.opened.wait(60)
            return write(file, data)

        monkeypatch.setattr(GrowingFile, "write", gated)


class Client:
    """What docs/PROTOCOL.md §8 tells a client to do."""

    def __init__(self, server: RelayServer, http: aiohttp.ClientSession):
        self.server, self.http = server, http

    async def post(self, path: str = "Shows/One.mkv", expect: int = 201, **fields) -> dict:
        async with self.http.post("/downloads", json={"path": path, **SETTINGS, **fields}) as answer:
            body = await answer.json()
            assert answer.status == expect, body
            return body

    async def job(self, job_id: str, expect: int = 200) -> dict:
        async with self.http.get(f"/downloads/{job_id}") as answer:
            assert answer.status == expect
            return await answer.json()

    async def delete(self, job_id: str) -> None:
        async with self.http.delete(f"/downloads/{job_id}") as answer:
            assert answer.status == 204

    async def bytes(self, job_id: str, range_: str | None = None) -> tuple[int, str | None, bytes]:
        headers = {"Range": f"bytes={range_}"} if range_ is not None else {}
        async with self.http.get(f"/downloads/{job_id}/file", headers=headers) as answer:
            return answer.status, answer.headers.get("Content-Range"), await answer.read()

    async def until(self, job_id: str, condition) -> dict:
        async with asyncio.timeout(60):
            while not condition(job := await self.job(job_id)):
                await asyncio.sleep(0.02)
            return job

    async def ends(self, job_id: str) -> dict:
        return await self.until(job_id, lambda job: job["state"] in ("ready", "failed"))

    def files(self) -> list[str]:
        return sorted(path.name for path in self.server.downloads.directory.iterdir())

    async def no_files(self) -> None:
        async with asyncio.timeout(10):
            while self.files():
                await asyncio.sleep(0.02)


def serve(tmp_path, library, scenario, **options) -> None:
    async def run():
        server = RelayServer(
            str(tmp_path / "models"), free_port_pair(), library_root=library,
            downloads_dir=tmp_path / "cache", **options)
        await server.start()
        try:
            async with aiohttp.ClientSession(f"http://127.0.0.1:{server.port}") as http:
                await scenario(Client(server, http))
        finally:
            await server.stop()

    asyncio.run(run())


def _tracks(path: Path) -> dict[int, tuple]:
    """Every track but the video: what it says about itself, and its packets."""
    with av.open(str(path)) as container:
        tracks = {
            stream.index: (
                stream.codec_context.name, stream.metadata.get("language"),
                stream.metadata.get("title"), stream.disposition, [])
            for stream in container.streams if stream.type in ("audio", "subtitle")
        }
        for packet in container.demux([container.streams[index] for index in tracks]):
            if packet.size:
                tracks[packet.stream.index][-1].append(
                    (round(packet.pts * packet.time_base * 1000), bytes(packet)))
    return tracks


def _video_pts(path: Path) -> list[int]:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return sorted(round(packet.pts * stream.time_base * 1000)
                      for packet in container.demux(stream) if packet.pts is not None)


# Bugs caught: 0, False positives: 0
def test_a_client_that_fetches_during_the_render_gets_the_whole_film(
        tmp_path, library, film, monkeypatch):
    gate = Gate(monkeypatch, at=len(FONT) + 2_000_000)
    fetched = tmp_path / "fetched.mkv"

    async def scenario(client):
        job = await client.post()
        assert job["state"] in ("queued", "rendering")
        assert job["file_name"] == "One.mkv"
        early = await client.until(job["id"], lambda job: job["available"] > len(FONT))
        assert early["state"] == "rendering"
        assert early["size"] is None and early["head_size"] is None
        assert (early["width"], early["height"], early["bit_depth"]) == (320, 180, 8)
        assert (await client.bytes(job["id"]))[0] == 409  # no whole file yet
        end = early["available"]
        assert (await client.bytes(job["id"], f"{end + 10 ** 9}-"))[0] == 416
        assert (await client.bytes(job["id"], "-10"))[0] == 416  # no end yet
        assert (await client.bytes(job["id"], "9-5"))[0] == 400
        status, content_range, data = await client.bytes(job["id"], "0-99")
        assert (status, content_range, len(data)) == (206, "bytes 0-99/*", 100)

        # A connection that breaks: what was saved of it is where the next goes on.
        async with client.http.get(
                f"/downloads/{job['id']}/file", headers={"Range": "bytes=0-"}) as answer:
            fetched.write_bytes(await answer.content.readexactly(1_234_567))
            answer.close()

        # Append what is there after each poll, then the head once more.
        with open(fetched, "ab") as file:
            while True:
                have, job = file.tell(), await client.job(job["id"])
                if job["available"] > have:
                    status, content_range, data = await client.bytes(
                        job["id"], f"{have}-{job['available'] - 1}")
                    assert status == 206
                    file.write(data)
                gate.opened.set()
                if job["state"] == "ready" and file.tell() == job["size"]:
                    break
                assert job["state"] != "failed", job
            assert end < job["size"]
            status, content_range, data = await client.bytes(
                job["id"], f"0-{job['head_size'] - 1}")
            assert content_range == f"bytes 0-{job['head_size'] - 1}/{job['size']}"
        with open(fetched, "r+b") as file:
            file.write(data)
        served = client.server.downloads.directory / f"{job['id']}.mkv"
        assert fetched.read_bytes() == served.read_bytes() == (await client.bytes(job["id"]))[2]
        assert (await client.bytes(job["id"], "-10")) == (
            206, f"bytes {job['size'] - 10}-{job['size'] - 1}/{job['size']}",
            served.read_bytes()[-10:])
        # Only what comes before the video is worth fetching twice.
        assert job["head_size"] < len(FONT) + 100_000
        await client.delete(job["id"])
        await client.job(job["id"], expect=404)
        await client.no_files()

    serve(tmp_path, library, scenario)
    assert _video_pts(fetched) == _video_pts(film)
    assert _tracks(fetched) == _tracks(film)
    with av.open(str(fetched)) as container:
        assert container.duration / av.time_base == pytest.approx(SECONDS, abs=0.1)
        assert container.metadata["title"] == "A film"
        assert [(chapter["metadata"]["title"], chapter["start"] * chapter["time_base"],
                 chapter["end"] * chapter["time_base"]) for chapter in container.chapters()] == [
            (title, start / 1000, end / 1000) for title, start, end in CHAPTERS]
        assert [(font.name, bytes(font.data)) for font in container.streams.attachments] == [
            ("Big Font.ttf", FONT)]
        video = container.streams.video[0]
        assert (video.metadata["language"], video.metadata["title"]) == ("jpn", "Main")
        assert "BPS" not in video.metadata  # it described the source
        # The index: a seek lands on a keyframe close before the target.
        container.seek(round(9.5 / video.time_base), stream=video)
        landed = next(packet for packet in container.demux(video))
        assert landed.is_keyframe
        assert 9.5 - FILE_KEYFRAME_INTERVAL_S <= landed.pts * video.time_base <= 9.5


# Bugs caught: 0, False positives: 0
def test_deleting_a_render_ends_it_and_the_next_one_goes_on(tmp_path, library, monkeypatch):
    gate = Gate(monkeypatch, at=1_000_000)

    async def scenario(client):
        first = await client.post()
        second = await client.post("Shows/Two.mkv")
        await client.until(first["id"], lambda job: job["available"] > 1_000_000)
        waiting = await client.job(second["id"])
        assert (waiting["state"], waiting["available"], waiting["progress"]) == ("queued", 0, None)
        await client.delete(first["id"])
        await client.job(first["id"], expect=404)
        assert (await client.bytes(first["id"], "0-"))[0] == 404
        gate.opened.set()
        assert (await client.ends(second["id"]))["state"] == "ready"
        assert client.files() == [f"{second['id']}.mkv"]
        assert client.server.native_teardown_error is None
        await client.delete(first["id"])  # again, by a client that missed the answer

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("moment", ["video", "trailer"])
def test_a_full_disk_fails_the_download_and_nothing_else(tmp_path, library, monkeypatch, moment):
    write, full = GrowingFile.write, [True]

    def limited(file, data):
        rewrites = file.tell() < file.size
        if full[0] and (rewrites if moment == "trailer" else file.size > 1_000_000):
            real, file._file = file._file, _FullDisk(file._file)
            try:
                return write(file, data)
            finally:
                file._file = real
        return write(file, data)

    monkeypatch.setattr(GrowingFile, "write", limited)

    async def scenario(client):
        failed = await client.ends((await client.post())["id"])
        assert failed["state"] == "failed"
        assert "No space left on device" in failed["error"]
        assert failed["available"] == 0
        await client.no_files()
        full[0] = False
        assert client.server.native_teardown_error is None  # no restart needed
        assert (await client.ends((await client.post())["id"]))["state"] == "ready"

    serve(tmp_path, library, scenario)


class _FullDisk:
    def __init__(self, file):
        self._file = file

    def write(self, _data):
        raise OSError(errno.ENOSPC, "No space left on device")

    def __getattr__(self, name):
        return getattr(self._file, name)


# Bugs caught: 0, False positives: 0
def test_a_render_waits_for_room_that_a_finished_file_takes(tmp_path, library, monkeypatch):
    monkeypatch.setattr(downloads_module, "_SPACE_CHECK_S", 0.02)

    async def scenario(client):
        first = await client.ends((await client.post())["id"])
        monkeypatch.setattr(downloads_module, "MIN_FREE_BYTES", 2 ** 62)
        second = await client.post("Shows/Two.mkv")
        waiting = await client.until(second["id"], lambda job: "disk space" in (job["message"] or ""))
        assert waiting["state"] == "rendering"
        assert waiting["width"] is None  # it holds nothing of the GPU meanwhile
        # Fetched. The room it makes shows a while later.
        await client.delete(first["id"])
        await asyncio.sleep(0.2)
        assert (await client.job(second["id"]))["state"] == "rendering"
        monkeypatch.setattr(downloads_module, "MIN_FREE_BYTES", 0)
        assert (await client.ends(second["id"]))["state"] == "ready"
        # With nothing left to fetch there is nothing to wait for.
        await client.delete(second["id"])
        monkeypatch.setattr(downloads_module, "MIN_FREE_BYTES", 2 ** 62)
        monkeypatch.setattr(downloads_module, "_SPACE_GRACE_S", 0.1)
        assert "disk is full" in (await client.ends((await client.post())["id"]))["error"]

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("moment", ["open", "frame"])
def test_an_encoder_that_fails_fails_the_download(tmp_path, library, monkeypatch, moment):
    if moment == "open":
        monkeypatch.setitem(encode_module.TIERS, "hevc-qp4", [("no-such-encoder", "yuv420p", {})])
    else:
        def broken(_pipeline, _item):
            raise RuntimeError("the encoder went away")

        monkeypatch.setattr(Pipeline, "_fit", broken)

    async def scenario(client):
        tier = "hevc-qp4" if moment == "open" else "lossless-ffv1"
        failed = await client.ends((await client.post(quality_tier=tier))["id"])
        assert failed["state"] == "failed"
        assert ("no encoder available" if moment == "open" else "went away") in failed["error"]
        await client.no_files()
        assert client.server.native_teardown_error is None

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_a_render_that_will_not_close_asks_for_a_restart(tmp_path, library, monkeypatch):
    close = Pipeline.close

    def stuck(pipeline, *args, **kwargs):
        close(pipeline, *args, **kwargs)
        raise PipelineCloseError("still alive")

    monkeypatch.setattr(Pipeline, "close", stuck)
    gate = Gate(monkeypatch, at=1_000_000)

    async def scenario(client):
        first = await client.post()
        second = await client.post("Shows/Two.mkv")
        gate.opened.set()
        assert (await client.ends(first["id"]))["state"] == "failed"
        refused = await client.post(expect=503)
        assert refused["error"] == "server_restart_required"
        waiting = await client.job(second["id"])
        assert waiting["state"] == "queued" and "restarted" in waiting["message"]
        async with client.http.get("/status") as answer:
            status = await answer.json()
        assert status["restart_required"] is True
        assert first["id"] not in str(status)  # whoever has the id has the file

    with pytest.raises(RuntimeError, match="restart the process"):
        serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_a_repeated_request_is_one_download(tmp_path, library):
    async def scenario(client):
        request_id = secrets.token_hex(16)

        async def post(path="Shows/One.mkv"):
            async with client.http.post("/downloads", json={
                    "path": path, "request_id": request_id, **SETTINGS}) as answer:
                return answer.status, await answer.json()

        answers = await asyncio.gather(*(post() for _ in range(5)))
        assert sorted(status for status, _job in answers) == [200] * 4 + [201]
        assert len({job["id"] for _status, job in answers}) == 1
        job = await client.ends(answers[0][1]["id"])
        assert (await post()) == (200, job)
        assert client.files() == [f"{job['id']}.mkv"]
        await client.delete(job["id"])
        # With no job left the id is free, also after a refusal.
        assert (await post("Shows/None.mkv"))[0] == 404
        assert (await post())[0] == 201
        for malformed in ("", "xyz", request_id + "0", 7):
            assert (await client.post(expect=400, request_id=malformed))["error"] == "bad_message"

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("path, repeat, error", [
    ("Shows/One.mkv", 200, None), ("Shows/None.mkv", 404, "not_found")])
def test_a_repeat_waits_for_the_check_that_the_first_request_started(
        tmp_path, library, path, repeat, error):
    """Even when the client that sent the first one has left by then."""
    entered, release, lookups = threading.Event(), threading.Event(), []

    async def scenario(client):
        look_up = client.server.library.resolve_file

        def slow(name):  # as on a network share
            lookups.append(name)
            entered.set()
            assert release.wait(30)
            return look_up(name)

        client.server.library.resolve_file = slow
        body = {"path": path, "request_id": secrets.token_hex(16), **SETTINGS}

        async def post():
            async with client.http.post("/downloads", json=body) as answer:
                return answer.status, await answer.json()

        first = asyncio.create_task(post())
        assert await asyncio.to_thread(entered.wait, 10)
        second = asyncio.create_task(post())
        first.cancel()  # closes its connection
        await asyncio.wait([first])
        done, _pending = await asyncio.wait([second], timeout=0.3)
        assert not done  # no answer of its own
        release.set()
        status, answer = await second
        assert (status, answer["error"]) == (repeat, error)
        assert lookups == [path]
        if error is None:
            assert (await client.ends(answer["id"]))["state"] == "ready"

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_a_check_that_a_stop_cuts_short_is_no_final_answer(tmp_path, library):
    """Clients give up on a 404 and repeat a 503."""
    entered, release, answers = threading.Event(), threading.Event(), []

    async def scenario(client):
        def slow(_name):
            entered.set()
            release.wait(30)
            raise LibraryPathError("the share is gone")

        client.server.library.resolve_file = slow
        body = {"path": "Shows/One.mkv", "request_id": secrets.token_hex(16), **SETTINGS}

        async def post():
            async with client.http.post("/downloads", json=body) as answer:
                answers.append((answer.status, (await answer.json())["error"]))

        posts = [asyncio.create_task(post()) for _ in range(2)]
        assert await asyncio.to_thread(entered.wait, 10)
        await asyncio.sleep(0.1)
        await client.server.downloads.stop()
        await asyncio.wait(posts, timeout=10)
        release.set()

    serve(tmp_path, library, scenario)
    assert answers == [(503, "downloads_unavailable")] * 2


# Bugs caught: 0, False positives: 0
def test_only_library_videos_and_known_settings_are_accepted(tmp_path, library, film):
    (tmp_path / "outside.mkv").hardlink_to(film)
    (library / "notes.txt").write_text("not a video")

    async def scenario(client):
        for path in ("../outside.mkv", "/etc/passwd", str(tmp_path / "outside.mkv"), "Shows",
                     "notes.txt", "Shows/None.mkv", "Shows\\One.mkv", "", "Shows/\0.mkv"):
            assert (await client.post(path, expect=404))["error"] == "not_found", path
        for fields, code in (
                ({"model": "nope"}, "unknown_model"),
                ({"quality_tier": "nope"}, "unknown_tier"),
                ({"resize_algorithm": "nope"}, "unknown_resize_algorithm"),
                ({"fit_mode": "nope"}, "bad_message"),
                ({"high_bit_depth": "nope"}, "bad_message"),
                ({"display_target": {"transfer": "nope"}}, "bad_message"),
                ({"display": {"w": "wide"}}, "bad_message"),
                ({"display": {"w": 0, "h": 0}}, "bad_message")):
            assert (await client.post(expect=400, **fields))["error"] == code, fields
        for body in (b"not json", b"[]", b"{}"):
            async with client.http.post("/downloads", data=body) as answer:
                assert answer.status == 400
        async with client.http.get("/status") as answer:
            assert (await answer.json())["downloads"] == {"queued": 0, "ready": 0, "rendering": None}

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_an_offline_share_is_no_final_answer(tmp_path, library):
    async def scenario(client):
        (library / "Shows").rename(tmp_path / "elsewhere")  # leaves a bare mount point
        assert (await client.post(expect=503))["error"] == "downloads_unavailable"
        (tmp_path / "elsewhere").rename(library / "Shows")
        assert (await client.ends((await client.post())["id"]))["state"] == "ready"

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_downloads_render_in_the_order_they_were_posted(tmp_path, library):
    """Also when the first is on a slow share and the next one is not."""
    release = threading.Event()

    async def scenario(client):
        look_up = client.server.library.resolve_file

        def slow_for_one(name):
            assert name != "Shows/One.mkv" or release.wait(30)
            return look_up(name)

        client.server.library.resolve_file = slow_for_one
        first = asyncio.create_task(client.post())
        await asyncio.sleep(0.1)
        second = await client.post("Shows/Two.mkv")
        await asyncio.sleep(0.2)
        assert (await client.job(second["id"]))["state"] == "queued"
        release.set()
        done = await client.ends(second["id"])
        assert done["state"] == "ready"
        assert (await client.job((await first)["id"]))["state"] == "ready"

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_only_so_many_downloads_wait(tmp_path, library, monkeypatch):
    monkeypatch.setattr(downloads_module, "MAX_JOBS", 1)

    async def scenario(client):
        request_id = secrets.token_hex(16)
        job = await client.post(request_id=request_id)
        assert (await client.post("Shows/Two.mkv", expect=429))["error"] == "too_many_downloads"
        assert (await client.post(expect=200, request_id=request_id))["id"] == job["id"]
        await client.delete(job["id"])
        await client.post("Shows/Two.mkv")

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_the_default_folder_is_the_users_cache(tmp_path, monkeypatch):
    """A start clears it, so it must be nobody else's."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("UPSCALE_RELAY_LOCK_DIR", str(tmp_path / "state"))
    assert default_downloads_dir() == tmp_path / "state" / "downloads"
    monkeypatch.delenv("UPSCALE_RELAY_LOCK_DIR")
    if sys.platform != "win32":
        for value, cache in ((None, ".cache"), ("relative", ".cache"), (str(tmp_path / "xdg"), "xdg")):
            monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
            if value is not None:
                monkeypatch.setenv("XDG_CACHE_HOME", value)
            assert default_downloads_dir() == tmp_path / cache / "upscale-relay" / "downloads"


# Bugs caught: 0, False positives: 0
def test_a_start_clears_only_what_a_server_left(tmp_path, library):
    folder = tmp_path / "cache"
    folder.mkdir()
    (folder / f"{'0a' * 16}.mkv").write_bytes(b"left over")
    (folder / "Holiday.mkv").write_bytes(b"the owner's")

    async def scenario(client):
        assert client.files() == ["Holiday.mkv"]

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_stopping_the_server_ends_a_render_and_a_transfer(tmp_path, library, monkeypatch):
    gate = Gate(monkeypatch, at=len(FONT) + 2_000_000)
    stopped = []

    async def scenario(client):
        job = await client.post()
        await client.until(job["id"], lambda job: job["available"] > len(FONT))
        answer = await client.http.get(  # which nobody reads
            f"/downloads/{job['id']}/file", headers={"Range": "bytes=0-"})
        assert answer.status == 206
        asyncio.get_running_loop().call_later(0.1, gate.opened.set)
        async with asyncio.timeout(20):  # aiohttp waits 60 s for a request by itself
            await client.server.stop()
        stopped.append(client.files())

    serve(tmp_path, library, scenario)
    assert stopped == [[]]


# Bugs caught: 0, False positives: 0
def test_deleting_a_download_ends_its_transfer(tmp_path, library, caplog):
    async def scenario(client):
        job = await client.ends((await client.post())["id"])
        answer = await client.http.get(f"/downloads/{job['id']}/file")  # more than buffers hold
        await client.delete(job["id"])
        with pytest.raises(aiohttp.ClientError):
            await answer.read()
        await client.no_files()
        # The id is all it takes to fetch or delete one.
        assert job["id"][:8] in caplog.text and job["id"] not in caplog.text

    with caplog.at_level("INFO"):
        serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_a_finished_file_nobody_fetches_expires(tmp_path, library, monkeypatch):
    monkeypatch.setattr(downloads_module, "_EXPIRY_CHECK_S", 0.05)

    async def scenario(client):
        old = await client.ends((await client.post())["id"])
        new = await client.ends((await client.post("Shows/Two.mkv"))["id"])
        client.server.downloads._jobs[old["id"]].touched -= downloads_module.EXPIRY_S
        async with asyncio.timeout(10):
            while client.files() != [f"{new['id']}.mkv"]:
                await asyncio.sleep(0.02)
        await client.job(old["id"], expect=404)
        await client.job(new["id"])

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_an_hdr_download_keeps_its_depth_and_colour(tmp_path):
    library, fetched = tmp_path / "library", tmp_path / "fetched.mkv"
    library.mkdir()
    make_hdr_sample(str(library / "hdr.mkv"), frames=12, width=320, height=180)

    async def scenario(client):
        job = await client.ends((await client.post("hdr.mkv", high_bit_depth="hdr"))["id"])
        assert (job["state"], job["bit_depth"]) == ("ready", 10)
        assert (job["color"]["transfer"], job["color"]["primaries"]) == (16, 9)
        fetched.write_bytes((await client.bytes(job["id"]))[2])

    serve(tmp_path, library, scenario)
    with av.open(str(fetched)) as container:
        codec = container.streams.video[0].codec_context
        assert (codec.format.name, int(codec.color_trc)) == ("yuv420p10le", 16)


# Bugs caught: 0, False positives: 0
def test_a_download_is_mapped_for_the_display_it_was_asked_for(tmp_path):
    library, fetched = tmp_path / "library", tmp_path / "fetched.mkv"
    library.mkdir()
    source = _hdr10plus_file(library, frames=12)
    mapper = _FakeMapper()

    async def scenario(client):
        job = await client.ends((await client.post(
            source.name, high_bit_depth="hdr", display_target={"transfer": "sdr"}))["id"])
        assert (job["state"], job["bit_depth"]) == ("ready", 10), job
        assert job["color"] == {"primaries": 1, "transfer": 1, "matrix": 1, "range": "limited"}
        fetched.write_bytes((await client.bytes(job["id"]))[2])

    serve(tmp_path, library, scenario, display_mapper=mapper)
    assert _video_pts(fetched) == _video_pts(source)
    with av.open(str(fetched)) as container:
        assert int(container.streams.video[0].codec_context.color_trc) == 1
    assert len(mapper.spawned) == 1  # and no spare for a seek


# Bugs caught: 0, False positives: 0
def test_a_mapper_that_dies_fails_the_download(tmp_path):
    library = tmp_path / "library"
    library.mkdir()
    source = _hdr10plus_file(library, frames=12)

    async def scenario(client):
        job = await client.ends((await client.post(
            source.name, high_bit_depth="hdr", display_target={"transfer": "sdr"}))["id"])
        assert job["state"] == "failed" and "stopped mid-stream" in job["error"]

    serve(tmp_path, library, scenario, display_mapper=_FakeMapper(_ReaderFailsProcess))


# Bugs caught: 0, False positives: 0
def test_a_source_without_its_video_fails(tmp_path):
    """Such as one still being copied: its index is there, the pictures are not."""
    library = tmp_path / "library"
    library.mkdir()
    with av.open(str(tmp_path / "whole.mp4"), "w", options={"movflags": "faststart"}) as out:
        video = out.add_stream("libx264", rate=FPS)
        video.width, video.height, video.pix_fmt = 64, 64, "yuv420p"
        for index in range(FPS):
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            out.mux(video.encode(frame.reformat(format="yuv420p")))
        out.mux(video.encode(None))
    whole = (tmp_path / "whole.mp4").read_bytes()
    (library / "part.mp4").write_bytes(whole[:whole.index(b"mdat") + 4])

    async def scenario(client):
        job = await client.ends((await client.post("part.mp4"))["id"])
        assert job["state"] == "failed" and "no video" in job["error"], job

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_a_source_that_is_still_being_copied_fails(tmp_path, film, monkeypatch):
    """The render reaches the end of what is there, which looks like the end."""
    library = tmp_path / "library"
    library.mkdir()
    whole, copy = film.read_bytes(), library / "copy.mkv"
    copy.write_bytes(whole[:len(whole) * 3 // 4])
    gate = Gate(monkeypatch, at=len(FONT) + 1_000_000)

    async def scenario(client):
        job = await client.post("copy.mkv")
        await client.until(job["id"], lambda job: job["available"] > len(FONT))
        with open(copy, "ab") as file:
            file.write(whole[len(whole) * 3 // 4:])
        gate.opened.set()
        job = await client.ends(job["id"])
        assert job["state"] == "failed" and "still being copied" in job["error"]
        assert (await client.ends((await client.post("copy.mkv"))["id"]))["state"] == "ready"

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_a_file_without_video_says_so(tmp_path):
    library = tmp_path / "library"
    library.mkdir()
    with av.open(str(library / "song.mp4"), "w") as out:
        audio = out.add_stream("aac", rate=48000)
        audio.layout = "mono"
        sound = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format="fltp", layout="mono")
        sound.sample_rate = 48000
        out.mux(audio.encode(sound))
        out.mux(audio.encode(None))

    async def scenario(client):
        job = await client.ends((await client.post("song.mp4"))["id"])
        assert (job["state"], job["error"]) == ("failed", "The file has no video")

    serve(tmp_path, library, scenario)


_ASS_HEADER = (
    b"[Script Info]\nScriptType: v4.00+\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, "
    b"PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, "
    b"StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
    b"MarginL, MarginR, MarginV, Encoding\nStyle: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,"
    b"0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,0\n[Events]\nFormat: Layer, Start, End, Style, Name, "
    b"MarginL, MarginR, MarginV, Effect, Text\n")


# Bugs caught: 0, False positives: 0
def test_an_mp4_keeps_its_text_subtitles(tmp_path):
    """Matroska has no codec id for them: they become plain text."""
    library, fetched = tmp_path / "library", tmp_path / "fetched.mkv"
    library.mkdir()
    with av.open(str(library / "film.mp4"), "w") as out:
        video = out.add_stream("libx264", rate=FPS)
        video.width, video.height, video.pix_fmt = 64, 64, "yuv420p"
        text = out.add_stream("mov_text")
        text.metadata["language"] = "eng"
        text.codec_context.subtitle_header = _ASS_HEADER
        text.codec_context.time_base = Fraction(1, 1000)
        for index in range(FPS):
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            out.mux(video.encode(frame.reformat(format="yuv420p")))
        said = "Olá".encode()
        packet = av.Packet(len(said) + 2)
        packet.update(len(said).to_bytes(2, "big") + said)
        packet.stream, packet.time_base = text, Fraction(1, 1000)
        packet.pts = packet.dts = 500
        packet.duration = 300
        out.mux(packet)
        out.mux(video.encode(None))

    async def scenario(client):
        job = await client.ends((await client.post("film.mp4"))["id"])
        assert (job["state"], job["file_name"], job["message"]) == ("ready", "film.mkv", None)
        fetched.write_bytes((await client.bytes(job["id"]))[2])

    serve(tmp_path, library, scenario)
    with av.open(str(fetched)) as container:
        assert next(container.demux(subtitles=0)).duration == 300  # ms, as Matroska counts
    (track,) = _tracks(fetched).values()
    assert track[0] in ("subrip", "srt") and track[1] == "eng"  # PyAV says srt
    assert track[-1] == [(500, said)]


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("name", ["film.ts", "film.mkv"])
def test_a_source_that_starts_late_starts_at_zero(tmp_path, name):
    """A transport stream starts at any clock; a file's duration counts from zero."""
    library, fetched = tmp_path / "library", tmp_path / "fetched.mkv"
    library.mkdir()
    with av.open(str(library / name), "w", container_options={"output_ts_offset": "5000"}) as out:
        if name.endswith(".mkv"):
            out.set_chapters([{"id": 1, "start": 5001, "end": 5002, "time_base": Fraction(1, 1),
                               "metadata": {"title": "Second half"}}])
        video = out.add_stream("libx264", rate=FPS)
        video.width, video.height, video.pix_fmt = 128, 96, "yuv420p"
        for index in range(48):
            frame = av.VideoFrame.from_ndarray(np.zeros((96, 128, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            out.mux(video.encode(frame.reformat(format="yuv420p")))
        out.mux(video.encode(None))

    async def scenario(client):
        job = await client.ends((await client.post(name))["id"])
        assert job["state"] == "ready", job
        fetched.write_bytes((await client.bytes(job["id"]))[2])

    serve(tmp_path, library, scenario)
    pts = _video_pts(fetched)
    assert pts[0] == 0 and len(pts) == 48
    with av.open(str(fetched)) as container:
        assert container.duration / av.time_base < 3
        assert [chapter["start"] * chapter["time_base"] for chapter in container.chapters()] == (
            [1] if name.endswith(".mkv") else [])


# Bugs caught: 0, False positives: 0
def test_a_track_that_matroska_cannot_hold_is_left_out_and_named(tmp_path):
    library, fetched = tmp_path / "library", tmp_path / "fetched.mkv"
    library.mkdir()
    with av.open(str(library / "old.mov"), "w") as out:
        video = out.add_stream("libx264", rate=FPS)
        video.width, video.height, video.pix_fmt = 64, 64, "yuv420p"
        audio = out.add_stream("adpcm_ima_qt", rate=48000)
        audio.layout = "mono"
        for index in range(FPS):
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            out.mux(video.encode(frame.reformat(format="yuv420p")))
        for index in range(8):
            sound = av.AudioFrame.from_ndarray(
                np.zeros((1, 1024), np.int16), format="s16p", layout="mono")
            sound.sample_rate, sound.pts, sound.time_base = 48000, index * 1024, Fraction(1, 48000)
            out.mux(audio.encode(sound))
        out.mux(video.encode(None))
        out.mux(audio.encode(None))

    async def scenario(client):
        job = await client.ends((await client.post("old.mov"))["id"])
        assert job["state"] == "ready", job
        assert "adpcm_ima_qt" in job["message"]
        fetched.write_bytes((await client.bytes(job["id"]))[2])

    serve(tmp_path, library, scenario)
    assert len(_video_pts(fetched)) == FPS
    with av.open(str(fetched)) as container:
        assert [stream.type for stream in container.streams] == ["video"]


# Bugs caught: 0, False positives: 0
def test_a_download_leaves_playback_the_fonts_of_the_video(tmp_path):
    """Both read a source's attachments through one cache."""
    library = tmp_path / "library"
    library.mkdir()
    _make_film(library / "film.mkv", bitmap_subtitles=False)  # playback muxes no others

    async def scenario(client):
        assert (await client.ends((await client.post("film.mkv"))["id"]))["state"] == "ready"
        track = AuxiliaryTrack(str(library / "film.mkv"))
        try:
            assert [font.data for font in track.attachments] == [FONT]
        finally:
            track.close()

    serve(tmp_path, library, scenario)


# Bugs caught: 0, False positives: 0
def test_downloads_are_offered_only_with_a_folder_that_works(tmp_path, library):
    async def offered(**options) -> tuple[bool, int]:
        server = RelayServer(str(tmp_path / "models"), free_port_pair(), **options)
        await server.start()
        try:
            async with aiohttp.ClientSession(f"http://127.0.0.1:{server.port}") as http:
                async with http.ws_connect("/control") as ws:
                    await ws.send_json({"type": "hello", "protocol_version": 1})
                    capability = (await ws.receive_json())["downloads"]
                async with http.post("/downloads", json={"path": "Shows/One.mkv", **SETTINGS}) as answer:
                    return capability, answer.status
        finally:
            await server.stop()

    (tmp_path / "a-file").write_text("in the way")
    assert asyncio.run(offered(library_root=library, downloads_dir=tmp_path / "cache")) == (True, 201)
    assert asyncio.run(offered(library_root=library, downloads_dir=tmp_path / "a-file")) == (False, 503)
    # Browsing the library would tell everyone the ids.
    assert asyncio.run(offered(library_root=library, downloads_dir=library / "cache")) == (False, 503)
    assert asyncio.run(offered(library_root=library)) == (False, 404)
    assert asyncio.run(offered(downloads_dir=tmp_path / "cache")) == (False, 404)
