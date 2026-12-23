"""Closing a session whose inference worker is starting, hung or being replaced.

The worker is a separate process so that its failures stay contained: a close
must not wait it out, and the server must stay usable. A script stands in for
the TensorRT worker, driven through a real server and client.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from types import SimpleNamespace

import aiohttp
import pytest

from ports import free_port_pair
from relay_client_core import RelayClient, SessionConfig
from relay_server.pipeline import PIPELINE_CLOSE_TIMEOUT_S
from relay_server.server import RelayServer
from upscale_cli import infer_worker

# argv: behavior, marker file. The marker appears once the worker is in the
# state under test.
_WORKER = r"""
import pathlib, sys, time
behavior, marker = sys.argv[1], pathlib.Path(sys.argv[2])
if behavior == "never-ready":
    marker.touch()
    time.sleep(600)
print("READY 2 TensorrtExecutionProvider", flush=True)
sys.stdin.buffer.read(12)  # the first frame, or the request to stop
if behavior == "hangs":
    marker.touch()
    time.sleep(600)
sys.exit(7)  # "crashes"
"""


class Workers:
    """A models folder, a clip and a server whose workers are stand-ins."""

    def __init__(self, tmp_path, monkeypatch, behaviors):
        from upscale_cli.sample import make_sample

        self.models = tmp_path / "models"
        self.models.mkdir()
        (self.models / "2x_test.onnx").touch()
        clip, self.marker = tmp_path / "clip.mkv", tmp_path / "marker"
        make_sample(str(clip), frames=12, width=64, height=48, fps=24)
        self.config = SessionConfig(
            path=str(clip), model="2x_test", quality_tier="lossless-ffv1",
            display_w=128, display_h=96, resume=False,
        )
        self.started: list[subprocess.Popen] = []
        behaviors = iter(behaviors)

        def command(*_args, **_kwargs):
            return [sys.executable, "-c", _WORKER, next(behaviors), str(self.marker)]

        def popen(args, **kwargs):
            # Without the ring slot options that follow the script's own arguments.
            self.started.append(subprocess.Popen(args[:5], **kwargs))
            return self.started[-1]

        monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
            get_available_providers=lambda: ["TensorrtExecutionProvider"],
        ))
        monkeypatch.setattr(infer_worker, "build_worker_command", command)
        monkeypatch.setattr(infer_worker, "subprocess", SimpleNamespace(
            Popen=popen, PIPE=subprocess.PIPE,
        ))

    def server(self) -> RelayServer:
        return RelayServer(str(self.models), free_port_pair(), ep="tensorrt")

    @property
    def running(self) -> list[bool]:
        return [worker.poll() is None for worker in self.started]

    async def reached(self) -> None:
        """A worker is in the state under test."""
        async with asyncio.timeout(30):
            while not self.marker.exists():
                await asyncio.sleep(0.02)

    def run(self, scenario) -> None:
        try:
            asyncio.run(scenario)
            assert not any(self.running)
        finally:
            for worker in self.started:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()


async def _status(server) -> dict:
    async with aiohttp.ClientSession() as http:
        async with http.get(f"http://127.0.0.1:{server.port}/status") as response:
            return await response.json()


async def _assert_usable(server, config) -> RelayClient:
    """No session is left and the next one opens."""
    after = await _status(server)
    assert after["sessions"] == []
    assert after["restart_required"] is False
    client = RelayClient("127.0.0.1", server.port)
    await client.connect()
    await client.open_session(config)
    assert len((await _status(server))["sessions"]) == 1
    return client


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    "behaviors", [["hangs"], ["crashes", "never-ready"]], ids=["hung", "restarting"],
)
def test_session_closes_and_the_server_stays_usable(tmp_path, monkeypatch, behaviors):
    # The last worker is the second session's.
    workers = Workers(tmp_path, monkeypatch, [*behaviors, "crashes"])

    async def scenario():
        server = workers.server()
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            await client.connect()
            await client.open_session(workers.config)
            await client.attach_media()
            await client.start_uplink()
            await client.play()
            await workers.reached()

            begun = time.monotonic()
            await client.teardown()
            assert time.monotonic() - begun < PIPELINE_CLOSE_TIMEOUT_S / 2
            assert workers.running == [False] * len(behaviors)
            client = await _assert_usable(server, workers.config)
        finally:
            await client.close()
            await server.stop()

    workers.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_session_closes_while_its_worker_still_starts(tmp_path, monkeypatch):
    # A model's first use builds a TensorRT engine for minutes before the
    # worker is ready. Stop, or another video, must not wait for that.
    workers = Workers(tmp_path, monkeypatch, ["never-ready", "crashes"])

    async def scenario():
        server = workers.server()
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            await client.connect()
            opening = asyncio.create_task(client.open_session(workers.config))
            await workers.reached()
            assert len((await _status(server))["sessions"]) == 1

            begun = time.monotonic()
            opening.cancel()
            await asyncio.gather(opening, return_exceptions=True)
            await client.teardown()  # raises unless the server confirms it
            assert time.monotonic() - begun < PIPELINE_CLOSE_TIMEOUT_S / 2
            assert workers.running == [False]
            assert client.errors == []  # a stop is no failure to report
            client = await _assert_usable(server, workers.config)
        finally:
            await client.close()
            await server.stop()

    workers.run(scenario())


# Bugs caught: 0, False positives: 0
def test_the_server_stops_while_a_worker_still_starts(tmp_path, monkeypatch):
    workers = Workers(tmp_path, monkeypatch, ["never-ready"])

    async def scenario():
        server = workers.server()
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            await client.connect()
            opening = asyncio.create_task(client.open_session(workers.config))
            await workers.reached()
            begun = time.monotonic()
            await server.stop()
            assert time.monotonic() - begun < PIPELINE_CLOSE_TIMEOUT_S / 2
            assert workers.running == [False]
            assert isinstance((await asyncio.gather(opening, return_exceptions=True))[0], ConnectionError)
        finally:
            await client.close()
            await server.stop()

    workers.run(scenario())
