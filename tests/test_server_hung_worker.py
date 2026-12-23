"""Closing a session whose inference worker is hung or being replaced.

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


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    "workers", [["hangs"], ["crashes", "never-ready"]], ids=["hung", "restarting"],
)
def test_session_closes_and_the_server_stays_usable(tmp_path, monkeypatch, workers):
    from upscale_cli.sample import make_sample

    models = tmp_path / "models"
    models.mkdir()
    (models / "2x_test.onnx").touch()
    clip, marker = tmp_path / "clip.mkv", tmp_path / "marker"
    make_sample(str(clip), frames=12, width=64, height=48, fps=24)

    behaviors = iter([*workers, "crashes"])  # the last for the second session
    started: list[subprocess.Popen] = []

    def command(*_args, **_kwargs):
        return [sys.executable, "-c", _WORKER, next(behaviors), str(marker)]

    def popen(args, **kwargs):
        # Without the ring slot options that follow the script's own arguments.
        started.append(subprocess.Popen(args[:5], **kwargs))
        return started[-1]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider"],
    ))
    monkeypatch.setattr(infer_worker, "build_worker_command", command)
    monkeypatch.setattr(infer_worker, "subprocess", SimpleNamespace(
        Popen=popen, PIPE=subprocess.PIPE,
    ))
    config = SessionConfig(
        path=str(clip), model="2x_test", quality_tier="lossless-ffv1",
        display_w=128, display_h=96, resume=False,
    )

    async def status(server) -> dict:
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{server.port}/status") as response:
                return await response.json()

    async def scenario():
        server = RelayServer(str(models), free_port_pair(), ep="tensorrt")
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            await client.connect()
            await client.open_session(config)
            await client.attach_media()
            await client.start_uplink()
            await client.play()
            async with asyncio.timeout(30):
                while not marker.exists():
                    await asyncio.sleep(0.02)

            begun = time.monotonic()
            await client.teardown()
            assert time.monotonic() - begun < PIPELINE_CLOSE_TIMEOUT_S / 2
            assert [worker.poll() is None for worker in started] == [False] * len(workers)
            after = await status(server)
            assert after["sessions"] == []
            assert not after.get("restart_required")

            client = RelayClient("127.0.0.1", server.port)
            await client.connect()
            await client.open_session(config)
            assert len((await status(server))["sessions"]) == 1
        finally:
            await client.close()
            await server.stop()

    try:
        asyncio.run(scenario())
        assert all(worker.poll() is not None for worker in started)
    finally:
        for worker in started:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
