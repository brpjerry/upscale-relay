"""Pairing (PROTOCOL §7.1): who a server that asks for it lets in."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest

from ports import free_port_pair
from relay_client_core import RelayClient
from relay_server import pairing as pairing_module, server as server_module
from relay_server.instance_lock import acquire_instance_lock
from relay_server.pairing import CODE_ATTEMPTS, CODE_LIFETIME_S, Pairing
from relay_server.server import RelayServer, build_arg_parser
from relay_server.session import State
from upscale_cli.sample import make_sample

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def pairing(tmp_path):
    return Pairing(tmp_path / "state")


def _paired(pairing: Pairing, name: str = "Tablet") -> tuple[str, str]:
    device, credential = pairing.pair(pairing.open_code(), name)
    return device.id, credential


def _wrong(code: str) -> str:
    return f"{(int(code) + 1) % 1_000_000:06d}"


def _bearer(credential: str) -> dict:
    return {"Authorization": f"Bearer {credential}"}


# -- codes and credentials -------------------------------------------------------


# Bugs caught: 0, False positives: 0
def test_a_code_pairs_one_device_whose_credential_then_works(pairing):
    code = pairing.open_code()
    device, credential = pairing.pair(f" {code[:3]} {code[3:]} ", "Living room\x1b[2J")
    assert pairing.allows(credential)
    assert device.name == "Living room[2J"  # nothing a terminal would act on
    assert pairing.pair(code, "Second") is None
    assert [d.id for d in pairing.devices()] == [device.id]


# Bugs caught: 0, False positives: 0
def test_a_code_expires(pairing, monkeypatch):
    code = pairing.open_code()
    now = pairing_module.time.time()
    monkeypatch.setattr(pairing_module.time, "time", lambda: now + CODE_LIFETIME_S + 1)
    assert pairing.pair(code, "Late") is None
    assert not pairing.devices()


# Bugs caught: 0, False positives: 0
def test_wrong_answers_withdraw_a_code_and_a_new_one_starts_over(pairing):
    code = pairing.open_code()
    for _ in range(CODE_ATTEMPTS):
        assert pairing.pair(_wrong(code), "Guess") is None
    assert pairing.pair(code, "Right, too late") is None
    code = pairing.open_code()
    for _ in range(CODE_ATTEMPTS - 1):
        assert pairing.pair(_wrong(code), "Typo") is None
    assert pairing.pair(code, "Right in the end") is not None


# Bugs caught: 0, False positives: 0
def test_only_the_exact_credential_of_a_paired_device_is_accepted(pairing):
    device_id, credential = _paired(pairing)
    _other_id, other = _paired(pairing, "Other")
    secret = credential.partition(".")[2]
    for wrong in ("", ".", device_id, f"{device_id}.", credential[:-1], credential + "x", secret,
                  f"{device_id}.{other.partition('.')[2]}", f"../{credential}",
                  f"{device_id}.\udcff"):
        assert not pairing.allows(wrong), wrong
    assert pairing.revoke(device_id)
    assert not pairing.allows(credential)
    assert pairing.allows(other)
    assert not pairing.revoke(device_id)
    assert not pairing.revoke("../pairing-code")


# Bugs caught: 0, False positives: 0
def test_the_files_are_private_and_hold_no_secret(pairing, tmp_path):
    _device_id, credential = _paired(pairing)
    code = pairing.open_code()
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert len(files) == 2
    for path in files:
        text = path.read_text()
        assert credential.partition(".")[2] not in text and code not in json.loads(text).values()
        if sys.platform != "win32":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("damage", ["", "{}", "[]", '{"salt": "zz", "hash": "00"}',
                                    '{"salt": null, "hash": null}',
                                    '{"salt": "00", "hash": "00", "paired_at": [], "expires_at": []}'])
def test_a_damaged_file_lets_nobody_in(pairing, tmp_path, damage):
    device_id, credential = _paired(pairing)
    (tmp_path / "state" / "paired-devices" / f"{device_id}.json").write_text(damage)
    assert not pairing.allows(credential)
    assert pairing.devices() == []
    code = pairing.open_code()
    (tmp_path / "state" / "pairing-code.json").write_text(damage)
    assert pairing.pair(code, "TV") is None


# -- the server ------------------------------------------------------------------


def _serve(tmp_path, scenario, **server_kwargs):
    library = tmp_path / "library"
    library.mkdir()
    (library / "film.mkv").write_bytes(b"not really a film")

    async def run():
        server = RelayServer(
            str(tmp_path), free_port_pair(), library_root=library,
            downloads_dir=tmp_path / "downloads", **server_kwargs)
        await server.start()
        try:
            async with aiohttp.ClientSession(f"http://127.0.0.1:{server.port}") as http:
                await scenario(server, http)
        finally:
            await server.stop()

    asyncio.run(run())


async def _get(http, path: str, headers: dict | None = None) -> int:
    async with http.get(path, headers=headers) as response:
        return response.status


async def _say(ws, **message) -> dict:
    await ws.send_json(message)
    return await ws.receive_json(timeout=5)


# Bugs caught: 0, False positives: 0
def test_an_unpaired_device_gets_nothing(tmp_path, pairing):
    async def scenario(server, http):
        _device_id, credential = _paired(pairing)
        for headers in ({}, _bearer("wrong"), {"Authorization": f"Basic {credential}"}):
            # Every route, so that one added later is checked as well.
            for route in server.app.router.routes():
                path = route.resource.canonical.format(
                    path="film.mkv", digest="0" * 64, id="0" * 32)
                if route.method == "GET" and path != "/control":
                    assert await _get(http, path, headers) == 401, path
            assert await _get(http, "/no-such-page", headers) == 401
            async with http.post("/downloads", json={"path": "film.mkv"}, headers=headers) as answer:
                assert answer.status == 401
            async with http.delete("/downloads/" + "0" * 32, headers=headers) as answer:
                assert answer.status == 401
            for message in ({"type": "hello", "protocol_version": 1},
                            {"type": "open_session", "source": {}},
                            {"type": "resume_session", "session_id": "x", "resume_token": "y"}):
                async with http.ws_connect("/control", headers=headers) as ws:
                    answer = await _say(ws, **message)
                    assert (answer["type"], answer["code"], answer["fatal"]) == (
                        "error", "pairing_required", True)
                    assert (await ws.receive(timeout=5)).type == aiohttp.WSMsgType.CLOSE
        assert not server.sessions

    _serve(tmp_path, scenario, pairing=pairing)


# Bugs caught: 0, False positives: 0
def test_a_client_from_before_pairing_shows_why(tmp_path, pairing):
    async def scenario(server, _http):
        client = RelayClient("127.0.0.1", server.port)
        try:
            with pytest.raises(Exception, match="only lets in paired devices"):
                await client.connect()
        finally:
            await client.teardown()

    _serve(tmp_path, scenario, pairing=pairing)


# Bugs caught: 0, False positives: 0
def test_pairing_over_http_opens_the_server_to_that_device(tmp_path, pairing, caplog):
    caplog.set_level(logging.DEBUG)

    async def scenario(server, http):
        events = []
        server.event_callback = events.append
        async with http.ws_connect("/control") as ws:
            assert (await _say(ws, type="hello", protocol_version=1))["code"] == "pairing_required"
        code = pairing.open_code()
        for body, status, error in (
            ({"code": _wrong(code), "device_name": "TV"}, 403, "pairing_failed"),
            ({"device_name": "TV"}, 400, "bad_request"),
            ({"code": 123456}, 400, "bad_request"),
            (["code"], 400, "bad_request"),
        ):
            async with http.post("/pair", json=body) as response:
                assert (response.status, (await response.json())["error"]) == (status, error)
        async with http.post("/pair", json={"code": code, "device_name": "TV"}) as response:
            assert response.status == 200
            answer = await response.json()
        credential = answer["credential"]
        headers = _bearer(credential)
        for path in ("/status", "/library", "/media/film.mkv"):
            assert await _get(http, path, headers) == 200, path
        async with http.ws_connect("/control", headers=headers) as ws:
            assert (await _say(ws, type="hello", protocol_version=1))["type"] == "capabilities"
            # Revoked from outside, as relay-server --revoke does it.
            assert Pairing(tmp_path / "state").revoke(answer["device_id"])
            assert (await _say(ws, type="hello", protocol_version=1))["code"] == "pairing_required"
        assert await _get(http, "/library", headers) == 401
        assert "TV" in caplog.text
        for secret in (code, credential, credential.partition(".")[2]):
            assert secret not in caplog.text
        # What the tray app tells the owner: not that a refused device connected.
        assert events == ["Device paired: TV", "New client connected: 127.0.0.1"]

    _serve(tmp_path, scenario, pairing=pairing)


# Bugs caught: 0, False positives: 0
def test_an_attachment_takes_the_token_of_its_session(tmp_path, pairing):
    async def scenario(server, http):
        digest = "0" * 64
        font = SimpleNamespace(data=b"font", mimetype="font/ttf")
        server.sessions["x"] = SimpleNamespace(
            id="x", attachment_token="token", state=State.PLAYING,
            attachment_manifest=[{"sha256": digest}],
            aux_track=SimpleNamespace(attachment_by_hash=lambda _digest: font))
        try:
            assert await _get(http, f"/attachments/{digest}", _bearer("token")) == 200
        finally:
            server.sessions.clear()

    _serve(tmp_path, scenario, pairing=pairing)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("client", ["silent", "pinging", "gone"])
def test_a_revoked_device_loses_its_session_without_a_message(tmp_path, pairing, monkeypatch, client):
    monkeypatch.setattr(server_module, "PAIRING_CHECK_S", 0.5)

    async def scenario(server, http):
        make_sample(str(tmp_path / "library" / "a.mkv"), frames=20, width=64, height=64, fps=10)
        device_id, credential = _paired(pairing)
        async with http.ws_connect("/control", headers=_bearer(credential)) as ws:
            await ws.send_json({
                "type": "open_session", "source": {"type": "server_file", "path": "a.mkv"},
                "model": "passthrough", "quality_tier": "lossless-ffv1",
                "display": {"w": 64, "h": 64}, "resume": True})
            while (await ws.receive_json(timeout=20))["type"] != "session_opened":
                pass
            if client == "gone":
                await ws.close(code=aiohttp.WSCloseCode.GOING_AWAY)
            await asyncio.sleep(1.2)  # quiet, and still let in
            assert server.sessions and ws.closed == bool(server._held) == (client == "gone")
            assert pairing.revoke(device_id)

            async def ping():
                while client == "pinging":
                    await ws.ping()
                    await asyncio.sleep(0.1)
            pings = asyncio.create_task(ping())
            if client != "gone":
                assert (await ws.receive_json(timeout=5))["code"] == "pairing_required"
            pings.cancel()
            async with asyncio.timeout(10):
                while server.sessions:  # ended, not held for a resume
                    await asyncio.sleep(0.05)

    _serve(tmp_path, scenario, pairing=pairing)


# Bugs caught: 0, False positives: 0
def test_without_the_option_every_device_is_let_in(tmp_path):
    async def scenario(_server, http):
        for headers in ({}, _bearer("from-another-time")):
            for path in ("/status", "/library", "/media/film.mkv"):
                assert await _get(http, path, headers) == 200, path
            async with http.ws_connect("/control", headers=headers) as ws:
                assert (await _say(ws, type="hello", protocol_version=1))["type"] == "capabilities"
        async with http.post("/pair", json={"code": "123456"}) as response:
            assert response.status == 404

    _serve(tmp_path, scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("program", [["-m", "relay_server.server"], ["packaging/server_entry.py"]],
                         ids=["installed", "frozen"])
def test_the_command_line_pairs_lists_and_revokes(tmp_path, request, program):
    def run(*arguments):
        done = subprocess.run(
            [sys.executable, *program, *arguments], text=True,
            env={**os.environ, "UPSCALE_RELAY_LOCK_DIR": str(tmp_path), "PYTHONPATH": str(ROOT),
                 "UPSCALE_RELAY_RUNTIME_DIR": str(tmp_path / "runtimes")},
            cwd=ROOT, capture_output=True, timeout=60)
        return done.returncode, done.stdout

    # As beside a running server.
    request.addfinalizer(acquire_instance_lock(tmp_path).release)
    status, out = run("--pair")
    assert status == 0
    code = out.partition(": ")[2].partition("\n")[0]
    device, _credential = Pairing(tmp_path).pair(code, "Bedroom TV")
    status, out = run("--paired-devices")
    assert status == 0 and device.id in out and "Bedroom TV" in out
    assert run("--revoke", device.id)[0] == 0
    assert run("--revoke", device.id)[0] == 1
    assert "No paired devices" in run("--paired-devices")[1]


# Bugs caught: 0, False positives: 0
def test_pairing_is_off_unless_asked_for():
    assert build_arg_parser().parse_args([]).require_pairing is False
    assert build_arg_parser().parse_args(["--require-pairing"]).require_pairing is True
