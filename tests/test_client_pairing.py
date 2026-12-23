"""The client's side of pairing (PROTOCOL §7.1), against a real server."""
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

import pytest
from aiohttp import web

from ports import free_port_pair
from relay_client_core import (
    CredentialStore, PairingError, RelayClient, ServerError, SessionConfig, pair,
)
from relay_server.pairing import Pairing
from relay_server.server import RelayServer
from upscale_cli.sample import make_sample

ROOT = Path(__file__).resolve().parents[1]


def _serve(tmp_path, scenario, *, required: bool = True):
    pairing = Pairing(tmp_path / "server-state")

    async def run():
        server = RelayServer(
            str(tmp_path), free_port_pair(), library_root=tmp_path,
            pairing=pairing if required else None)
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            await scenario(server, pairing, client)
        finally:
            await client.close()
            await server.stop()

    asyncio.run(run())


# Bugs caught: 0, False positives: 0
def test_a_paired_client_can_do_everything_until_it_is_revoked(tmp_path):
    make_sample(str(tmp_path / "film.mkv"), frames=20, width=64, height=64, fps=10)

    async def scenario(_server, pairing, client):
        client.credential = await pair(client.base_url, pairing.open_code(), "Desk")
        assert [device.name for device in pairing.devices()] == ["Desk"]
        await client.connect()
        page = await client.fetch_library_page()
        assert "film.mkv" in [entry["name"] for entry in page["tree"]["children"]]
        await client.open_session(SessionConfig(
            path="film.mkv", source="server_file", quality_tier="lossless-ffv1",
            display_w=64, display_h=64))
        await client.attach_media()
        await client.play()
        assert await asyncio.wait_for(client.downlink_queue().get(), 20) is not None
        # /status answers too, which is how a lost teardown is settled (§1.1).
        session_id = client.session.session_id
        status = await client._read_status(session_id, 5)
        assert [session["id"] for session in status["sessions"]] == [session_id]
        await client.teardown()
        pairing.revoke(pairing.devices()[0].id)
        later = RelayClient(client.host, client.port)
        later.credential = client.credential
        try:
            for request in (later.fetch_library_page, later.connect):
                with pytest.raises(ServerError) as refused:
                    await request()
                assert refused.value.code == "pairing_required"
        finally:
            await later.close()

    _serve(tmp_path, scenario)


# Bugs caught: 0, False positives: 0
def test_connecting_unpaired_names_the_reason(tmp_path):
    async def scenario(_server, _pairing, client):
        with pytest.raises(ServerError) as refused:
            await client.connect()
        assert refused.value.code == "pairing_required"

    _serve(tmp_path, scenario)


# Bugs caught: 0, False positives: 0
def test_a_refused_code_says_why(tmp_path):
    async def refused(_server, pairing, client):
        code = pairing.open_code()
        with pytest.raises(PairingError, match="wrong or no longer valid"):
            await pair(client.base_url, "000000" if code != "000000" else "000001", "Desk")

    async def not_used(_server, _pairing, client):
        with pytest.raises(PairingError, match="does not use pairing"):
            await pair(client.base_url, "123456", "Desk")

    _serve(tmp_path, refused)
    _serve(tmp_path, not_used, required=False)

    async def unreachable():
        with pytest.raises(ConnectionError):
            await pair(f"http://127.0.0.1:{free_port_pair()}", "123456", "Desk")

    asyncio.run(unreachable())


# Bugs caught: 0, False positives: 0
def test_a_credential_is_kept_per_address_in_a_private_file(tmp_path):
    path = tmp_path / "state" / "credentials.json"
    CredentialStore(path).set("Server.local", 8590, "one")
    CredentialStore(path).set("::1", 8590, "two")
    store = CredentialStore(path)
    assert store.get("server.LOCAL", 8590) == "one"
    assert store.get("[::1]", 8590) == "two"
    assert store.get("server.local", 8600) is None  # another server's
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


# Bugs caught: 0, False positives: 0
def test_programs_that_share_the_file_keep_each_others_credentials(tmp_path, monkeypatch):
    path = tmp_path / "credentials.json"
    player, command = CredentialStore(path), CredentialStore(path)
    player.set("a", 1, "revoked")
    command.set("a", 1, "newer")
    assert player.get("a", 1) == "newer"
    player.set("b", 1, "other")
    assert CredentialStore(path).get("a", 1) == "newer"

    def unreadable(*_args, **_kwargs):
        raise PermissionError
    with monkeypatch.context() as patched:
        patched.setattr(Path, "read_text", unreadable)
        with pytest.raises(OSError):
            player.set("c", 1, "third")
    assert CredentialStore(path).get("a", 1) == "newer"


# Bugs caught: 0, False positives: 0
def test_a_failed_resume_does_not_log_the_credential(caplog):
    caplog.set_level(logging.DEBUG)

    async def unavailable(_request):
        raise web.HTTPServiceUnavailable()

    async def scenario():
        app = web.Application()
        app.router.add_get("/control", unavailable)
        runner = web.AppRunner(app)
        await runner.setup()
        port = free_port_pair()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        client = RelayClient("127.0.0.1", port)
        client.credential = "the-credential"
        client.session = SimpleNamespace(session_id="s", resume_token="t", resume_grace_s=60)
        resuming = asyncio.create_task(client._resume_loop())
        try:
            async with asyncio.timeout(10):
                while "resume attempt failed" not in caplog.text:
                    await asyncio.sleep(0.02)
        finally:
            resuming.cancel()
            await asyncio.gather(resuming, return_exceptions=True)
            client.session = None
            await client.close()
            await runner.cleanup()

    asyncio.run(scenario())
    assert "503" in caplog.text and "the-credential" not in caplog.text


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("content", ["", "[]", '{"a:1": 5}', '{"a:1": "x\\r\\nCookie: y"}'])
def test_an_unusable_credential_file_is_no_credential(tmp_path, content):
    path = tmp_path / "credentials.json"
    path.write_text(content)
    store = CredentialStore(path)
    assert store.get("a", 1) is None
    store.set("b", 1, "good")
    assert CredentialStore(path).get("b", 1) == "good"


# Bugs caught: 0, False positives: 0
def test_a_credential_that_cannot_be_saved_works_until_the_program_ends(tmp_path):
    (tmp_path / "file").write_text("in the way")
    store = CredentialStore(tmp_path / "file" / "credentials.json")
    with pytest.raises(OSError):
        store.set("a", 1, "good")
    assert store.get("a", 1) == "good"


# Bugs caught: 0, False positives: 0
def test_relay_client_pairs_once(tmp_path):
    film = tmp_path / "film.mkv"
    make_sample(str(film), frames=10, width=64, height=64, fps=10)

    async def scenario(server, pairing, _client):
        async def run(*arguments, state=tmp_path / "client") -> tuple[int, str]:
            done = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-m", "relay_client_core.cli", str(film), "--port", str(server.port),
                 "--tier", "lossless-ffv1", "--display", "64x64", *arguments],
                cwd=ROOT, text=True, capture_output=True, timeout=90,
                env={**os.environ, "XDG_STATE_HOME": str(state), "LOCALAPPDATA": str(state)})
            return done.returncode, done.stdout + done.stderr

        status, output = await run()
        assert status == 1 and "add --pair CODE" in output and "Traceback" not in output
        code = pairing.open_code()
        status, output = await run("--pair", "000000" if code != "000000" else "000001")
        assert status == 1 and "wrong or no longer valid" in output and "Traceback" not in output
        status, output = await run("--pair", code)
        assert status == 0, output
        status, output = await run()
        assert status == 0, output
        assert len(pairing.devices()) == 1
        saved = json.loads(next((tmp_path / "client").rglob("*.json")).read_text())
        assert not any(credential in output for credential in saved.values())
        # Where it cannot be saved, it still works this time. The film is no folder.
        status, output = await run("--pair", pairing.open_code(), state=film)
        assert status == 0 and "for this run only" in output, output

    _serve(tmp_path, scenario)
