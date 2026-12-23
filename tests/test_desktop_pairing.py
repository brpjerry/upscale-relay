"""The player asks for a pairing code where the address is entered (PROTOCOL §7.1)."""
import asyncio
import os
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("qasync")
pytest.importorskip("desktop_client.mpv_view")

import av
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

import desktop_client.main_window as main_window_module
import relay_server.server as server_module
import relay_server.session as session_module
from desktop_client.main_window import MainWindow
from desktop_client.options import DesktopOptions
from ports import free_port_pair
from qt_helpers import playback_loop, run_slot
from relay_client_core import CredentialStore
from relay_client_core.pairing import pair
from relay_server.pairing import Pairing
from relay_server.server import RelayServer


def _film(path, seconds: int = 8):
    """A video with sound, whose audio can come from /media."""
    with av.open(str(path), "w") as out:
        video = out.add_stream("ffv1", rate=10)
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        audio = out.add_stream("pcm_s16le", rate=8000, layout="mono")
        for index in range(seconds * 10):
            frame = av.VideoFrame(64, 64, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            frame.pts = index
            out.mux(video.encode(frame))
            sound = av.AudioFrame("s16", "mono", 800)
            sound.planes[0].update(bytes(sound.planes[0].buffer_size))
            sound.sample_rate, sound.pts = 8000, index * 800
            out.mux(audio.encode(sound))
        out.mux(video.encode(None))
        out.mux(audio.encode(None))


@pytest.fixture
def player(tmp_path, monkeypatch):
    """Run a scenario(window, server, pairing, errors) with a server that requires pairing."""
    library = tmp_path / "library"
    library.mkdir()
    _film(library / "film.mkv")
    app = QApplication.instance() or QApplication([])
    scope = "test-desktop-pairing"
    QSettings("upscale-relay", scope).clear()
    window = MainWindow(options=DesktopOptions(
        headless=True, no_hwdec=True, settings_scope=scope, log_root=tmp_path / "logs", discovery=False))
    window.credentials = CredentialStore(tmp_path / "client" / "credentials.json")
    errors = []
    monkeypatch.setattr(window, "_error", lambda *args: errors.append(args))
    window.settings.quality_tier = "lossless-ffv1"
    window.show()

    async def run(scenario):
        pairing = Pairing(tmp_path / "server")
        server = RelayServer(str(tmp_path), free_port_pair(), library_root=library, pairing=pairing)
        await server.start()
        try:
            window.host_edit.setText(f"127.0.0.1:{server.port}")
            await scenario(window, server, pairing, errors)
        finally:
            window._closing = True
            await window._run_transition(window._teardown_session)
            if window.client:
                await window.client.close()
                window.client = None
            await window.discovery.close()
            window.client_log.close()
            window.player.stop()
            await asyncio.sleep(0.2)
            await server.stop()

    def start(scenario):
        with playback_loop(app) as loop:
            loop.run_until_complete(run(scenario))

    yield start
    window._close_ready = True
    window.player._free_render_ctx()
    window.player.mpv.terminate()
    window.close()


# Bugs caught: 0, False positives: 0
def test_the_code_is_asked_for_once_and_without_a_dialog(player):
    async def scenario(window, _server, pairing, errors):
        assert window.pair_code_edit.isHidden()
        await run_slot(window.on_connect)
        assert window.client is None and not window.pair_code_edit.isHidden()
        assert window.connect_btn.text() == "Pair"
        assert "Pair with your server" in window.idle_hint.text()

        code = pairing.open_code()
        window.pair_code_edit.setText("000000" if code != "000000" else "000001")
        await run_slot(window.on_connect)
        assert window.client is None and not window.pair_code_edit.isHidden()
        assert "wrong or no longer valid" in window.statusBar().currentMessage()

        window.pair_code_edit.setText(f"{code[:3]} {code[3:]}")
        await run_slot(window.on_connect)
        assert window.client is not None and window.client.connected
        assert window.pair_code_edit.isHidden() and window.connect_btn.text() == "Disconnect"

        await run_slot(window.on_connect)
        assert window.client is None and window.connect_btn.text() == "Connect"
        await run_slot(window.on_connect)
        assert window.client is not None
        assert len(pairing.devices()) == 1 and errors == []

    player(scenario)


# Bugs caught: 0, False positives: 0
def test_another_address_is_not_asked_for_a_code(player):
    async def scenario(window, _server, _pairing, _errors):
        await run_slot(window.on_connect)
        window.pair_code_edit.setText("123")
        window.host_edit.setText("192.0.2.1:8590")
        assert window.pair_code_edit.isHidden() and window.connect_btn.text() == "Connect"
        assert "Connect to your server" in window.idle_hint.text()

    player(scenario)


# Bugs caught: 0, False positives: 0
def test_a_late_refusal_does_not_ask_beside_another_address(player):
    async def scenario(window, _server, _pairing, _errors):
        new_client = window._new_client

        def slow_client(*address):
            client = new_client(*address)
            connect = client.connect

            async def answered_late():
                try:
                    return await connect()
                finally:
                    window.host_edit.setText("192.0.2.1:8590")
            client.connect = answered_late
            return client
        window._new_client = slow_client
        await run_slot(window.on_connect)
        assert window.client is None
        assert window.pair_code_edit.isHidden() and window.connect_btn.text() == "Connect"

    player(scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("answer", ["paired", "wrong code", "no answer"])
def test_a_late_answer_does_not_connect_or_ask_beside_another_address(player, monkeypatch, answer):
    async def scenario(window, server, pairing, errors):
        await run_slot(window.on_connect)
        window.pair_code_edit.setText(pairing.open_code() if answer == "paired" else "12")

        async def answered_late(*args):
            try:
                if answer == "no answer":
                    raise ConnectionError("could not reach the server")
                return await pair(*args)
            finally:
                window.host_edit.setText("192.0.2.1:8590")
                window.statusBar().clearMessage()

        async def connect(_client):
            pytest.fail("connected although another address was entered")
        monkeypatch.setattr(main_window_module, "pair", answered_late)
        monkeypatch.setattr(main_window_module.RelayClient, "connect", connect)
        await run_slot(window.on_connect)
        assert window.client is None and not window.host_edit.isHidden()
        assert window.statusBar().currentMessage() == "" and errors == []
        # The code is used up, so what it gave is kept for the server that gave it.
        saved = window.credentials.get("127.0.0.1", server.port)
        assert (saved is not None) is (answer == "paired")
        assert window.credentials.get("192.0.2.1", 8590) is None

    player(scenario)


# Bugs caught: 0, False positives: 0
def test_a_code_that_worked_is_not_sent_again(player, tmp_path):
    async def scenario(window, _server, pairing, errors):
        (tmp_path / "file").write_text("in the way")
        window.credentials = CredentialStore(tmp_path / "file" / "credentials.json")
        await run_slot(window.on_connect)
        window.pair_code_edit.setText(pairing.open_code())
        new_client = window._new_client

        def unlucky_client(*address):
            client = new_client(*address)

            async def dropped():
                raise ConnectionError("dropped")
            client.connect = dropped
            return client
        window._new_client = unlucky_client
        await run_slot(window.on_connect)
        assert [error[0] for error in errors] == ["Connection failed"]
        assert window.pair_code_edit.isHidden() and window.connect_btn.isEnabled()
        window._new_client = new_client
        await run_slot(window.on_connect)  # with the credential, though it could not be saved
        assert window.client is not None and len(pairing.devices()) == 1

    player(scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("playing", [False, True], ids=["idle", "playing"])
def test_a_revoked_player_asks_for_a_code_by_itself(player, monkeypatch, playing):
    monkeypatch.setattr(server_module, "PAIRING_CHECK_S", 0.2)

    async def pair_and_play(window, pairing):
        window.pair_code_edit.setText(pairing.open_code())
        await run_slot(window.on_connect)
        if playing:
            await window._start_session("film.mkv", "server_file")
            async with asyncio.timeout(20):
                while window._position_s < 0.3:
                    await asyncio.sleep(0.05)

    async def scenario(window, _server, pairing, errors):
        await run_slot(window.on_connect)
        await pair_and_play(window, pairing)
        assert errors == []
        pairing.revoke(pairing.devices()[0].id)
        async with asyncio.timeout(20):
            while window.pair_code_edit.isHidden():
                await asyncio.sleep(0.05)
        assert window.client is None and window.connect_btn.text() == "Pair"
        assert len(errors) == playing  # only that the playback ended
        await pair_and_play(window, pairing)
        assert window.client is not None and len(errors) == playing

    player(scenario)


# Bugs caught: 0, False positives: 0
def test_audio_from_the_servers_file_plays_with_the_credential(player, monkeypatch):
    # The server cannot put the audio into its stream: mpv fetches the file.
    def unusable(_path):
        raise ValueError("no auxiliary tracks today")
    monkeypatch.setattr(session_module, "AuxiliaryTrack", unusable)

    async def scenario(window, server, pairing, errors):
        await run_slot(window.on_connect)
        window.pair_code_edit.setText(pairing.open_code())
        await run_slot(window.on_connect)
        messages = []
        window.player.log_message.connect(lambda *args: messages.append(" ".join(args)))
        window.player.mpv["http-header-fields"] = ["X-Own: 1"]
        await window._start_session("film.mkv", "server_file")
        async with asyncio.timeout(20):
            while window._position_s < 1:
                await asyncio.sleep(0.05)
        assert window.client.session.aux_tracks == "external"
        assert window.player._source_path == f"http://127.0.0.1:{server.port}/media/film.mkv"
        assert any(track["type"] == "audio" and track.get("external")
                   for track in window.player.mpv.track_list)
        # What a script or a key binding opens next gets no credential.
        assert window.player.mpv["http-header-fields"] == ["X-Own: 1"]
        assert errors == []
        assert not any(window.client.credential in message for message in messages)

    player(scenario)


# Bugs caught: 0, False positives: 0
def test_audio_that_waited_for_its_turn_is_not_added_after_another_seek(player, monkeypatch):
    def unusable(_path):
        raise ValueError("no auxiliary tracks today")
    monkeypatch.setattr(session_module, "AuxiliaryTrack", unusable)

    async def scenario(window, _server, pairing, errors):
        await run_slot(window.on_connect)
        window.pair_code_edit.setText(pairing.open_code())
        await run_slot(window.on_connect)
        view = window.player
        async with asyncio.timeout(30):
            await window._start_session("film.mkv", "server_file")
            while window._position_s < 1:
                await asyncio.sleep(0.05)
            added, command = [], type(view.mpv).command

            def counted(mpv, name, *args, **kwargs):
                if name == "audio-add":
                    added.append(args)
                return command(mpv, name, *args, **kwargs)
            monkeypatch.setattr(type(view.mpv), "command", counted)
            with view._http_headers_lock:  # as while mpv opens a file that is slow
                for waiting, target in enumerate((3, 5), 1):
                    await window._seek_to_seconds(target, allow_cache=False)
                    while sum(thread.name.startswith("mpv-external-media-")
                              for thread in threading.enumerate()) < waiting:
                        await asyncio.sleep(0.05)
            while window._position_s < 5.5:
                await asyncio.sleep(0.05)
        assert len(added) == 1 and errors == []

    player(scenario)
