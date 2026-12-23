"""The player goes on by itself after the connection that carries its video was lost.

Real server, real client core and real (headless) mpv; only the media
connections pass through a proxy that can cut them (docs/PROTOCOL.md §1.3).
"""
import asyncio
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("qasync")
pytest.importorskip("mpv")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

import desktop_client.mpv_view as mpv_view
import relay_client_core.client as client_module
from desktop_client.main_window import _REATTACHING_NOTE, MainWindow
from desktop_client.options import DesktopOptions
from media_proxy import MediaProxy
from ports import free_port_pair
from qt_helpers import playback_loop, run_slot
from relay_media.demux import VideoTrack
from relay_server.pipeline import Pipeline
from relay_server.server import RelayServer
from relay_server.session import Session
from upscale_cli.sample import make_sample


async def _until(predicate, limit: float = 20):
    async with asyncio.timeout(limit):
        while not predicate():
            await asyncio.sleep(0.05)


@pytest.fixture
def play(tmp_path, monkeypatch):
    """Run a scenario(window, proxy, errors) while a 5-minute file plays."""
    source = tmp_path / "a.mkv"
    make_sample(str(source), frames=3000, width=64, height=64, fps=10)
    app = QApplication.instance() or QApplication([])
    scope = "test-desktop-media-reattach"
    QSettings("upscale-relay", scope).clear()
    window = MainWindow(options=DesktopOptions(
        headless=True, no_hwdec=True, settings_scope=scope, log_root=tmp_path / "logs", discovery=False))
    monkeypatch.setattr(window, "_display_pixels", lambda: (64, 64))
    monkeypatch.setattr(client_module, "RESUME_RETRY_DELAYS_S", (0.2, 0.4))
    monkeypatch.setattr(client_module, "RESUME_RETRY_MAX_S", 0.5)
    # Nothing is missing once all of a video has arrived, and all of this one
    # would at once: buffer as little of it as of a real one, and encode it at
    # ten times its speed instead of in one go.
    monkeypatch.setattr(mpv_view, "cache_target_ms", lambda *_args: 5_000)
    send = Pipeline._flush_chunk

    def paced(self, *args, **kwargs):
        time.sleep(0.01)
        return send(self, *args, **kwargs)
    monkeypatch.setattr(Pipeline, "_flush_chunk", paced)
    errors = []
    monkeypatch.setattr(window, "_error", lambda *args: errors.append(args))
    window.settings.quality_tier = "lossless-ffv1"
    window.show()

    async def run(kind, scenario):
        server = RelayServer("models", free_port_pair(), library_root=str(tmp_path))
        await server.start()
        proxy = MediaProxy(server.media_port)
        await proxy.start()
        # session_opened names the proxy instead of the server's own port.
        monkeypatch.setattr(Session, "media_port", property(lambda self: proxy.port, lambda *_: None))
        try:
            window.host_edit.setText(f"127.0.0.1:{server.port}")
            await run_slot(window.on_connect)
            await window._start_session("a.mkv" if kind == "server_file" else str(source), kind)
            await _until(lambda: window._position_s > 1)
            await scenario(window, proxy, errors)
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
            await proxy.stop()
            await server.stop()

    def start(kind, scenario):
        with playback_loop(app) as loop:
            loop.run_until_complete(run(kind, scenario))

    yield start
    window._close_ready = True
    window.player._free_render_ctx()
    window.player.mpv.terminate()
    window.close()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("kind,lost", [
    ("uplink", ["uplink"]), ("uplink", ["downlink"]), ("uplink", []), ("server_file", []),
], ids=["upload", "download", "both", "library-download"])
def test_playback_goes_on_near_the_same_position(play, kind, lost):
    async def scenario(window, proxy, errors):
        client, session_id = window.client, window.client.session.session_id
        await window._seek_to_seconds(60)
        await _until(lambda: window._pending_seek_s is None and window._position_s > 60.5)
        proxy.cut(*lost)
        await _until(lambda: client.reattaching)
        cut_at, epoch = window._position_s, client.epoch
        await _until(lambda: window.video_notice.shown)  # it says so, and asks for nothing
        assert window.video_notice.text() == _REATTACHING_NOTE
        await _until(lambda: window._position_s > cut_at + 1.5)  # the buffer plays on
        reached = window._position_s
        await proxy.start()
        await _until(lambda: client.epoch == epoch + 1 and window._pending_seek_s is None)
        assert reached - 0.5 <= window._position_s <= cut_at + 6
        went_on = window._position_s
        await _until(lambda: window._position_s > went_on + 1)
        assert not window.video_notice.shown and errors == []
        assert window.client is client and client.session.session_id == session_id
        await run_slot(window.on_stop)
        assert errors == []

    play(kind, scenario)


# Bugs caught: 0, False positives: 0
def test_playback_goes_on_after_the_connection_went_silent(play, monkeypatch):
    monkeypatch.setattr(client_module, "MEDIA_SILENCE_S", 2.0)

    async def scenario(window, proxy, errors):
        client = window.client
        await window._seek_to_seconds(60)
        await _until(lambda: window._pending_seek_s is None and window._position_s > 60.5)
        await run_slot(window.on_play_pause)
        await _until(lambda: client.state == "paused")
        proxy.freeze()
        await asyncio.sleep(4)  # paused: nothing is missing
        assert not client.reattaching and client.epoch == 1 and not client.starved
        await run_slot(window.on_play_pause)
        await _until(lambda: client.epoch == 2 and window._pending_seek_s is None)
        went_on = window._position_s
        assert went_on > 60  # after what was buffered had played
        await _until(lambda: window._position_s > went_on + 1)
        assert errors == []

    play("server_file", scenario)


# Bugs caught: 0, False positives: 0
def test_a_slow_audio_file_is_not_taken_for_a_silent_connection(play, monkeypatch):
    import mpv
    monkeypatch.setattr(client_module, "MEDIA_SILENCE_S", 1.0)
    opened, command, added = VideoTrack.__init__, mpv.MPV.command, []

    def with_audio(self, *args, **kwargs):
        opened(self, *args, **kwargs)
        self.has_audio_tracks = self.has_auxiliary_tracks = True
    monkeypatch.setattr(VideoTrack, "__init__", with_audio)

    def slow(self, name, *args):
        if name != "audio-add":
            return command(self, name, *args)
        time.sleep(4)  # a sleeping disk; the server fills the buffer meanwhile, and holds
        added.append(args)
    monkeypatch.setattr(mpv.MPV, "command", slow)

    async def scenario(window, proxy, errors):
        assert len(added) == 1 and window.client.epoch == 0  # it plays, from the first try
        assert proxy.accepted == 2 and errors == []

    play("uplink", scenario)


# Bugs caught: 0, False positives: 0
def test_playback_ends_with_the_reason_and_keeps_the_position(play, monkeypatch):
    monkeypatch.setattr(client_module, "MEDIA_REATTACH_S", 1.0)

    async def scenario(window, proxy, errors):
        await window._seek_to_seconds(60)
        await _until(lambda: window._pending_seek_s is None and window._position_s > 60.5)
        proxy.cut()
        await _until(lambda: errors)
        title, message = errors[0]
        assert title == "Playback failed" and "could not be restored" in message
        await _until(lambda: window._session_path is None and not window._transitioning)
        assert not window.video_notice.isVisible() and len(errors) == 1
        # Opening the video again goes on there.
        await proxy.start()
        await window._start_session("a.mkv", "server_file")
        await _until(lambda: window._pending_seek_s is None and window._position_s > 1)
        assert 59 <= window._position_s <= 66

    play("server_file", scenario)
