"""How the player says that a stream does not keep up (when: test_keep_up.py)."""
import asyncio
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("qasync")

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

import desktop_client.features as features
from desktop_client import keep_up
from desktop_client.playback_state import PlaybackTelemetry
from test_desktop_features_gui import setup_lifecycle
from test_desktop_theme import wait_until, window  # noqa: F401 - the fixture


class SlowStream:
    """A session whose video arrives at half speed, on a clock of its own."""

    def __init__(self, window, monkeypatch):
        self.window, self.now = window, 1000.0
        monkeypatch.setattr(features, "time", SimpleNamespace(monotonic=lambda: self.now))

    def play(self, seconds, rate=0.5):
        for tick in range(int(seconds * 2)):
            self.now += 0.5
            self.window._on_telemetry(PlaybackTelemetry(
                position=tick * 0.25, duration=1000.0, buffered_ms=0, mbps=1.0, dropped=0,
                drift=0.0, stable=True, received_s=self.now * rate, starved=tick % 8 < 4))


# Bugs caught: 0, False positives: 0
def test_the_message_appears_once_per_video_and_goes_away_by_itself(window, monkeypatch):
    setup_lifecycle(window, monkeypatch)
    window.show()
    window.activateWindow()
    stream = SlowStream(window, monkeypatch)
    notice = window.video_notice
    notice._timer.setInterval(300)

    async def scenario():
        await window._start_session("a.mkv", "server_file")
        focused = QApplication.focusWidget()
        stream.play(60)
        assert notice.shown and notice.isVisible()
        assert "smaller model" in notice.text() and "lower stream quality" in notice.text()
        # It asks for nothing: nothing to press, no focus taken, no window of
        # its own, and the mouse reaches the video under it.
        assert notice.findChildren(QPushButton) == [] and not notice.isWindow()
        assert QApplication.focusWidget() is focused
        assert window._root.childAt(notice.geometry().center()) is not notice

    window.settings.model = "Some-Model"
    window.model_combo.addItem("Some-Model")
    window.model_combo.setCurrentText("Some-Model")
    asyncio.run(scenario())
    assert wait_until(lambda: not notice.isVisible())

    async def again():
        # The same video with another setting, and after another video: said once.
        await window._restart_for_playback_setting()
        stream.play(120)
        assert not notice.shown
        await window._start_session("b.mkv", "server_file")
        stream.play(60)
        assert notice.shown
        await window._start_session("a.mkv", "server_file")
        assert not notice.isVisible()  # it spoke for the other video
        stream.play(120)
        assert not notice.shown

    asyncio.run(again())


# Bugs caught: 0, False positives: 0
def test_no_message_while_paused_or_playing_locally_or_without_the_server(window, monkeypatch):
    setup_lifecycle(window, monkeypatch)
    window.show()
    stream = SlowStream(window, monkeypatch)

    async def scenario():
        await window._start_session("a.mkv", "server_file")
        window._paused = True
        stream.play(120)
        window._paused = False
        window.client.connected = False  # being resumed, or lost: not slow
        stream.play(120)
        window.client.connected = True
        window._session_source = "local"
        stream.play(120)
        assert not window.video_notice.shown

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_the_message_waits_until_somebody_can_see_the_window(window, monkeypatch):
    setup_lifecycle(window, monkeypatch)
    stream = SlowStream(window, monkeypatch)
    exposed = False

    async def scenario():
        nonlocal exposed
        await window._start_session("a.mkv", "server_file")
        monkeypatch.setattr(window, "options", replace(window.options, headless=False))
        monkeypatch.setattr(window, "windowHandle", lambda: SimpleNamespace(isExposed=lambda: exposed))
        stream.play(120)
        assert not window.video_notice.shown
        exposed = True
        stream.play(10)
        assert window.video_notice.shown

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_lost_control_connection_starts_the_measurement_over(window, monkeypatch):
    setup_lifecycle(window, monkeypatch)
    window.show()
    stream = SlowStream(window, monkeypatch)

    async def scenario():
        await window._start_session("a.mkv", "server_file")
        stream.play(30)  # some stalls, the next one would be too many
        assert window._keep_up._rebuffers and not window.video_notice.shown
        window._on_control_resuming(window.client)
        stream.play(14)  # still connected when the player looks, or again already
        assert not window.video_notice.shown
        window.client.resuming = True  # connected for an attempt, in vain so far
        stream.play(120)
        assert not window.video_notice.shown

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("model,skipped,tier,advice", [
    ("Some-Model", False, "hevc-qp4", "A smaller model or a lower stream quality may help."),
    ("Some-Model", False, "hevc-qp18", "A smaller model or a lower stream quality may help."),
    ("Some-Model", False, "hevc-qp26", "A smaller model may help."),
    ("Some-Model", True, "lossless-hevc", "A lower stream quality may help."),
    ("passthrough", False, "lossless-ffv1", "A lower stream quality may help."),
    ("passthrough", False, "hevc-qp26", "Check the connection to the server."),
])
def test_the_message_only_suggests_what_can_be_changed(window, monkeypatch, model, skipped, tier, advice):
    from upscale_cli.encode import QUALITY_OPTIONS
    setup_lifecycle(window, monkeypatch)
    window._server_caps = {"quality_options": list(QUALITY_OPTIONS)}
    stream = SlowStream(window, monkeypatch)
    logged = []

    async def scenario():
        await window._start_session("a.mkv", "server_file")
        window.client.session = SimpleNamespace(
            session_id="s", model=model, model_skipped_by_bounds=skipped)
        window.settings.quality_tier = tier
        monkeypatch.setattr(window.client_log, "record", lambda event, **fields: logged.append((event, fields)))
        stream.play(60)

    asyncio.run(scenario())
    assert window.video_notice.text() == "Video arrives slower than it plays. " + advice
    assert [fields for event, fields in logged if event == "not_keeping_up"] == [
        {"model": model, "quality": tier}]


# Bugs caught: 0, False positives: 0
def test_the_message_stays_inside_a_narrow_video(window):
    window.resize(700, 500)
    window.show()
    window.video_notice.show_text("Some words that do not fit on one line of it. " * 4)
    assert wait_until(lambda: window.video_notice.geometry() == window.video_notice._geometry())
    place = window.video_notice.geometry()
    video = window.player.rect().translated(window.player.mapTo(window._root, QPoint(0, 0)))
    assert video.contains(place)
    assert place.height() > window.video_notice.fontMetrics().height() * 2  # wrapped, not cut


# Bugs caught: 0, False positives: 0
def test_a_server_slower_than_the_source_is_noticed_in_real_playback(tmp_path, monkeypatch):
    """Real server, client core and mpv; only the server's frames are slowed."""
    pytest.importorskip("mpv")
    from desktop_client.main_window import MainWindow
    from desktop_client.options import DesktopOptions
    from ports import free_port_pair
    from qt_helpers import playback_loop, run_slot
    from relay_server.pipeline import Pipeline
    from relay_server.server import RelayServer
    from upscale_cli.sample import make_sample
    import time

    for name, value in (("WARM_UP_S", 1.0), ("REBUFFER_SPREAD_S", 2.0), ("SLICE_S", 1.5)):
        monkeypatch.setattr(keep_up, name, value)
    send = Pipeline._flush_chunk

    def slowed(self, *args, **kwargs):
        time.sleep(0.2)  # at most 5 of the source's 10 frames a second
        return send(self, *args, **kwargs)
    monkeypatch.setattr(Pipeline, "_flush_chunk", slowed)
    source = tmp_path / "a.mkv"
    make_sample(str(source), frames=600, width=64, height=64, fps=10)
    app = QApplication.instance() or QApplication([])
    scope = "test-desktop-keep-up"
    QSettings("upscale-relay", scope).clear()
    slow = MainWindow(options=DesktopOptions(
        headless=True, no_hwdec=True, settings_scope=scope, log_root=tmp_path / "logs", discovery=False))
    monkeypatch.setattr(slow, "_display_pixels", lambda: (64, 64))
    errors = []
    monkeypatch.setattr(slow, "_error", lambda *args: errors.append(args))
    slow.settings.quality_tier = "lossless-ffv1"
    slow.show()

    async def scenario():
        server = RelayServer(str(tmp_path / "models"), free_port_pair())
        await server.start()
        try:
            slow.host_edit.setText(f"127.0.0.1:{server.port}")
            await run_slot(slow.on_connect)
            await slow._start_session(str(source), "uplink")
            async with asyncio.timeout(40):
                while not slow.video_notice.shown:
                    assert not errors, errors
                    await asyncio.sleep(0.05)
            assert "stream quality" in slow.video_notice.text()
            assert "model" not in slow.video_notice.text()  # passthrough runs none
            await run_slot(slow.on_stop)
            assert not slow.video_notice.isVisible()
        finally:
            slow._closing = True
            await slow._run_transition(slow._teardown_session)
            if slow.client:
                await slow.client.close()
                slow.client = None
            await slow.discovery.close()
            slow.client_log.close()
            slow.player.stop()
            await asyncio.sleep(0.2)
            await server.stop()

    try:
        with playback_loop(app) as loop:
            loop.run_until_complete(scenario())
    finally:
        slow._close_ready = True
        slow.player._free_render_ctx()
        slow.player.mpv.terminate()
        slow.close()
