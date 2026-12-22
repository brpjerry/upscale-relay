"""When the player says that the stream is not keeping up with playback, and how."""
import asyncio
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from desktop_client import keep_up
from desktop_client.keep_up import KeepUpMonitor

TICK_S = 0.5
PLAY_AGAIN_S = 1.0  # mpv's cache-pause-wait: refilled this far, it plays on


def play(monitor, rate, seconds, *, start=0.0, buffered=2.0, received=0.0):
    """Play a stream that arrives at ``rate(t)`` seconds of video per second,
    as the player does: dry, it waits for a second of video. Returns when the
    monitor spoke, or None, and the state to go on from."""
    now, starved = start, False
    while now < start + seconds:
        now += TICK_S
        arrived = rate(now) * TICK_S
        received += arrived
        buffered = min(30.0, buffered + arrived)  # the server holds at its target
        if not starved:
            buffered -= TICK_S
        if buffered <= 0:
            buffered, starved = 0.0, True
        elif buffered >= PLAY_AGAIN_S:
            starved = False
        if monitor.sample(now, received, starved):
            return now
    return None


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("rate", [0.05, 0.3, 0.6, 0.9])
def test_a_stream_that_stays_below_the_source_rate_is_reported(rate):
    spoke = play(KeepUpMonitor(), lambda t: rate, 180)
    assert spoke is not None
    assert spoke > 15  # not while the pipeline is still starting


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("pause_s", [2, 8, 15, 45])
@pytest.mark.parametrize("after", [1.0, 3.0])
def test_one_network_pause_is_not_reported(pause_s, after):
    # The buffer runs dry, and the server then sends at the source rate, or
    # catches up faster than it.
    assert play(KeepUpMonitor(), lambda t: 0.0 if 60 <= t < 60 + pause_s else after, 300) is None


# Bugs caught: 0, False positives: 0
def test_a_pause_that_empties_the_buffer_twice_is_still_one_pause():
    def rate(t):
        return 0.0 if 60 <= t < 66 or 68 <= t < 70 or 72 <= t < 74 else 2.0
    assert play(KeepUpMonitor(), rate, 200) is None


# Bugs caught: 0, False positives: 0
def test_a_slow_scene_that_the_buffer_carries_is_not_reported():
    assert play(KeepUpMonitor(), lambda t: 0.7 if 60 <= t < 120 else 1.5, 200, buffered=25.0) is None


# Bugs caught: 0, False positives: 0
def test_a_stream_that_keeps_stalling_is_reported_though_it_catches_up():
    # A second-long gap every ten seconds that a small buffer cannot carry.
    monitor = KeepUpMonitor()
    dry = (30.0, 45.0, 60.0)
    now, spoke = 0.0, None
    while now < 90 and spoke is None:
        now += TICK_S
        if monitor.sample(now, now, any(t <= now < t + 1 for t in dry)):
            spoke = now
    assert spoke == 60.0


# Bugs caught: 0, False positives: 0
def test_a_user_pause_and_a_seek_start_the_measurement_over():
    monitor = KeepUpMonitor()
    assert play(monitor, lambda t: 0.9, 40, buffered=30.0) is None
    monitor.pause()  # the server fills the buffer meanwhile, and then holds
    assert play(monitor, lambda t: 1.0, 60, start=100.0, buffered=30.0, received=80.0) is None
    assert play(monitor, lambda t: 0.5, 15, start=160.0, buffered=0.5, received=140.0) is None
    monitor.restart()
    # Dry right after a seek is the pipeline starting, not a slow server.
    assert play(monitor, lambda t: 0.5 if t < 212 else 2.0, 60, start=200.0, buffered=0.0) is None


# -- the message --------------------------------------------------------------

pytest.importorskip("PySide6")
pytest.importorskip("qasync")

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

import desktop_client.features as features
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
    monkeypatch.setattr(notice, "_HOLD_MS", 300)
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
