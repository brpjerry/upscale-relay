"""Forward seeks inside mpv's demuxer cache stay on the current relay epoch.

When a seek target lies strictly ahead of playback inside mpv's reported
``seekable-ranges`` (and no display remap is needed), the desktop player seeks
within mpv's cache instead of retiring the stream and starting a new server
epoch. Seeks outside the range — backward, inside an evicted GOP gap, past the
cached tail, or for a display change — fall back to a relay-protocol seek.
"""

from __future__ import annotations

import asyncio
from fractions import Fraction
import math
import os
import time
from pathlib import Path

import av
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from relay_client_core.buffering import cached_forward_seek_possible
from relay_client_core.client import DisplayTarget
from ports import free_port_pair

try:
    from test_desktop_features_gui import LifecycleClient, setup_lifecycle
    from test_server_library_gui import window  # noqa: F401
except (pytest.skip.Exception, ImportError):
    LifecycleClient = None
    setup_lifecycle = None

    @pytest.fixture()
    def window():
        pytest.skip("PySide6/GUI dependencies not installed")


# Bugs caught: 0, False positives: 0
def test_cached_forward_seek_possible_checks_direction_ranges_and_bounds():
    live = {
        "seekable-ranges": [{"start": 10.0, "end": 40.0}],
        "cache-end": 48.0,
        "eof": False,
        "eof-cached": False,
    }
    # Strictly forward and inside [start, min(end, cache-end)).
    assert cached_forward_seek_possible(10.0, 2.0, live) is True
    assert cached_forward_seek_possible(25.0, 2.0, live) is True
    assert cached_forward_seek_possible(39.9, 2.0, live) is True
    # Backward or same position is never handled by forward-only cache seek.
    assert cached_forward_seek_possible(10.0, 10.0, live) is False
    assert cached_forward_seek_possible(12.0, 15.0, live) is False
    # Gap before the first cached keyframe (evicted GOP).
    assert cached_forward_seek_possible(7.0, 2.0, live) is False
    # At or past seekable end (even when cache-end extends further) on a live stream.
    assert cached_forward_seek_possible(40.0, 2.0, live) is False
    assert cached_forward_seek_possible(44.0, 2.0, live) is False

    # Audio can push range.end slightly past video cache-end: clamp to cache-end.
    at_eof = {
        "seekable-ranges": [{"start": 10.0, "end": 89.98}],
        "cache-end": 89.95,
        "eof": True,
        "eof-cached": True,
    }
    assert cached_forward_seek_possible(89.95, 2.0, at_eof) is True
    assert cached_forward_seek_possible(89.97, 2.0, at_eof) is False

    # Multiple ranges and malformed/non-finite inputs.
    multi = {
        "seekable-ranges": [
            {"start": 5.0, "end": 12.0},
            {"start": 20.0, "end": 30.0},
        ],
        "cache-end": 30.0,
        "eof": False,
    }
    assert cached_forward_seek_possible(25.0, 15.0, multi) is True
    assert cached_forward_seek_possible(16.0, 15.0, multi) is False
    for bad_state in (None, {}, {"seekable-ranges": []}, {"seekable-ranges": [{"start": "a", "end": 10}]}):
        assert cached_forward_seek_possible(15.0, 2.0, bad_state) is False
    for bad_num in (None, True, False, math.nan, math.inf, -math.inf):
        assert cached_forward_seek_possible(15.0, bad_num, live) is False
        assert cached_forward_seek_possible(bad_num, 2.0, live) is False


def _make_live_window(tmp_path: Path, scope: str):
    pytest.importorskip("PySide6")
    pytest.importorskip("qasync")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from desktop_client.main_window import MainWindow
    from desktop_client.options import DesktopOptions

    app = QApplication.instance() or QApplication([])
    QSettings("upscale-relay", scope).clear()
    win = MainWindow(options=DesktopOptions(
        headless=True, no_hwdec=True,
        settings_scope=scope, log_root=tmp_path / "logs", discovery=False,
    ))
    return app, win


# Bugs caught: 0, False positives: 0
def test_window_uses_cached_forward_seek_and_falls_back_when_needed(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    cached_results: list[bool] = []
    cached_calls: list[float] = []

    async def seek_cached_forward(target_s: float) -> bool:
        cached_calls.append(target_s)
        return cached_results.pop(0)

    class RecordingClient(LifecycleClient):
        async def open_session(self, config):
            session = await super().open_session(config)
            session.display_target = config.display_target
            return session

        async def seek(self, pts, display_target=None):
            events.append(("client_seek", pts, display_target))
            if display_target is not None:
                self.session.display_target = display_target

    monkeypatch.setattr(window.player, "seek_cached_forward", seek_cached_forward, raising=False)
    monkeypatch.setattr(window.player, "prepare_seek", lambda t: events.append(("prepare_seek", t)), raising=False)
    window.client = RecordingClient(events)
    current_target = DisplayTarget("sdr", None, 80)
    monkeypatch.setattr(window.player, "display_target", lambda: current_target, raising=False)

    async def scenario():
        nonlocal current_target
        await window._start_session("film.mkv", "server_file")
        events.clear()

        # 1) Cache hit: no prepare_seek and no server seek.
        cached_results.append(True)
        await window._seek_to_seconds(20.0)
        assert cached_calls == [20.0]
        assert events == []
        assert window._pending_seek_s == 20.0

        # 2) Cache miss: falls through to prepare_seek + client.seek.
        cached_results.append(False)
        await window._seek_to_seconds(5.0)
        assert cached_calls == [20.0, 5.0]
        assert ("prepare_seek", 5.0) in events
        assert any(e[0] == "client_seek" and e[1] == 5000 for e in events)
        events.clear()

        # 3) Same transfer with a different peak/SDR white still uses the cache
        # (the server only remaps when transfer changes, PROTOCOL §3.6).
        current_target = DisplayTarget("sdr", None, 120)
        cached_results.append(True)
        await window._seek_to_seconds(25.0)
        assert cached_calls == [20.0, 5.0, 25.0]
        assert events == []

        # 4) Display-transfer change bypasses the cache so the server remaps.
        current_target = DisplayTarget("pq", 1107, 203)
        await window._seek_to_seconds(30.0)
        assert cached_calls == [20.0, 5.0, 25.0]  # cache was not consulted
        assert any(
            e[0] == "client_seek" and e[1] == 30000 and e[2] == DisplayTarget("pq", 1107, 203)
            for e in events
        )
        events.clear()

        # 5) Explicit allow_cache=False (used by _reload_for_hdr_surface) bypasses cache.
        await window._seek_to_seconds(35.0, announce=False, allow_cache=False)
        assert cached_calls == [20.0, 5.0, 25.0]
        assert any(e[0] == "client_seek" and e[1] == 35000 for e in events)
        assert not errors

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_superseded_cached_seek_does_not_fall_back_to_stale_relay_seek(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    gate = asyncio.Event()

    async def seek_cached_forward(target_s: float) -> bool:
        if target_s == 15.0:
            await gate.wait()
            return False  # rejected after a newer seek arrived
        return True

    class RecordingClient(LifecycleClient):
        async def seek(self, pts, display_target=None):
            events.append(("client_seek", pts))

    monkeypatch.setattr(window.player, "seek_cached_forward", seek_cached_forward, raising=False)
    monkeypatch.setattr(window.player, "prepare_seek", lambda t: events.append(("prepare_seek", t)), raising=False)
    window.client = RecordingClient(events)

    async def scenario():
        await window._start_session("film.mkv", "server_file")
        events.clear()
        first = asyncio.create_task(window._seek_to_seconds(15.0))
        await asyncio.sleep(0)
        await window._seek_to_seconds(25.0)
        gate.set()
        await first
        assert events == []
        assert window._pending_seek_s == 25.0

        # A teardown while a cached seek is still pending also suppresses fallback.
        gate.clear()
        pending = asyncio.create_task(window._seek_to_seconds(15.0))
        await asyncio.sleep(0)
        await window._teardown_impl()
        gate.set()
        await pending
        assert not any(e[0] in ("prepare_seek", "client_seek") for e in events)
        assert not errors

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_player_cached_seek_confirms_seek_event_tracks_floor_and_times_out_cleanly():
    pytest.importorskip("PySide6")
    pytest.importorskip("mpv")
    from types import SimpleNamespace
    from desktop_client.mpv_view import MpvPlayerView

    emitted_positions: list[float] = []
    commands: list[tuple] = []

    class FakeMpv:
        def __init__(self, emit_seek: bool):
            self.emit_seek = emit_seek

        def command(self, *args):
            commands.append(args)
            if self.emit_seek:
                asyncio.get_running_loop().call_soon(player._on_seek_started, player._load_generation)

    player = SimpleNamespace(
        _local_playback=False,
        _epoch_released=True,
        _reloading=False,
        _buffer=object(),
        _transport_failed=False,
        _load_generation=1,
        _accept_playback_restart=True,
        _restart_seen=True,
        _cached_seek_waiter=None,
        _cached_seek_floor=None,
        _cached_seek_t=0.0,
        _CACHED_SEEK_CONFIRM_S=0.05,
        _observed={
            "time-pos": 2.0,
            "seeking": False,
            "demuxer-cache-state": {
                "seekable-ranges": [{"start": 10.0, "end": 50.0}],
                "cache-end": 50.0,
                "eof": False,
            },
        },
        mpv=FakeMpv(emit_seek=True),
        position_changed=SimpleNamespace(emit=emitted_positions.append),
    )
    player._observation = lambda name, default=None: MpvPlayerView._observation(player, name, default)
    player._can_cached_forward_seek = lambda t: MpvPlayerView._can_cached_forward_seek(player, t)
    player._on_seek_started = lambda g: MpvPlayerView._on_seek_started(player, g)
    player._on_playback_restarted = lambda g: MpvPlayerView._on_playback_restarted(player, g)

    async def scenario():
        # 1) Accepted cached seek confirms via MPV_EVENT_SEEK and sets floor.
        assert await MpvPlayerView.seek_cached_forward(player, 20.0) is True
        assert commands == [("seek", 20.0, "absolute+exact")]
        assert player._cached_seek_floor == 20.0

        # 2) While time-pos is still stale (2.0), seeking back behind the floor (15.0) is rejected immediately.
        assert await MpvPlayerView.seek_cached_forward(player, 15.0) is False
        assert len(commands) == 1

        # 3) Playback restart clears the floor and publishes the landed position immediately.
        player._observed["time-pos"] = 20.0
        player._on_playback_restarted(1)
        assert player._cached_seek_floor is None
        assert emitted_positions == [20.0]

        # 4) If mpv ignores the seek (boundary race, no MPV_EVENT_SEEK), it times out and returns False.
        player.mpv = FakeMpv(emit_seek=False)
        assert await MpvPlayerView.seek_cached_forward(player, 30.0) is False
        assert player._cached_seek_waiter is None
        assert player._cached_seek_floor is None

    asyncio.run(scenario())


def _make_av_sample(path: Path, duration_s: int = 60, fps: int = 24) -> None:
    sample_rate = 48_000
    frames = duration_s * fps
    with av.open(str(path), "w") as container:
        video = container.add_stream(
            "libx264", rate=Fraction(fps, 1), options={"crf": "23", "preset": "ultrafast"},
        )
        video.width, video.height, video.pix_fmt = 160, 90, "yuv420p"
        audio = container.add_stream("aac", rate=sample_rate)
        audio.layout = "stereo"
        audio_samples = 0
        for index in range(frames):
            image = np.zeros((90, 160, 3), dtype=np.uint8)
            image[..., index % 3] = (index * 7) % 255
            frame = av.VideoFrame.from_ndarray(image, format="rgb24").reformat(format="yuv420p")
            frame.pts = index
            frame.time_base = Fraction(1, fps)
            for packet in video.encode(frame):
                container.mux(packet)
            target_samples = (index + 1) * sample_rate // fps
            while audio_samples < target_samples:
                t = np.arange(audio_samples, audio_samples + 1024, dtype=np.float32)
                tone = (0.05 * np.sin(t * (2 * np.pi * 440 / sample_rate))).astype(np.float32)
                af = av.AudioFrame.from_ndarray(np.stack((tone, tone)), format="fltp", layout="stereo")
                af.sample_rate = sample_rate
                af.pts = audio_samples
                af.time_base = Fraction(1, sample_rate)
                for packet in audio.encode(af):
                    container.mux(packet)
                audio_samples += 1024
        for packet in video.encode(None):
            container.mux(packet)
        for packet in audio.encode(None):
            container.mux(packet)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("source", ["uplink", "server_file"])
def test_cached_forward_seek_keeps_epoch_and_cache_across_play_and_pause(tmp_path, monkeypatch, source):
    pytest.importorskip("PySide6")
    pytest.importorskip("qasync")
    pytest.importorskip("mpv")
    from relay_server.server import RelayServer
    from qt_helpers import playback_loop, run_slot

    src = tmp_path / "av.mkv"
    _make_av_sample(src, duration_s=60, fps=24)
    app, window = _make_live_window(tmp_path, f"test-cached-seek-live-{source}")
    monkeypatch.setattr(window, "_display_pixels", lambda: (160, 90))
    errors = []
    monkeypatch.setattr(window, "_error", lambda *args: errors.append(args))
    window.settings.quality_tier = "lossless-ffv1"
    window.show()
    path = str(src) if source == "uplink" else src.name

    async def wait_for(predicate, timeout=20.0):
        async with asyncio.timeout(timeout):
            while not predicate():
                assert not errors, errors
                await asyncio.sleep(0.05)

    async def scenario():
        server = RelayServer(str(tmp_path / "models"), free_port_pair(), library_root=str(tmp_path))
        await server.start()
        try:
            window.host_edit.setText(f"127.0.0.1:{server.port}")
            await run_slot(window.on_connect)
            await window._start_session(path, source)
            await wait_for(lambda: (
                window.player._epoch_released
                and isinstance(window.player._observation("demuxer-cache-state"), dict)
                and (window.player._observation("demuxer-cache-state").get("cache-end") or 0) >= 35.0
            ))
            initial_epoch = window.client.epoch
            # 1) Playing forward seek inside cache: epoch does not change, cache remains.
            await window._seek_to_seconds(12.0)
            assert window.client.epoch == initial_epoch
            await wait_for(lambda: window._pending_seek_s is None and window._position_s >= 11.5)
            state = window.player._observation("demuxer-cache-state") or {}
            assert (state.get("cache-end") or 0) >= 35.0
            assert not window._paused and not window.player.mpv.pause

            # 2) Paused forward seek inside cache: stays paused on the same epoch.
            await run_slot(window.on_play_pause)
            await wait_for(lambda: window.player.mpv.pause is True)
            await window._seek_to_seconds(25.0)
            assert window.client.epoch == initial_epoch
            await wait_for(lambda: window._pending_seek_s is None and abs(window._position_s - 25.0) < 1.0)
            assert window._paused and window.player.mpv.pause

            # 3) Backward seek falls back to a relay-protocol seek (new epoch).
            await window._seek_to_seconds(5.0)
            assert window.client.epoch == initial_epoch + 1
            await wait_for(lambda: window._pending_seek_s is None and abs(window._position_s - 5.0) < 1.0)
            assert window._paused and window.player.mpv.pause
            assert not errors
            await run_slot(window.on_stop)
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

    try:
        with playback_loop(app) as loop:
            loop.run_until_complete(scenario())
    finally:
        window._close_ready = True
        window.player._free_render_ctx()
        window.player.mpv.terminate()
        window.close()


# Bugs caught: 0, False positives: 0
def test_cached_forward_seek_wakes_backpressure_and_extends_live_cache(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    pytest.importorskip("qasync")
    pytest.importorskip("mpv")
    import desktop_client.mpv_view as mv
    import relay_server.pipeline as server_pipeline
    from relay_server.server import RelayServer
    from qt_helpers import playback_loop, run_slot

    src = tmp_path / "live.mkv"
    _make_av_sample(src, duration_s=90, fps=24)
    app, window = _make_live_window(tmp_path, "test-cached-seek-refill")
    monkeypatch.setattr(window, "_display_pixels", lambda: (160, 90))
    # Cap the server buffer target at 20 s and throttle emission slightly so the
    # pipeline pauses on backpressure well before EOF.
    monkeypatch.setattr(window, "_cache_target_estimate_ms", lambda: 20_000)
    monkeypatch.setattr(mv, "cache_target_ms", lambda *_a, **_k: 20_000)
    orig_init = server_pipeline.Pipeline.__init__

    def throttled_init(self, *args, **kwargs):
        args = list(args)
        if len(args) > 4:
            emit = args[4]
            args[4] = lambda pkt: (time.sleep(0.002) if not pkt.eos else None, emit(pkt))[1]
        elif "emit" in kwargs:
            emit = kwargs["emit"]
            kwargs["emit"] = lambda pkt: (time.sleep(0.002) if not pkt.eos else None, emit(pkt))[1]
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(server_pipeline.Pipeline, "__init__", throttled_init)
    errors = []
    monkeypatch.setattr(window, "_error", lambda *args: errors.append(args))
    window.settings.quality_tier = "lossless-ffv1"
    window.show()

    async def wait_for(predicate, timeout=20.0):
        async with asyncio.timeout(timeout):
            while not predicate():
                assert not errors, errors
                await asyncio.sleep(0.05)

    async def scenario():
        server = RelayServer(str(tmp_path / "models"), free_port_pair(), library_root=str(tmp_path))
        await server.start()
        try:
            window.host_edit.setText(f"127.0.0.1:{server.port}")
            await run_slot(window.on_connect)
            await window._start_session(src.name, "server_file")
            live = next(iter(server.sessions.values()))
            await wait_for(lambda: (
                window.player._epoch_released
                and live.pipeline is not None
                and live.pipeline.stats.paused_for_backpressure
                and isinstance(window.player._observation("demuxer-cache-state"), dict)
                and bool(window.player._observation("demuxer-cache-state").get("seekable-ranges"))
            ))
            state = window.player._observation("demuxer-cache-state")
            assert not state.get("eof")
            old_end = state["cache-end"]
            range_end = state["seekable-ranges"][0]["end"]
            target = min(range_end, old_end) - 2.0
            initial_epoch = window.client.epoch

            # Seek near the cached tail on the live stream: stays on the same
            # epoch, drains buffered_ms below 20 s, wakes backpressure, and
            # extends cache-end past old_end.
            await window._seek_to_seconds(target)
            assert window.client.epoch == initial_epoch
            await wait_for(lambda: window._pending_seek_s is None and window._position_s >= target - 1.0)
            await wait_for(lambda: (
                (window.player._observation("demuxer-cache-state") or {}).get("cache-end", 0) > old_end + 5.0
            ))
            assert window.client.epoch == initial_epoch
            assert not errors
            await run_slot(window.on_stop)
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

    try:
        with playback_loop(app) as loop:
            loop.run_until_complete(scenario())
    finally:
        window._close_ready = True
        window.player._free_render_ctx()
        window.player.mpv.terminate()
        window.close()
