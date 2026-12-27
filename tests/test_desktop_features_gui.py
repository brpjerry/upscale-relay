"""Feature integration through the retained desktop trees and transport slots."""
import asyncio
from fractions import Fraction
from pathlib import Path, PureWindowsPath

import pytest
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent

import desktop_client.features as features
import desktop_client.main_window as main_window
from desktop_client.playback_state import PlaybackSnapshot
from qt_helpers import run_slot
from test_server_library_gui import window, FakeSessionClient, FakeLibraryClient


class LifecycleClient(FakeSessionClient):
    def __init__(self, events, host="media-server", port=8590):
        super().__init__()
        self.events = events
        self.host, self.port = host, port
        self.session = None
        self.epoch = 0
    async def connect(self):
        return {"server_name": "test", "models": [{"name": "passthrough"}]}
    async def open_session(self, config):
        self.events.append(("open", config.path, config.fit_mode))
        session = await super().open_session(config)
        session.duration_s = 1000
        return session
    async def seek(self, pts):
        self.epoch += 1
        self.events.append(("seek", pts))
    async def start_uplink(self):
        self.events.append(("uplink", 0))
    async def play(self):
        self.events.append(("play",))
    async def pause(self):
        self.events.append(("pause",))
    async def teardown(self):
        self.events.append(("closed",))
        self.session = None
    async def close(self):
        await self.teardown()


def setup_lifecycle(window, monkeypatch):
    events = []
    window.client = LifecycleClient(events)
    monkeypatch.setattr(main_window, "RelayClient", lambda host, port: LifecycleClient(events, host, port))
    errors = []
    monkeypatch.setattr(window, "_error", lambda *args: errors.append(args))
    return events, errors


def test_resume_seeks_before_first_load_and_does_not_start_zero_uplink(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    key = window._key_for("server_file", "show.mkv")
    window.history.save(key, 123, 1000)
    original = window.player.start
    def start(*args, **kwargs):
        events.append(("player",))
        return original(*args, **kwargs)
    monkeypatch.setattr(window.player, "start", start)
    async def scenario():
        await window._start_session("show.mkv", "server_file")
        assert events.index(("seek", 123000)) < events.index(("player",)) < events.index(("play",))
        assert ("uplink", 0) not in events
        assert window._pending_seek_s == 123
        window._on_position(0)
        assert window._position_s == 123
        window._on_position(123.1)
        assert window._pending_seek_s is None
        assert not errors
    asyncio.run(scenario())


def test_restart_preserves_pause_tracks_delays_and_latest_settings(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    async def scenario():
        await window._start_session("show.mkv", "server_file")
        window._position_s = 234.5
        window._paused = True
        window.audio_delay.setValue(0.3)
        window.sub_delay.setValue(-0.2)
        monkeypatch.setattr(window.player, "track_choices", lambda: {"sub": None, "audio": {"type": "audio", "lang": "ja"}}, raising=False)
        first = asyncio.create_task(window._restart_for_playback_setting())
        await asyncio.sleep(0)
        # A pause change during a queued restart remains the caller's intent.
        await run_slot(window.on_play_pause)
        window.fit_combo.blockSignals(True)
        window.fit_combo.setCurrentIndex(1)
        window.fit_combo.blockSignals(False)
        second = asyncio.create_task(window._restart_for_playback_setting())
        await asyncio.gather(first, second)
        assert [e for e in events if e[0] == "open"] == [("open", "show.mkv", "fit"), ("open", "show.mkv", "cover")]
        assert ("seek", 234500) in events
        assert not window.player.paused
        assert window.player.remembered_tracks["sub"] is None
        assert window.audio_delay.value() == 0.3
        assert window.sub_delay.value() == -0.2
        assert not errors
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 2
@pytest.mark.parametrize("confirms", [True, False])
def test_cache_size_sets_the_player_and_the_opening_buffer_target(window, monkeypatch, confirms):
    events, errors = setup_lifecycle(window, monkeypatch)
    opened, sizes = [], []
    class Client(LifecycleClient):
        async def open_session(self, config):
            opened.append(config.buffer_target_ms)
            session = await super().open_session(config)
            if confirms:  # a server that predates the field confirms nothing
                session.buffer_target_ms = config.buffer_target_ms
            return session
    monkeypatch.setattr(main_window, "RelayClient", lambda host, port: Client(events, host, port))
    monkeypatch.setattr(window.player, "set_cache_size", sizes.append, raising=False)
    async def scenario():
        # Connected the way the window connects, so it knows which server.
        await window._adopt_connected_client(Client(events), await Client(events).connect())
        await window._start_session("show.mkv", "server_file")
        # No quality bitrate known: 768 MiB at the 400 Mbps lossless guess.
        assert opened == [round(768 * 1024 * 1024 * 8 / 400_000)]
        hint = window.cache_size_hint.text()
        assert ("keeps only 10 s" in hint) is not confirms
        # A quality with an advertised bitrate opens with its length, and the
        # hint says which bitrate it assumed.
        window._server_caps["quality_options"] = [{"id": "hevc-qp18", "p95_mbps": 50}]
        window.tier_combo.addItem("HEVC ~50 Mbps", "hevc-qp18")
        window.tier_combo.setCurrentIndex(window.tier_combo.findData("hevc-qp18"))
        assert window._cache_target_estimate_ms() == round(768 * 1024 * 1024 * 8 / 50_000)
        window._show_cache_size_hint()
        if confirms:
            assert window.cache_size_hint.text() == (
                "Holds about 2 min at 50 Mbps. Actual length varies with the video.")
        # Resized while playing: the player follows at once and the server at
        # its next report, with no restart.
        window.cache_size_combo.setCurrentIndex(window.cache_size_combo.findData(2048))
        window.on_cache_size_changed(window.cache_size_combo.currentIndex())
        assert window.settings.cache_mib == 2048
        assert sizes == [2048]
        assert len(opened) == 1
        # Stopping reconnects with a new client to the same server: what its
        # session showed about the server still holds.
        first_client = window.client
        await run_slot(window.on_stop)
        assert window.client is not None and window.client is not first_client
        assert ("keeps only 10 s" in window.cache_size_hint.text()) is not confirms
        # Any other connection forgets it.
        await window._adopt_connected_client(Client(events), {"server_name": "test", "models": []})
        assert "keeps only 10 s" not in window.cache_size_hint.text()
        assert not errors
    asyncio.run(scenario())


def test_stop_supersedes_pending_open_without_late_player_load(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    async def scenario():
        started = asyncio.Event()
        client = window.client
        real_open = client.open_session
        async def slow(config):
            session = await real_open(config)
            started.set()
            await asyncio.Event().wait()
            return session
        client.open_session = slow
        opening = asyncio.create_task(window._start_session("show.mkv", "server_file"))
        await started.wait()
        await run_slot(window.on_stop)
        await opening
        assert ("closed",) in events
        assert window.player.started is None
        assert window._session_path is None
        assert not errors
    asyncio.run(scenario())


def test_history_ignores_previews_pending_seek_and_reload(window):
    window._session_source = "uplink"
    window._session_path = "/example.mkv"
    window._history_key = window._key_for("uplink", "/example.mkv")
    window._duration_s = 1000
    window._on_position(100)
    window._save_history()
    window._scrub_preview(800)
    window._on_position(101)
    assert "+700.0s" in window.pos_label.text()
    assert window._position_s == 101
    window._save_history()
    assert window.history.entries[window._history_key].position == 100
    window._cancel_scrub()
    window._arm_pending_seek(800)
    window._save_history()
    assert window.history.entries[window._history_key].position == 100
    window._pending_seek_s = None
    window._transitioning = True
    window._save_history()
    assert window.history.entries[window._history_key].position == 100


def test_scrub_release_seeks_once_cancel_sends_nothing_and_short_seeks_bound(window, monkeypatch):
    seeks = []
    async def seek(target, announce=True):
        seeks.append(target)
    monkeypatch.setattr(window, "_seek_to_seconds", seek)
    async def scenario():
        window._duration_s = 100
        window._position_s = 20
        window.seek_slider.setValue(700)
        window._scrub_preview(700)
        await run_slot(window.on_seek)
        assert seeks == [70]
        window.seek_slider.setSliderDown(True)
        window._scrub_preview(500)
        window.seek_slider.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        await run_slot(window.on_seek)
        assert seeks == [70]
    asyncio.run(scenario())


def test_mpv_settings_are_kept_by_the_player_and_applied_between_transitions(window, monkeypatch):
    applied = []
    monkeypatch.setattr(window.player, "apply_defaults", lambda values: applied.append(dict(values)), raising=False)
    window._transitioning = True
    window._edit_mpv_default("interpolation", "yes")
    window.mpv_controls["slang"].setText(" ja,en ")
    window.mpv_controls["slang"].editingFinished.emit()
    assert not applied                                  # not into a stream reload
    assert window.settings.mpv_defaults["interpolation"] == "yes"
    assert window.settings.mpv_defaults["slang"] == "ja,en"
    window._transitioning = False
    window._apply_pending_defaults()
    assert applied == [{"interpolation": "yes", "slang": "ja,en"}]
    window._edit_mpv_default("interpolation", "yes")    # unchanged: nothing to apply
    window._apply_pending_defaults()
    assert len(applied) == 1


def test_stored_mpv_settings_are_shown_and_applied_at_startup(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from desktop_client.options import DesktopOptions
    import test_server_library_gui as gui
    scope = "test-mpv-settings-startup"
    QSettings("upscale-relay", scope).clear()
    stored = QSettings("upscale-relay", scope)
    stored.setValue("mpv/video-sync", "display-resample")
    stored.setValue("mpv/sid", "no")
    stored.sync()
    applied = []
    monkeypatch.setattr(main_window, "PlayerView", gui.FakePlayer)
    monkeypatch.setattr(gui.FakePlayer, "apply_defaults", lambda self, values: applied.append(dict(values)), raising=False)
    window = main_window.MainWindow(options=DesktopOptions(
        headless=True, settings_scope=scope, log_root=tmp_path / "logs"))
    try:
        assert window.mpv_controls["video-sync"].currentData() == "display-resample"
        assert window.mpv_controls["sid"].currentData() == "no"
        assert applied and applied[0]["video-sync"] == "display-resample" and applied[0]["sid"] == "no"
    finally:
        window.close()
        QSettings("upscale-relay", scope).clear()


def test_nearby_selection_is_explicit_and_does_not_connect(window):
    from desktop_client.discovery import NearbyServer
    window.host_edit.setText("manual.example:9000")
    window._nearby_changed({"a": NearbyServer("Nearby", "::1", 8590)})
    assert window.host_edit.text() == "manual.example:9000"
    window.nearby_menu.actions()[0].trigger()
    assert window.host_edit.text() == "[::1]:8590"
    assert window.client is None
    window._nearby_changed({"a": NearbyServer("Two networks", "192.0.2.7", 8590, ("198.51.100.7",))})
    window.nearby_menu.actions()[1].trigger()
    assert window.host_edit.text() == "198.51.100.7:8590"
    window._nearby_changed({})
    assert window.host_edit.text() == "198.51.100.7:8590"


def test_autoplay_walks_name_pages_skips_watched_and_retains_partial_resume(window):
    class Paged(FakeLibraryClient):
        async def fetch_library_page(self, path="", *, cursor=None, limit=100, sort=None):
            self.fetches.append((path, cursor, sort))
            name = "b.mkv" if cursor is None else "c.mkv"
            return {"tree": {"children": [{"type": "file", "name": name, "path": f"Shows/{name}"}]},
                    "next_cursor": "next" if cursor is None else None}
    async def scenario():
        window.client = Paged()
        window._server_caps = {"library_sort": ["name", "mtime"]}
        window.settings.browser_sort = "mtime"
        window.history.mark(window._key_for("server_file", "Shows/b.mkv"), True)
        window.history.save(window._key_for("server_file", "Shows/c.mkv"), 80, 1000)
        snapshot = PlaybackSnapshot("server_file", "Shows/a.mkv", 1000, 1000, False)
        assert await window._next_sibling(snapshot, lambda: True) == "Shows/c.mkv"
        assert window.client.fetches == [("Shows", None, "name"), ("Shows", "next", "name")]
        assert window.history.entries[window._key_for("server_file", "Shows/c.mkv")].resume == 80
        snapshot.path = "Shows/c.mkv"
        assert await window._next_sibling(snapshot, lambda: True) is None
    asyncio.run(scenario())


def test_local_autoplay_follows_native_windows_paths(window, monkeypatch):
    names = ["01.mkv", "02.mkv", "03.mkv", "notes.txt"]
    class WindowsPath(PureWindowsPath):
        def iterdir(self):
            return [self / name for name in names]
        def is_file(self):
            return True
    monkeypatch.setattr(features, "Path", WindowsPath)
    async def scenario():
        # Qt's file dialog and tree hand over forward slashes; the sibling
        # autoplay returns is native, so the next lookup sees backslashes.
        snapshot = PlaybackSnapshot("uplink", "C:/shows/01.mkv", 1000, 1000, False)
        assert await window._next_sibling(snapshot, lambda: True) == r"C:\shows\02.mkv"
        snapshot.path = r"C:\shows\02.mkv"
        assert await window._next_sibling(snapshot, lambda: True) == r"C:\shows\03.mkv"
        snapshot.path = r"C:\shows\03.mkv"
        assert await window._next_sibling(snapshot, lambda: True) is None
    asyncio.run(scenario())


def test_autoplay_is_cancelled_by_new_user_intent(window, monkeypatch):
    setup_lifecycle(window, monkeypatch)
    async def scenario():
        await window._start_session("show.mkv", "server_file")
        entered = asyncio.Event()
        async def slow(*args):
            entered.set()
            await asyncio.Event().wait()
        monkeypatch.setattr(window, "_next_sibling", slow)
        window._end_session("end")
        await entered.wait()
        await window._start_session("chosen.mkv", "server_file")
        assert window._session_path == "chosen.mkv"
    asyncio.run(scenario())


def test_browser_restores_expansion_selection_and_name_sort_fallback(window):
    async def scenario():
        client = FakeLibraryClient()
        await window._adopt_connected_client(client, {"server_name": "test", "models": [{"name": "passthrough"}], "library": True})
        folder = window.server_model.item(0)
        await run_slot(window.on_server_directory_expanded, folder.index())
        window.server_tree.expand(folder.index())
        window.server_tree.setCurrentIndex(folder.child(0).index())
        window.browser_panel.setCurrentWidget(window.server_browser_panel)
        window.sort_combo.setCurrentIndex(window.sort_combo.findData("mtime"))
        await run_slot(window.on_sort_changed, window.sort_combo.currentIndex())
        restored = window.server_model.item(0)
        assert window.server_tree.isExpanded(restored.index())
        assert window.server_tree.currentIndex().data(Qt.UserRole) == "Shows/Episode.mkv"
        assert window.browser_panel.currentWidget() is window.server_browser_panel
        assert window._server_sort_kwargs() == {}
        assert window.settings.browser_sort == "mtime"
    asyncio.run(scenario())


def test_stale_library_refresh_cannot_replace_latest_listing(window):
    async def scenario():
        old = asyncio.Event()
        class Client(FakeLibraryClient):
            async def fetch_library_page(self, *args, **kwargs):
                self.fetches.append(True)
                if len(self.fetches) == 1:
                    await old.wait()
                    name = "old.mkv"
                else:
                    name = "new.mkv"
                return {"tree": {"children": [{"name": name, "path": name, "type": "file"}]}, "next_cursor": None}
        window.client = Client()
        window._ensure_server_tab()
        first = asyncio.create_task(window.on_refresh_server_library.__wrapped__(window))
        await asyncio.sleep(0)
        await run_slot(window.on_refresh_server_library)
        old.set()
        await first
        assert window.server_model.item(0).text() == "new.mkv"
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 1 (its 3 s ran out while four test runs shared the CPU)
def test_local_proxy_directories_first_newest_and_index_navigation(window, tmp_path):
    import os
    from qt_helpers import playback_loop
    from PySide6.QtWidgets import QApplication
    for name in ("z.mkv", "A.mkv", "b.mkv"):
        (tmp_path / name).write_text("")
    (tmp_path / "folder").mkdir()
    os.utime(tmp_path / "A.mkv", (1000, 1000))
    os.utime(tmp_path / "b.mkv", (1000, 1000))
    os.utime(tmp_path / "z.mkv", (2000, 2000))
    async def scenario():
        window._set_browse_root(str(tmp_path))
        async with asyncio.timeout(3):
            while window.local_proxy.rowCount(window.tree.rootIndex()) < 4:
                await asyncio.sleep(0.02)
        def names():
            root = window.tree.rootIndex()
            return [window.fs_model.fileName(window.local_proxy.mapToSource(window.local_proxy.index(i, 0, root))) for i in range(4)]
        assert names() == ["folder", "A.mkv", "b.mkv", "z.mkv"]
        window.local_proxy.set_order("mtime")
        assert names() == ["folder", "z.mkv", "A.mkv", "b.mkv"]
        window.on_up_dir()
        assert Path(window.fs_model.filePath(window.local_proxy.mapToSource(window.tree.rootIndex()))) == tmp_path.parent
    with playback_loop(QApplication.instance()) as loop:
        loop.run_until_complete(scenario())


def test_restore_loads_pages_with_ten_page_cap_and_missing_path_fallback(window):
    async def scenario():
        class Client(FakeLibraryClient):
            async def fetch_library_page(self, path="", *, cursor=None, limit=100, **kw):
                page = int(cursor or 0)
                self.fetches.append((path, page))
                if not path:
                    children = [{"name": "Shows", "path": "Shows", "type": "directory"}]
                    cursor = None
                else:
                    children = [{"name": f"{page:03}.mkv", "path": f"Shows/{page:03}.mkv", "type": "file"}]
                    cursor = str(page + 1) if page < 20 else None
                return {"tree": {"children": children}, "next_cursor": cursor}
        from desktop_client.history import endpoint_key
        endpoint = endpoint_key("media-server", 8590)
        window.browser_state.servers[endpoint] = {"expanded": ["Shows"], "selected": "Shows/018.mkv"}
        window.browser_state.tab = "Server"
        client = Client()
        await window._adopt_connected_client(client, {"server_name": "test", "models": [{"name": "passthrough"}], "library": True})
        assert len([p for p in client.fetches if p[0] == "Shows"]) == 10
        assert window.server_tree.currentIndex().data(Qt.UserRole) == "Shows"
    asyncio.run(scenario())


def test_server_history_and_browser_state_follow_the_server_id(window):
    async def scenario():
        caps = {"server_name": "test", "models": [{"name": "passthrough"}], "server_id": "box-1"}
        first = FakeLibraryClient()
        first.host, first.port = "192.0.2.10", 8590
        await window._adopt_connected_client(first, caps)
        window.history.save(window._key_for("server_file", "Shows/a.mkv"), 300, 1400)
        endpoint = window._browser_endpoint
        # The same server, now reached at another address.
        moved = FakeLibraryClient()
        moved.host, moved.port = "relay.local", 9000
        await window._adopt_connected_client(moved, caps)
        assert window._browser_endpoint == endpoint == "id:box-1"
        assert window.history.entries[window._key_for("server_file", "Shows/a.mkv")].resume == 300
        # A different server at the first address does not inherit it.
        other = FakeLibraryClient()
        other.host, other.port = "192.0.2.10", 8590
        await window._adopt_connected_client(other, {**caps, "server_id": "box-2"})
        assert window._key_for("server_file", "Shows/a.mkv") not in window.history.entries
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 1
def test_shared_sort_control_has_height_with_local_only_browser(window):
    from PySide6.QtWidgets import QApplication
    window._apply_browser_visible(True)
    window.show()
    QApplication.instance().processEvents()  # synchronous test, outside coroutine context
    assert window.sort_combo.isVisible()
    assert window.sort_combo.height() > 0
    window._apply_browser_visible(False)
    assert not window.sort_combo.isVisible()



def test_skip_buttons_default_to_85_s_and_follow_the_setting(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    assert window.settings.fast_forward_s == 85
    assert window.fast_forward_spin.value() == 85
    assert window.seek_forward_btn.text() == "+1:25"
    assert window.seek_back_btn.text() == "\u22121:25"
    async def scenario():
        await window._start_session("show.mkv", "server_file")
        async def skipped(button):
            button.click()  # starts the seek and does not wait for it
            async with asyncio.timeout(5):
                while events[-1][0] != "seek":
                    await asyncio.sleep(0)
            return events.pop()
        window._on_position(100.0)
        assert await skipped(window.seek_forward_btn) == ("seek", 185000)
        window._on_position(185.0)
        window.fast_forward_spin.setValue(30)
        assert window.settings.fast_forward_s == 30
        assert window.seek_forward_btn.text() == "+0:30"
        assert window.seek_back_btn.text() == "\u22120:30"
        assert await skipped(window.seek_back_btn) == ("seek", 155000)
        assert not errors
    asyncio.run(scenario())


def test_skip_amount_clamps(window):
    window.settings.fast_forward_s = 0
    assert window.settings.fast_forward_s == 1
    window.settings.fast_forward_s = 99999
    assert window.settings.fast_forward_s == 3600


def test_chapter_buttons_flank_skip_buttons_and_hide_without_chapters(window):
    from desktop_client.chapters import Chapter
    layout = window.seek_back_btn.parentWidget().layout()
    row = next(layout.itemAt(i).layout() for i in range(layout.count())
               if layout.itemAt(i).layout() and layout.itemAt(i).layout().indexOf(window.seek_back_btn) >= 0)
    # Play/pause sits in the middle, skip beside it, chapters outside.
    order = [row.indexOf(w) for w in (window.chapter_prev_btn, window.seek_back_btn, window.play_btn,
                                       window.seek_forward_btn, window.chapter_next_btn)]
    assert order == sorted(order) and order == list(range(order[0], order[0] + 5))
    assert row.indexOf(window.stop_btn) < 0  # Stop lives beside Connect instead
    window._set_chapters([])
    assert window.chapter_next_btn.isHidden() and window.chapter_prev_btn.isHidden()
    assert not window.seek_forward_btn.isHidden()
    window._set_chapters([Chapter(0.0, "Intro"), Chapter(90.0, "Part A")])
    assert not window.chapter_next_btn.isHidden() and not window.chapter_prev_btn.isHidden()


def test_idle_control_loss_reconnects_without_an_error(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    monkeypatch.setattr(main_window, "_RECONNECT_DELAYS_S", (0.0,))
    lost = window.client
    async def scenario():
        window._on_control_lost(lost)
        for _ in range(50):
            if window.client is not lost:
                break
            await asyncio.sleep(0.01)
        assert window.client is not None and window.client is not lost
        assert ("closed",) in events  # the dead client's local resources were released
        assert not errors
        # A stale notification from the replaced client changes nothing.
        current = window.client
        window._on_control_lost(lost)
        await asyncio.sleep(0.05)
        assert window.client is current
    asyncio.run(scenario())


def test_control_loss_during_playback_is_left_to_the_session(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    async def scenario():
        await window._start_session("show.mkv", "server_file")
        playing = window.client
        window._on_control_lost(playing)
        await asyncio.sleep(0.05)
        assert window.client is playing
        assert window._session_source == "server_file"
    asyncio.run(scenario())


def test_play_on_a_dead_idle_connection_opens_on_a_fresh_one(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    monkeypatch.setattr(main_window, "_RECONNECT_DELAYS_S", (0.0,))
    dead = window.client
    dead.connected = False
    async def scenario():
        await window._start_session("show.mkv", "server_file")
        assert window.client is not dead
        assert window._session_source == "server_file"
        assert events.index(("closed",)) < events.index(("open", "show.mkv", "fit"))
        assert not errors
    asyncio.run(scenario())


def test_failed_reconnect_shows_disconnected(window, monkeypatch):
    events, errors = setup_lifecycle(window, monkeypatch)
    monkeypatch.setattr(main_window, "_RECONNECT_DELAYS_S", (0.0, 0.0))
    class Unreachable(LifecycleClient):
        async def connect(self):
            raise ConnectionError("unreachable")
    monkeypatch.setattr(main_window, "RelayClient", lambda host, port: Unreachable(events, host, port))
    lost = window.client
    async def scenario():
        window._on_control_lost(lost)
        for _ in range(50):
            if window.client is None:
                break
            await asyncio.sleep(0.01)
        assert window.client is None
        assert window.connect_btn.text() == "Connect"
        assert "Lost the connection" in window.statusBar().currentMessage()
        assert not errors
    asyncio.run(scenario())


_MODEL_SCOPE = "test-desktop-model-default"


def _window_with_saved_model(monkeypatch, tmp_path, saved):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from desktop_client.options import DesktopOptions
    from test_server_library_gui import FakePlayer
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "PlayerView", FakePlayer)
    stored = QSettings("upscale-relay", _MODEL_SCOPE)
    stored.clear()
    if saved is not None:
        stored.setValue("session/model", saved)
    stored.sync()
    return main_window.MainWindow(options=DesktopOptions(
        headless=True, settings_scope=_MODEL_SCOPE, log_root=tmp_path / "logs",
    ))


def _close_window(window):
    from PySide6.QtWidgets import QApplication
    window.client = None
    window.close()
    QApplication.instance().processEvents()


AUTO_FIRST = ["Auto", "4x-Anime", "passthrough"]


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("saved, models, expected", [
    (None, AUTO_FIRST, "Auto"),                       # fresh install: the server's first entry
    ("", AUTO_FIRST, "Auto"),                         # a stored empty name counts as none
    (None, ["4x-Anime", "passthrough"], "4x-Anime"),  # fresh, server without Auto
    ("4x-Anime", AUTO_FIRST, "4x-Anime"),             # saved and still listed: kept
    ("passthrough", AUTO_FIRST, "passthrough"),       # an existing user's passthrough is kept
    ("2x-Gone", AUTO_FIRST, "Auto"),                  # saved but no longer listed: first entry
])
def test_model_defaults_to_the_servers_first_entry_only_without_a_saved_choice(
        monkeypatch, tmp_path, saved, models, expected):
    window = _window_with_saved_model(monkeypatch, tmp_path, saved)
    try:
        events, errors = setup_lifecycle(window, monkeypatch)
        client = LifecycleClient(events)
        async def scenario():
            await window._adopt_connected_client(
                client, {"server_name": "test", "models": [{"name": m} for m in models]})
            assert window.model_combo.currentText() == expected
            await window._start_session("show.mkv", "server_file")
            assert client.opened_config.model == expected
            assert window.settings.model == expected
            assert not errors
        asyncio.run(scenario())
    finally:
        _close_window(window)


# Bugs caught: 0, False positives: 0
def test_no_session_opens_with_an_empty_model_name(monkeypatch, tmp_path):
    window = _window_with_saved_model(monkeypatch, tmp_path, None)
    try:
        # Before capabilities arrive the selector holds a usable name.
        assert window.model_combo.currentText() == "passthrough"
        events, errors = setup_lifecycle(window, monkeypatch)
        client = LifecycleClient(events)
        async def scenario():
            # A server that lists no models at all leaves the selector empty.
            await window._adopt_connected_client(client, {"server_name": "test", "models": []})
            await window._start_session("show.mkv", "server_file")
            assert client.opened_config.model == "passthrough"
            assert not errors
        asyncio.run(scenario())
    finally:
        _close_window(window)


# Bugs caught: 0, False positives: 0
def test_saved_model_survives_a_server_that_does_not_list_it(monkeypatch, tmp_path):
    window = _window_with_saved_model(monkeypatch, tmp_path, "4x-Anime")
    try:
        events, errors = setup_lifecycle(window, monkeypatch)
        async def scenario():
            await window._adopt_connected_client(
                LifecycleClient(events), {"server_name": "a", "models": [{"name": "passthrough"}]})
            assert window.model_combo.currentText() == "passthrough"
            # The next server lists it again, with nothing played in between.
            await window._adopt_connected_client(
                LifecycleClient(events), {"server_name": "b", "models": [{"name": m} for m in AUTO_FIRST]})
            assert window.model_combo.currentText() == "4x-Anime"
            assert not errors
        asyncio.run(scenario())
    finally:
        _close_window(window)


# Bugs caught: 0, False positives: 0
def test_model_pick_is_saved_only_from_the_servers_list(monkeypatch, tmp_path):
    window = _window_with_saved_model(monkeypatch, tmp_path, None)
    try:
        events, errors = setup_lifecycle(window, monkeypatch)
        async def scenario():
            # Activating the pre-connection placeholder chooses nothing.
            await run_slot(window.on_model_changed, 0)
            assert not window.settings.model_chosen
            await window._adopt_connected_client(
                LifecycleClient(events), {"server_name": "test", "models": [{"name": m} for m in AUTO_FIRST]})
            assert window.model_combo.currentText() == "Auto"
            # A pick from the server's list is saved before any session opens.
            window.model_combo.setCurrentIndex(window.model_combo.findText("4x-Anime"))
            await run_slot(window.on_model_changed, window.model_combo.currentIndex())
            assert window.settings.model_chosen and window.settings.model == "4x-Anime"
            assert not errors
        asyncio.run(scenario())
    finally:
        _close_window(window)
