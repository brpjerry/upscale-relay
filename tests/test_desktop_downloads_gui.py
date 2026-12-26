"""The Downloads tab and the player around it, without a real server."""
import asyncio
from pathlib import Path
import shutil

import pytest
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

import desktop_client.downloads as downloads
import desktop_client.main_window as main_window
from desktop_client.browser_state import PROGRESS_ROLE
from desktop_client.downloads_panel import ID_ROLE, STATE_ROLE, STATUS_ROLE, action_rect
from desktop_client.options import DesktopOptions
from downloads_server import DownloadsServer
from qt_helpers import run_slot
from relay_client_core import settings_fields
from test_server_library_gui import FakePlayer, FakeSessionClient, window  # noqa: F401

CAPS = {
    "server_name": "test", "server_id": "box", "library": True, "downloads": True, "high_bit_depth": True,
    "models": [{"name": "Auto"}, {"name": "passthrough"}],
    "quality_options": [{"id": "hevc-qp18", "label": "Best"}, {"id": "hevc-qp24", "label": "Good"}],
}


class Client(FakeSessionClient):
    async def teardown(self):
        self.session = None

    async def close(self):
        pass


async def until(true):
    async with asyncio.timeout(10):
        while not true():
            await asyncio.sleep(0.005)


@pytest.fixture
def player(window, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(downloads, "POLL_S", 0.01)
    monkeypatch.setattr(downloads, "QUEUED_POLL_S", 0.01)
    window.settings.downloads_dir = str(tmp_path / "Videos")
    errors = []
    monkeypatch.setattr(window, "_error", lambda *args: errors.append(args))
    window.shown_errors = errors
    return window


def video(path, seconds=2):
    from upscale_cli.sample import make_sample
    path.parent.mkdir(exist_ok=True)
    make_sample(str(path), frames=24 * seconds, width=64, height=64, fps=24)
    return path


def finished(player, path, file):
    """A download that an earlier run of the player finished."""
    item, _ = player.downloads.add(
        host="media-server", port=8590, server_id="box", path=path, settings={"model": "Auto"},
        folder=str(file.parent))
    item.state, item.file, item.size = "done", str(file), file.stat().st_size if file.exists() else 1
    return item


def rows(player):
    model = player.downloads_panel.model
    return [(model.item(row).data(Qt.DisplayRole), model.item(row).data(STATE_ROLE)) for row in range(model.rowCount())]


def menu_of(player, source, path):
    tree = player.server_tree if source == "server_file" else player.tree
    player._history_menu(tree, QPoint(), source, path)
    return {action.text(): action for action in tree.findChildren(QMenu)[-1].actions() if action.text()}


# Bugs caught: 0, False positives: 0
def test_a_download_is_offered_for_library_videos_of_a_server_that_can(player):
    async def scenario():
        await player._adopt_connected_client(Client(), CAPS)
        assert list(menu_of(player, "server_file", "Show/01.mkv")) == [
            "Download upscaled", "Mark watched", "Mark unwatched"]
        assert "Download upscaled" not in menu_of(player, "uplink", "/videos/01.mkv")
        await player._adopt_connected_client(Client(), {**CAPS, "downloads": False})
        assert "Download upscaled" not in menu_of(player, "server_file", "Show/01.mkv")
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_download_asks_for_what_playing_the_video_asks_for(player):
    async def scenario():
        async with DownloadsServer().running() as server:
            client = Client()
            client.host, client.port = server.host, server.port
            await player._adopt_connected_client(client, CAPS)
            player.tier_combo.setCurrentIndex(1)
            menu_of(player, "server_file", "Show/01.mkv")["Download upscaled"].trigger()
            await until(lambda: server.jobs)
            asked = dict(server.posts[0])
            assert asked.pop("path") == "Show/01.mkv" and asked.pop("request_id")
            await player._start_session("Show/01.mkv", "server_file")
            assert asked == settings_fields(client.opened_config, CAPS)
            assert asked["quality_tier"] == "hevc-qp24" and asked["model"] == "Auto"
            assert rows(player) == [("01.mkv", "active")]
            # It goes on while that plays and after the player disconnects.
            player._new_client = lambda host, port: client
            client.connect = lambda: asyncio.sleep(0, CAPS)
            await player._stop_session()
            await run_slot(player.on_connect)
            assert player.client is None
            server.job.finish()
            await until(lambda: rows(player) == [("01.mkv", "done")])
            assert (Path(player.settings.downloads_dir) / "01.mkv").is_file()
            await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_finished_video_plays_without_a_server_and_shares_its_progress(player, tmp_path):
    first = video(tmp_path / "Videos" / "01.mkv", seconds=30)
    second = video(tmp_path / "Videos" / "02.mkv")

    async def scenario():
        assert player.client is None
        one, two = finished(player, "Show/01.mkv", first), finished(player, "Show/02.mkv", second)
        player.history.save(one.history_key, 12.0, 1000.0)
        await run_slot(player.on_download_activated, one.id)
        assert not player.shown_errors
        assert player.player.local_playback == (str(first), 12.0, False)
        assert player.player.local_hdr is False
        assert player.seek_slider.isEnabled() and player.stop_btn.isEnabled()
        assert player._duration_s == pytest.approx(30, abs=0.5)
        # A stream of the same video resumes where the file was left.
        player._on_position(20.0)
        player._stable_position = True
        player._save_history()
        await player._adopt_connected_client(Client(), CAPS)
        assert player.history.entries[player._key_for("server_file", "Show/01.mkv")].position == 20.0
        # Disconnecting does not end it; the end of the file starts the next one.
        await run_slot(player.on_connect)
        assert player.client is None and player._playing_download is one
        player.statusBar().clearMessage()
        assert player.subheading.text() == ""  # not a word about a connection
        player._end_session("ended")
        await until(lambda: player._playing_download is two and not player._transitioning)
        assert player.player.local_playback[0] == str(second)
        assert player.history.entries[one.history_key].watched
        player._end_session("ended")
        await until(lambda: player._session_source is None and not player._transitioning)
        await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("ended_by", ["the end of the video", "disconnecting", "a connection"])
def test_a_slow_reconnect_does_not_hold_up_a_playing_download(player, tmp_path, ended_by):
    file = video(tmp_path / "Videos" / "01.mkv", seconds=30)

    class Unreachable(Client):
        async def connect(self):
            trying.set()
            await asyncio.sleep(60)

    trying = asyncio.Event()

    async def scenario():
        client = Client()
        await player._adopt_connected_client(client, CAPS)
        item = finished(player, "Show/01.mkv", file)
        await run_slot(player.on_download_activated, item.id)
        player._new_client = lambda host, port: Unreachable()
        client.connected = False
        player._on_control_lost(client)
        await trying.wait()
        player._on_position(20.0)
        assert player._position_s == 20.0
        await player._seek_to_seconds(25.0)
        assert player.player.local_seek == 25.0
        assert "reconnecting" in player.statusBar().currentMessage()
        if ended_by == "a connection":
            await player._adopt_connected_client(Client(), CAPS)
            assert "reconnecting" not in player.statusBar().currentMessage()
            await player.downloads.close()
            return
        if ended_by == "disconnecting":
            await run_slot(player.on_connect)
            assert player.client is None and player._playing_download is item
        else:
            trying.clear()
            player._end_session("ended")
            assert player.history.entries[item.history_key].watched
            await until(lambda: player._session_source is None)
            await trying.wait()  # goes on, now that nothing plays
            await run_slot(player.on_connect)
            assert player.client is None
        await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_an_hdr_download_plays_as_hdr(player, tmp_path):
    from upscale_cli.sample import make_hdr_sample
    file = tmp_path / "01.mkv"
    make_hdr_sample(str(file), frames=12, width=128, height=128)

    async def scenario():
        await run_slot(player.on_download_activated, finished(player, "Show/01.mkv", file).id)
        assert player.player.local_playback[0] == str(file) and player.player.local_hdr is True
        await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_missing_file_says_so_and_plays_nothing(player, tmp_path):
    file = video(tmp_path / "elsewhere" / "01.mkv")

    async def scenario():
        item = finished(player, "Show/01.mkv", tmp_path / "Videos" / "gone.mkv")
        await run_slot(player.on_download_activated, item.id)
        assert len(player.shown_errors) == 1 and "gone.mkv" in player.shown_errors[0][1]
        assert player._session_source is None and not player.stop_btn.isEnabled()
        assert item.status == "File not found"
        # Back again, with the drive it is on: it plays and says so.
        Path(item.file).parent.mkdir()
        shutil.copy(file, item.file)
        await run_slot(player.on_download_activated, item.id)
        assert player._playing_download is item and item.status != "File not found"
        await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_only_finished_videos_are_deleted_after_asking_and_playback_ends_first(player, tmp_path, monkeypatch):
    file = video(tmp_path / "Videos" / "01.mkv")

    async def scenario():
        item = finished(player, "Show/01.mkv", file)
        await run_slot(player.on_download_activated, item.id)
        stopped = []
        monkeypatch.setattr(player.player, "stop", lambda: stopped.append(file.exists()))
        player.downloads_panel.remove_requested.emit(item.id)
        [box] = player.findChildren(QMessageBox)
        assert "01.mkv" in box.text() and file.exists()
        unlink, refusals = Path.unlink, [True]

        def held_by_the_player(path, missing_ok=False):
            if refusals and refusals.pop():
                raise PermissionError(13, "in use")  # as on Windows, for a moment
            unlink(path, missing_ok)

        monkeypatch.setattr(Path, "unlink", held_by_the_player)
        next(button for button in box.buttons() if button.text() == "Delete").click()
        await until(lambda: not file.exists())
        assert stopped and all(stopped) and not player.shown_errors
        await until(lambda: not player.downloads.items)
        # What is not finished goes without a question.
        item, _ = player.downloads.add(host="127.0.0.1", port=9, server_id=None, path="b.mkv", settings={},
                                       folder=str(tmp_path))
        player.downloads_panel.remove_requested.emit(item.id)
        await until(lambda: not player.downloads.items)
        await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_the_button_of_a_row_acts_on_that_row(player, tmp_path):
    async def scenario():
        for number, state in enumerate(("active", "failed", "done")):
            finished(player, f"{number}.mkv", tmp_path / f"{number}.mkv").state = state
        player._show_downloads()
        player.browser_panel.setCurrentWidget(player.downloads_panel)
        player._apply_browser_visible(True)
        player.resize(1200, 700)
        player.show()
        panel, tree = player.downloads_panel, player.downloads_panel.tree
        tree.resize(300, 300)
        seen, menus = [], []
        for name in ("play", "remove", "retry"):
            signal = getattr(panel, f"{name}_requested")
            signal.disconnect()
            signal.connect(lambda id_, name=name: seen.append((name, player.downloads.get(id_).path)))
        for row in range(3):
            rect = tree.visualRect(panel.model.index(row, 0))
            QTest.mouseClick(tree.viewport(), Qt.LeftButton, pos=action_rect(rect).center())
            QTest.mouseDClick(tree.viewport(), Qt.LeftButton, pos=rect.center())
            panel._menu(rect.center())
            menu = tree.findChildren(QMenu)[-1]
            menus.append([action.text() for action in menu.actions() if action.text()])
            menu.close()
        assert seen == [("remove", "0.mkv"), ("play", "0.mkv"), ("retry", "1.mkv"), ("play", "1.mkv"),
                        ("remove", "2.mkv"), ("play", "2.mkv")]
        assert menus == [["Cancel"], ["Try again", "Remove"],
                         ["Play", "Open folder", "Delete…", "Mark watched", "Mark unwatched"]]
        player.hide()
        await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_rows_change_in_place_so_that_the_selection_stays(player, tmp_path):
    async def scenario():
        first = finished(player, "a.mkv", tmp_path / "a.mkv")
        second = finished(player, "b.mkv", tmp_path / "b.mkv")
        second.state = "active"
        player._show_downloads()
        panel = player.downloads_panel
        assert rows(player) == [("b.mkv", "active"), ("a.mkv", "done")]
        panel.tree.setCurrentIndex(panel.model.index(1, 0))
        second.state = "done"  # which also moves it
        player._show_downloads()
        assert rows(player) == [("a.mkv", "done"), ("b.mkv", "done")]
        assert panel.tree.currentIndex().data(ID_ROLE) == first.id
        player.downloads_panel.watched_requested.emit(first.id, True)
        assert panel.model.item(0).data(PROGRESS_ROLE) and not panel.model.item(1).data(PROGRESS_ROLE)
        first.live.missing = True
        player._show_downloads()
        assert panel.model.item(0).data(STATUS_ROLE) == "File not found"
        assert panel.tree.currentIndex().data(ID_ROLE) == first.id
        await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_finished_videos_follow_the_order_of_the_libraries(player, tmp_path):
    async def scenario():
        for ended, path in enumerate(("c.mkv", "a.mkv", "b.mkv")):
            finished(player, path, tmp_path / path).ended = ended
        for order, expected in (("name", "abc"), ("mtime", "bac")):
            player.sort_combo.setCurrentIndex(player.sort_combo.findData(order))
            await run_slot(player.on_sort_changed, 0)
            assert [name for name, _ in rows(player)] == [f"{letter}.mkv" for letter in expected]
        await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_file_that_cannot_be_deleted_stays_in_the_list(player, tmp_path):
    folder = tmp_path / "Videos" / "01.mkv"
    folder.mkdir(parents=True)  # which unlink refuses

    async def scenario():
        item = finished(player, "Show/01.mkv", folder)
        await run_slot(player.on_remove_download, item.id)
        assert len(player.shown_errors) == 1 and player.downloads.items == [item]
        await player.downloads.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_second_player_window_leaves_the_downloads_to_the_first(monkeypatch, tmp_path):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "PlayerView", FakePlayer)
    QSettings("upscale-relay", "test-two-players").clear()
    options = DesktopOptions(headless=True, settings_scope="test-two-players", log_root=tmp_path / "logs",
                             lock_root=tmp_path)
    first, second = main_window.MainWindow(options=options), main_window.MainWindow(options=options)
    try:
        assert first.downloads is not None and second.downloads is None
        assert "Another" in second.downloads_panel.placeholder.text()

        async def scenario():
            await second._adopt_connected_client(Client(), CAPS)
            assert "Download upscaled" not in menu_of(second, "server_file", "Show/01.mkv")
            item = finished(first, "Show/01.mkv", tmp_path / "01.mkv")
            first.downloads._save()
            await first._close_downloads()
            second._feature_tick()
            assert [kept.id for kept in second.downloads.items] == [item.id]
            assert "Download upscaled" in menu_of(second, "server_file", "Show/01.mkv")
            await second._close_downloads()
        asyncio.run(scenario())
    finally:
        first.client = second.client = None
        first.close()
        second.close()


# Bugs caught: 0, False positives: 0
def test_the_chosen_tab_survives_a_library_that_loads_meanwhile(player):
    class SlowClient(Client):
        async def fetch_library_page(self, *args, **kwargs):
            await self.release.wait()
            return await super().fetch_library_page(*args, **kwargs)

    async def scenario():
        client = SlowClient()
        client.release = asyncio.Event()
        player.browser_state.tab = "Server"
        connecting = asyncio.create_task(player._adopt_connected_client(client, CAPS))
        await asyncio.sleep(0.01)
        player.browser_panel.setCurrentWidget(player.downloads_panel)
        client.release.set()
        await connecting
        assert player.browser_panel.currentWidget() is player.downloads_panel
        assert player.browser_state.tab == "Downloads"
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_the_downloads_tab_is_there_again_in_the_next_run(player):
    async def choose():
        player.browser_panel.setCurrentWidget(player.downloads_panel)
        await player.downloads.check_files()

    asyncio.run(choose())
    player.settings._qs.sync()
    following = main_window.MainWindow(options=player.options)
    try:
        assert following.browser_panel.currentWidget() is following.downloads_panel
        asyncio.run(following._adopt_connected_client(Client(), CAPS))
        assert following.browser_panel.currentWidget() is following.downloads_panel
    finally:
        following.client = None
        following.close()


# Bugs caught: 0, False positives: 0
def test_the_folder_setting_takes_full_paths_and_goes_back_to_the_default(player, tmp_path):
    default = Path(player.settings.downloads_dir)
    player.downloads_dir_edit.setText(str(tmp_path / "Elsewhere"))
    player.downloads_dir_edit.editingFinished.emit()
    assert player.settings.downloads_dir == str(tmp_path / "Elsewhere")
    player.downloads_dir_edit.setText("relative/folder")
    player.downloads_dir_edit.editingFinished.emit()
    assert player.settings.downloads_dir == str(tmp_path / "Elsewhere") == player.downloads_dir_edit.text()
    player.downloads_dir_edit.setText("")
    player.downloads_dir_edit.editingFinished.emit()
    assert Path(player.settings.downloads_dir).name == "Upscale Relay" != default.name
    assert player.downloads_dir_edit.text() == player.settings.downloads_dir
