"""Offscreen coverage for the tray's one Configure window (Server, Presets, Auto)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("qasync")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QSystemTrayIcon, QWidget

from desktop_client import theme
from relay_server import autostart
from relay_server.config_window import FOLDER_PENDING_NOTE, FOLDER_SWITCH_DROPPED, ConfigWindow
from relay_server.gui_settings import ServerSettings
from relay_server.tray import ServerTab, TrayApp
from relay_server.user_service import ServiceSettings, parse_args_value, replace_args_value

from test_user_service import RUNNING, FakeService

UP2 = "2x_Up.onnx"
CLEAN1 = "1x_Clean.onnx"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("UPSCALE_RELAY_LOCK_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("RELAY_GUI_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(autostart, "is_supported", lambda: False)

    # The window must never open a nested modal loop (CLAUDE.md hard rule).
    def no_modal(*_args, **_kwargs):
        raise AssertionError("modal exec() from the Configure window")

    monkeypatch.setattr(QDialog, "exec", no_modal)
    monkeypatch.setattr(QMessageBox, "exec", no_modal)


@pytest.fixture()
def app():
    return QApplication.instance() or QApplication([])


def _write(path: Path, data) -> Path:
    path.write_text(data if isinstance(data, str) else json.dumps(data, indent=2), encoding="utf-8")
    return path


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _models(folder: Path) -> Path:
    folder.mkdir()
    for name in (UP2, CLEAN1):
        (folder / name).write_bytes(b"")
    _write(folder / "Anime.multi.json", {"stages": [{"model": UP2}, {"model": CLEAN1}]})
    return folder


@pytest.fixture()
def models(tmp_path) -> Path:
    return _models(tmp_path / "models")


@pytest.fixture()
def settings(models):
    s = ServerSettings(scope="test-config-window")
    s.ep = "auto"
    s.port = 8590
    s.library_dirs = []
    s.models_dir = str(models)
    s.mdns = True
    s.file_logging = False
    return s


@pytest.fixture()
def tray(app, settings, monkeypatch):
    tray = TrayApp(settings)
    tray.restarts = []

    async def restart():
        tray.restarts.append(True)

    monkeypatch.setattr(tray, "restart", restart)
    yield tray
    if tray.config_window is not None:
        tray.config_window.release()
        tray.config_window.close()
        tray.config_window.deleteLater()
    tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_the_save_button_stays_on_a_small_screen(tray, settings):
    settings.require_pairing = True
    try:
        tray.open_config()
        window = tray.config_window
        assert not window.server_tab.pairing_box.isHidden()  # the tallest it gets
        assert window.minimumSizeHint().height() <= 640
    finally:
        settings.require_pairing = False


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("width", [980, 640])
def test_no_row_of_the_server_tab_is_squeezed_in_a_small_window(tray, app, width):
    previous_accent = theme.accent_source()
    theme.apply_oled_theme(app)  # as in the real window: its style decides how high a row is
    try:
        tray.open_config()
        window = tray.config_window
        window.resize(width, 500)
        for _ in range(3):  # the text wraps, and the page follows
            app.processEvents()
        page = window.server_tab.scroll.widget()
        squeezed = [
            f"{type(row).__name__} {row.height()} < {needed}"
            for row in page.findChildren(QWidget, options=Qt.FindDirectChildrenOnly)
            if row.isVisible() and row.height() < (needed := max(
                row.minimumSizeHint().height(),
                row.heightForWidth(row.width()) if row.hasHeightForWidth() else 0))
        ]
        assert squeezed == []
    finally:
        theme.apply_theme(app, "auto", previous_accent)  # what other tests expect


# Bugs caught: 0, False positives: 0
def test_turning_pairing_on_brings_the_code_button_into_view(tray, settings, app):
    try:
        tray.open_config()
        window = tray.config_window
        window.resize(980, 500)
        tab = window.server_tab
        tab.pairing_check.setChecked(True)
        assert _save(window)
        app.processEvents()
        app.processEvents()
        button = tab.pairing_box.code_button
        assert tab.scroll.viewport().rect().contains(
            button.mapTo(tab.scroll.viewport(), button.rect().center()))
        # And whether the restart worked stays in view.
        window.set_server_status("Could not start: the port is in use", "")
        app.processEvents()
        assert tab.status_label.visibleRegion().contains(tab.status_label.rect().center())
    finally:
        settings.require_pairing = False


def _type(edit, text: str) -> None:
    edit.setText(text)
    edit.textEdited.emit(text)


def _select_preset(window: ConfigWindow, name: str) -> None:
    presets = window.presets_tab
    presets.preset_list.setCurrentRow(presets.preset_names().index(name))


def _save(window: ConfigWindow) -> bool:
    """Press Save and restart inside a running loop (the restart is a task)."""

    async def press():
        result = window.save()
        pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        await asyncio.gather(*pending)
        return result

    return asyncio.run(press())


def _tab_titles(window: ConfigWindow) -> list[str]:
    return [window.tab_widget.tabText(i) for i in range(window.tab_widget.count())]


# Bugs caught: 0, False positives: 0
def test_configure_opens_one_window_with_server_presets_and_auto_tabs(tray):
    menu = [action.text() for action in tray._menu.actions() if action.text()]
    assert "Configure…" in menu
    assert not any("Presets" in text for text in menu)

    tray.open_config()
    window = tray.config_window
    assert window.isVisible()
    assert window.windowTitle() == "Upscale Relay Server — Configuration"
    assert _tab_titles(window) == ["Server", "Presets", "Auto"]
    assert window.tab_widget.widget(0) is window.server_tab
    # A second open (menu, click, double-click) re-raises the same window
    # and keeps its edits.
    window.server_tab.port_spin.setValue(9100)
    tray.open_config()
    tray._on_activated(QSystemTrayIcon.Trigger)
    tray._on_activated(QSystemTrayIcon.DoubleClick)
    assert tray.config_window is window
    assert window.server_tab.port_spin.value() == 9100 and window.has_changes()
    assert [w for w in QApplication.topLevelWidgets() if isinstance(w, ConfigWindow) and w.isVisible()] == [window]


# Bugs caught: 0, False positives: 0
def test_one_save_writes_server_preset_and_auto_edits_and_restarts_once(tray, settings, models):
    tray.open_config()
    window = tray.config_window
    window.server_tab.port_spin.setValue(8700)
    window.server_tab.mdns_check.setChecked(False)
    _select_preset(window, "Anime")
    _type(window.presets_tab.description_edit, "edited")
    window.auto_tab.add_button.click()
    assert window.unsaved_label.isVisibleTo(window)

    assert _save(window)
    fresh = ServerSettings(scope="test-config-window")
    assert (fresh.port, fresh.mdns) == (8700, False)
    assert _read(models / "Anime.multi.json")["description"] == "edited"
    assert _read(models / "auto.json")["ranges"][-1] == {"max_height": None, "model": "passthrough"}
    assert tray.restarts == [True]
    assert not window.has_changes()
    result = window.result_label.text()
    assert "Saved server settings" in result and "Saved Anime" in result and "Saved auto.json" in result


# Bugs caught: 0, False positives: 0
def test_nothing_edited_writes_nothing_and_does_not_restart(tray, settings, models, monkeypatch):
    before = {path.name: path.read_bytes() for path in models.iterdir()}
    tray.open_config()
    window = tray.config_window
    # An edit taken back, and a preset selected, are not edits.
    window.server_tab.port_spin.setValue(9000)
    window.server_tab.port_spin.setValue(8590)
    _select_preset(window, "Anime")
    writes = []
    for name in ("port", "ep", "library_dirs", "models_dir", "mdns", "file_logging"):
        monkeypatch.setattr(ServerSettings, name, property(
            getattr(ServerSettings, name).fget, lambda self, value, n=name: writes.append(n)))
    assert not window.has_changes()
    assert not _save(window)
    assert window.result_label.text() == "Nothing to save."
    assert writes == [] and tray.restarts == []
    assert {path.name: path.read_bytes() for path in models.iterdir()} == before


# Bugs caught: 0, False positives: 0
def test_an_invalid_edit_in_one_tab_does_not_block_the_others(tray, settings, models):
    original = json.dumps({"ranges": [
        {"max_height": 479, "model": "Anime"},
        {"max_height": 1080, "model": "2x_Up"},
        {"max_height": None, "model": "passthrough"},
    ]})
    _write(models / "auto.json", original)
    tray.open_config()
    window = tray.config_window
    window.auto_tab.rows[1].spin.setValue(400)  # below the previous range's bound
    window.server_tab.port_spin.setValue(8800)
    _select_preset(window, "Anime")
    _type(window.presets_tab.description_edit, "edited")

    assert _save(window)
    assert ServerSettings(scope="test-config-window").port == 8800
    assert _read(models / "Anime.multi.json")["description"] == "edited"
    assert (models / "auto.json").read_text(encoding="utf-8") == original
    assert tray.restarts == [True]
    # The invalid Auto edit stays pending and marked; only it is left.
    assert window.auto_tab.has_changes()
    assert not window.server_tab.has_changes() and not window.presets_tab.has_changes()
    assert "auto.json: range bounds must be in strictly ascending order" in window.result_label.text()
    assert not _save(window)
    assert tray.restarts == [True]


# Bugs caught: 0, False positives: 0
def test_unsaved_models_folder_disables_presets_and_auto_until_saved(tray, settings, models, tmp_path):
    other = _models(tmp_path / "other-models")
    _write(other / "There.multi.json", {"stages": [{"model": UP2}]})
    _write(other / "auto.json", {"ranges": [{"max_height": None, "model": "There"}]})
    tray.open_config()
    window = tray.config_window
    assert window.presets_tab.isEnabled() and window.auto_tab.isEnabled()
    assert not window.folder_note.isVisibleTo(window)

    window.server_tab.models_edit.setText(str(other))
    assert not window.presets_tab.isEnabled() and not window.auto_tab.isEnabled()
    assert not window.tab_widget.isTabEnabled(1) and not window.tab_widget.isTabEnabled(2)
    assert window.folder_note.isVisibleTo(window)
    assert window.folder_note.text() == FOLDER_PENDING_NOTE == "Save to switch to the new models folder."
    # An emptied field is an unsaved change as well.
    window.server_tab.models_edit.setText("")
    assert not window.presets_tab.isEnabled() and window.folder_note.isVisibleTo(window)
    # Typing the saved folder back is no change: the tabs come back.
    window.server_tab.models_edit.setText(str(models))
    assert window.presets_tab.isEnabled() and not window.folder_note.isVisibleTo(window)

    window.server_tab.models_edit.setText(str(other))
    assert _save(window)
    assert settings.models_dir == str(other)
    assert window.models_dir == str(other)
    assert window.presets_tab.isEnabled() and window.auto_tab.isEnabled()
    assert window.tab_widget.isTabEnabled(1) and window.tab_widget.isTabEnabled(2)
    assert not window.folder_note.isVisibleTo(window)
    assert window.presets_tab.preset_names() == ["Anime", "There"]
    assert [row.combo.currentText() for row in window.auto_tab.rows] == ["There"]
    assert tray.restarts == [True]


# Bugs caught: 0, False positives: 0
def test_closing_with_an_unsaved_server_edit_asks_inline(tray, settings):
    tray.open_config()
    window = tray.config_window
    window.server_tab.port_spin.setValue(9200)
    window.close()  # vetoed: a non-modal bar asks instead
    assert window.isVisible() and window.discard_bar.isVisible()
    window.discard_button.click()
    assert not window.isVisible()
    assert ServerSettings(scope="test-config-window").port == 8590
    tray.open_config()  # reopening rereads the settings
    assert window.server_tab.port_spin.value() == 8590 and not window.has_changes()


# Bugs caught: 0, False positives: 0
def test_service_mode_saves_every_tab_and_restarts_the_unit_once(app, tmp_path, models):
    env_file = tmp_path / "upscale-relay" / "server.env"
    env_file.parent.mkdir()
    env_file.write_text(replace_args_value("", ["--models-dir", str(models), "-v"]))
    service = FakeService(RUNNING)
    tray = TrayApp(ServiceSettings(env_file), service)
    try:
        tray.open_config()
        window = tray.config_window
        server = window.server_tab
        # The unit owns the models folder: shown, not editable, never pending.
        assert server.models_edit.text() == str(models)
        assert not server.models_edit.isEnabled() and server.models_dir_pending() is None
        assert window.models_dir == str(models)
        server.port_spin.setValue(9300)
        _select_preset(window, "Anime")
        _type(window.presets_tab.description_edit, "via the unit")
        window.auto_tab.add_button.click()

        assert _save(window)
        assert parse_args_value(env_file.read_text()) == [
            "--port", "9300", "--models-dir", str(models), "-v",
        ]
        assert _read(models / "Anime.multi.json")["description"] == "via the unit"
        assert (models / "auto.json").exists()
        assert service.calls == ["restart"]
        assert not window.has_changes()
    finally:
        if tray.config_window is not None:
            tray.config_window.release()
            tray.config_window.close()
            tray.config_window.deleteLater()
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_a_server_tab_save_failure_does_not_block_the_folder_tabs(app, tmp_path, models, monkeypatch):
    env_file = tmp_path / "server.env"
    env_file.write_text(replace_args_value("", ["--models-dir", str(models)]))
    settings = ServiceSettings(env_file)
    window = ConfigWindow(settings, ServerTab(settings))
    saved = []
    window.saved.connect(lambda: saved.append(True))
    try:
        window.reload()

        def refuse():
            raise PermissionError("read-only")

        monkeypatch.setattr(settings, "save", refuse)
        window.server_tab.port_spin.setValue(9400)
        _select_preset(window, "Anime")
        _type(window.presets_tab.description_edit, "written")
        assert window.save()
        assert saved == [True]
        assert _read(models / "Anime.multi.json")["description"] == "written"
        assert "--port" not in env_file.read_text()
        assert settings.port == 8590  # the tray keeps showing what server.env holds
        assert window.server_tab.has_changes()
        assert f"Server settings: could not save {env_file}: read-only" in window.result_label.text()
    finally:
        window.release()
        window.deleteLater()


# Bugs caught: 0, False positives: 0
@pytest.mark.skipif(sys.platform == "win32", reason="the settings are in the registry")
def test_settings_that_cannot_be_written_are_reported_and_save_later(tray, settings, app):
    settings.require_pairing = False
    settings.save()
    file = Path(settings.path)
    before = file.read_text(encoding="utf-8")
    tray.open_config()
    window = tray.config_window
    tab = window.server_tab
    tab.port_spin.setValue(9400)
    tab.pairing_check.setChecked(True)
    file.chmod(0o400)
    try:
        if os.access(file, os.W_OK):
            pytest.skip("this user can write to a read-only file")
        assert not _save(window)
        assert tray.restarts == []
        result = window.result_label.text()
        assert "Not saved" in result and str(file) in result
        assert "Saved server settings" not in result
        # The edits stay on the form; the tray and a later start use what the file has.
        assert (tab.port_spin.value(), tab.pairing_check.isChecked()) == (9400, True)
        assert window.has_changes()
        assert (settings.port, settings.require_pairing) == (8590, False)
    finally:
        file.chmod(0o600)
    app.processEvents()  # Qt writes in the background what it still holds
    assert ServerSettings(scope="test-config-window").require_pairing is False
    assert file.read_text(encoding="utf-8") == before

    try:
        assert _save(window)
        assert tray.restarts == [True]
        assert not window.has_changes()
        assert "port=9400" in file.read_text(encoding="utf-8")
        assert "require_pairing=true" in file.read_text(encoding="utf-8")
    finally:
        settings.require_pairing = False


# Bugs caught: 0, False positives: 0
def test_a_folder_switch_reports_folder_tab_edits_it_could_not_save(tray, settings, models, tmp_path):
    other = _models(tmp_path / "other-models")
    tray.open_config()
    window = tray.config_window
    _select_preset(window, "Anime")
    _type(window.presets_tab.name_edit, "2x_Up")  # clashes with a model: cannot be saved
    window.server_tab.models_edit.setText(str(other))
    assert _save(window)
    assert window.models_dir == str(other)
    assert not window.presets_tab.has_changes()
    result = window.result_label.text()
    assert "2x_Up: the name clashes with the model 2x_Up" in result
    assert result.endswith(FOLDER_SWITCH_DROPPED)
    assert (models / "Anime.multi.json").exists() and not (models / "2x_Up.multi.json").exists()


# Bugs caught: 0, False positives: 0
def test_a_failed_sign_in_switch_alone_writes_nothing_and_restarts_nothing(tray, settings, monkeypatch):
    monkeypatch.setattr(autostart, "is_supported", lambda: True)
    monkeypatch.setattr(autostart, "is_enabled", lambda: False)

    def refuse(_enabled):
        raise PermissionError("read-only autostart folder")

    monkeypatch.setattr(autostart, "set_enabled", refuse)
    tray.open_config()
    window = tray.config_window
    window.server_tab.autostart_check.setChecked(True)
    writes = []
    monkeypatch.setattr(ServerSettings, "port", property(
        ServerSettings.port.fget, lambda self, value: writes.append(value)))
    assert not _save(window)
    assert writes == [] and tray.restarts == []
    assert "Saved" not in window.result_label.text()
    assert "read-only autostart folder" in window.result_label.text()
    assert window.server_tab.has_changes()  # still pending, still marked


# Bugs caught: 0, False positives: 0
def test_only_a_changed_logging_preference_reconfigures_the_log(tray, settings, monkeypatch):
    calls = []
    monkeypatch.setattr("relay_server.tray.configure_file_logging", lambda on: calls.append(on))
    tray.open_config()
    window = tray.config_window
    _select_preset(window, "Anime")
    _type(window.presets_tab.description_edit, "edited")
    assert _save(window)
    assert calls == []
    window.server_tab.logging_check.setChecked(True)
    assert _save(window)
    assert calls == [True]
    assert tray.restarts == [True, True]
