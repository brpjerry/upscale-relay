"""Offscreen coverage for the Presets tab of the tray's Configure window."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("qasync")

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QWidget

from relay_server import autostart
from relay_server.gui_settings import ServerSettings
from relay_server.config_window import RESTART_NOTE, ConfigWindow
from relay_server.presets_window import TabSaveReport
from relay_server.tray import ServerTab, TrayApp
from relay_server.user_service import ServiceSettings, replace_args_value
from upscale_cli.preset_store import DEFAULT

from test_user_service import RUNNING, FakeService

UP2 = "2x_Up.onnx"
UP4 = "4x_Big.onnx"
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


@pytest.fixture()
def models(tmp_path) -> Path:
    folder = tmp_path / "models"
    folder.mkdir()
    for name in (UP2, UP4, CLEAN1):
        (folder / name).write_bytes(b"")
    return folder


@pytest.fixture()
def settings(models):
    s = ServerSettings(scope="test-presets-window")
    s.models_dir = str(models)
    return s


def _write(path: Path, data) -> Path:
    path.write_text(data if isinstance(data, str) else json.dumps(data, indent=2), encoding="utf-8")
    return path


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir()) if path.is_file()}


def _config_window(settings) -> ConfigWindow:
    return ConfigWindow(settings, ServerTab(settings))


def _window(settings) -> ConfigWindow:
    window = _config_window(settings)
    window.reload()
    window.show()
    window.tab_widget.setCurrentWidget(window.presets_tab)  # Server is the first tab
    return window


def _type(edit, text: str) -> None:
    """Change a line edit as the user would (textEdited, not just setText)."""
    edit.setText(text)
    edit.textEdited.emit(text)


def _select(window: ConfigWindow, name: str) -> None:
    tab = window.presets_tab
    tab.preset_list.setCurrentRow(tab.preset_names().index(name))


def _list_texts(window: ConfigWindow) -> list[str]:
    widget = window.presets_tab.preset_list
    return [widget.item(row).text() for row in range(widget.count())]


def _add_stage(window: ConfigWindow, model: str) -> None:
    tab = window.presets_tab
    tab.add_stage_button.click()
    editor = tab.stage_editor
    editor.model_combo.setCurrentIndex(editor.model_combo.findData(model))
    editor.ok_button.click()


def _tray_with_restarts(app, settings, monkeypatch):
    tray = TrayApp(settings)
    restarts = []

    async def restart():
        restarts.append(True)

    monkeypatch.setattr(tray, "restart", restart)
    return tray, restarts


def _close(window: ConfigWindow) -> None:
    window.release()
    window.close()
    window.deleteLater()


# Bugs caught: 0, False positives: 0
def test_list_shows_ok_missing_and_invalid_states(app, settings, models):
    _write(models / "Good.multi.json", {"stages": [{"model": UP2}]})
    _write(models / "Gone.multi.json", {"stages": [{"model": UP2}, {"model": "absent.onnx"}]})
    _write(models / "Broken.multi.json", "{not json")
    window = _window(settings)
    try:
        tab = window.presets_tab
        assert _list_texts(window) == [
            "Broken  —  invalid preset file",
            "Gone  —  missing model: absent.onnx",
            "Good",
        ]
        _select(window, "Broken")
        # Invalid presets allow Delete only.
        assert not tab.editor.isEnabled()
        assert not tab.duplicate_button.isEnabled()
        assert not tab.rename_button.isEnabled()
        assert tab.delete_button.isEnabled()
        assert "invalid preset file" in tab.state_label.text()
        _select(window, "Gone")
        # A missing model is a warning: still editable, and its row says so.
        assert tab.editor.isEnabled() and tab.duplicate_button.isEnabled()
        assert tab.state_label.text() == "missing model: absent.onnx"
        assert "absent.onnx  (missing)" == tab.stage_list.topLevelItem(1).text(2)
        assert tab.stage_list.topLevelItem(0).text(1) == "2x"
        assert window.folder_label.text().endswith(str(models))
        assert RESTART_NOTE == "Saving restarts the server and disconnects active playback."
    finally:
        _close(window)


# Bugs caught: 0, False positives: 0
def test_new_preset_is_written_only_at_save(app, settings, models, monkeypatch):
    tray, restarts = _tray_with_restarts(app, settings, monkeypatch)

    async def scenario():
        tray.open_config()
        window = tray.config_window
        tab = window.presets_tab
        tab.new_button.click()
        _type(tab.name_edit, "Fresh")
        _type(tab.description_edit, "Made in the window")
        _add_stage(window, UP2)
        _add_stage(window, CLEAN1)
        tab.max_height.mode.setCurrentIndex(2)
        tab.max_height.number.setValue(1440)
        assert not (models / "Fresh.multi.json").exists()
        assert tab.preset_names() == ["Fresh"]
        assert window.save()
        await asyncio.sleep(0)
        return window

    window = asyncio.run(scenario())
    try:
        assert _read(models / "Fresh.multi.json") == {
            "description": "Made in the window",
            "max_height": 1440,
            "stages": [{"model": UP2}, {"model": CLEAN1}],
        }
        assert restarts == [True]
        assert not window.presets_tab.has_changes()
        assert "Created Fresh" in window.result_label.text()
    finally:
        _close(window)
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_editing_description_patches_only_that_field(app, settings, models):
    original = {
        "name": "stale label",
        "description": "old",
        "custom": {"kept": True},
        "max_width": 1920,
        "stages": [{"model": UP2, "max_height": 720, "extra": 1}],
    }
    target = _write(models / "Edit.multi.json", original)
    other = _write(models / "Other.multi.json", '{"stages": [{"model": "2x_Up.onnx"}]}')
    other_bytes, other_mtime = other.read_bytes(), other.stat().st_mtime_ns
    window = _window(settings)
    try:
        _select(window, "Edit")
        _type(window.presets_tab.description_edit, "new words")
        assert _list_texts(window)[0] == "Edit *"
        assert window.save()
    finally:
        _close(window)
    expected = dict(original, description="new words")
    del expected["name"]  # the label is dropped on save
    assert _read(target) == expected
    assert other.read_bytes() == other_bytes
    assert other.stat().st_mtime_ns == other_mtime


# Bugs caught: 0, False positives: 0
def test_rename_duplicate_and_delete_apply_at_save(app, settings, models):
    _write(models / "Keep.multi.json", {"description": "k", "stages": [{"model": UP2}]})
    _write(models / "Old.multi.json", {"stages": [{"model": UP4}]})
    _write(models / "Junk.multi.json", "[]")
    before = _snapshot(models)
    window = _window(settings)
    try:
        tab = window.presets_tab
        _select(window, "Old")
        tab.rename_button.click()
        assert tab.name_edit.hasFocus() or tab.name_edit.selectedText() == "Old"
        _type(tab.name_edit, "New")
        _select(window, "Keep")
        tab.duplicate_button.click()
        assert tab.preset_names()[-1] == "Keep_copy"
        _select(window, "Junk")
        tab.delete_button.click()
        assert "Junk" not in tab.preset_names()
        assert _snapshot(models) == before  # nothing happens before Save
        assert window.save()
    finally:
        _close(window)
    names = sorted(path.name for path in models.glob("*.multi.json"))
    assert names == ["Keep.multi.json", "Keep_copy.multi.json", "New.multi.json"]
    assert _read(models / "New.multi.json") == {"stages": [{"model": UP4}]}
    assert _read(models / "Keep_copy.multi.json") == _read(models / "Keep.multi.json")
    assert (models / "Keep.multi.json").read_bytes() == before["Keep.multi.json"]


# Bugs caught: 0, False positives: 0
def test_partial_save_writes_valid_items_and_marks_invalid_ones(app, settings, models, monkeypatch):
    _write(models / "Valid.multi.json", {"stages": [{"model": UP2}]})
    _write(models / "Clash.multi.json", {"stages": [{"model": UP4}]})
    tray, restarts = _tray_with_restarts(app, settings, monkeypatch)

    async def scenario():
        tray.open_config()
        window = tray.config_window
        tab = window.presets_tab
        _select(window, "Valid")
        _type(tab.description_edit, "saved")
        _select(window, "Clash")
        _type(tab.name_edit, "2x_Up")  # clashes with a model
        assert "clashes with the model" in tab.problems_label.text()
        assert window.save()
        await asyncio.sleep(0)
        return window

    window = asyncio.run(scenario())
    try:
        tab = window.presets_tab
        assert _read(models / "Valid.multi.json")["description"] == "saved"
        assert (models / "Clash.multi.json").exists()
        assert not (models / "2x_Up.multi.json").exists()
        assert restarts == [True]
        # The skipped edit stays pending and marked, and the report names it.
        assert tab.has_changes()
        clash = next(text for text in _list_texts(window) if text.startswith("2x_Up"))
        assert "not saved: the name clashes with the model 2x_Up" in clash
        assert "Not saved" in window.result_label.text()
        assert "2x_Up: the name clashes with the model 2x_Up" in window.result_label.text()
        assert "Saved Valid" in window.result_label.text()
    finally:
        _close(window)
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_save_with_nothing_edited_writes_nothing_and_does_not_restart(app, settings, models, monkeypatch):
    _write(models / "A.multi.json", {"name": "label", "stages": [{"model": UP2}]})
    before = _snapshot(models)
    mtimes = {path.name: path.stat().st_mtime_ns for path in models.iterdir()}
    tray, restarts = _tray_with_restarts(app, settings, monkeypatch)

    async def scenario():
        tray.open_config()
        window = tray.config_window
        # Selecting and re-selecting without changes is not an edit.
        _select(window, "A")
        assert not window.save()
        await asyncio.sleep(0)
        return window

    window = asyncio.run(scenario())
    try:
        assert restarts == []
        assert window.result_label.text() == "Nothing to save."
        assert _snapshot(models) == before
        assert {path.name: path.stat().st_mtime_ns for path in models.iterdir()} == mtimes
    finally:
        _close(window)
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_service_mode_edits_the_units_models_folder(app, tmp_path, models):
    _write(models / "Unit.multi.json", {"stages": [{"model": UP2}]})
    env_file = tmp_path / "upscale-relay" / "server.env"
    env_file.parent.mkdir()
    # Quoted as the tray writes it, so Windows paths and spaces survive.
    env_file.write_text(replace_args_value("", ["--models-dir", str(models)]))
    service = FakeService(RUNNING)
    tray = TrayApp(ServiceSettings(env_file), service)

    async def scenario():
        tray.open_config()
        window = tray.config_window
        assert window.models_dir == str(models)
        assert window.presets_tab.preset_names() == ["Unit"]
        _select(window, "Unit")
        _type(window.presets_tab.description_edit, "via the unit")
        assert window.save()
        pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        await asyncio.gather(*pending)
        return window

    window = asyncio.run(scenario())
    try:
        assert _read(models / "Unit.multi.json")["description"] == "via the unit"
        assert service.calls == ["restart"]
    finally:
        _close(window)
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_unreadable_server_env_blocks_saving(app, tmp_path):
    env_file = tmp_path / "server.env"
    env_file.write_text('RELAY_SERVER_ARGS=--models-dir "/unbalanced\n')
    window = _config_window(ServiceSettings(env_file))
    try:
        window.reload()
        assert not window.save_button.isEnabled()
        assert str(env_file) in window.error_label.text()
        # Nothing to edit on a folder that may not be the unit's.
        assert not window.presets_tab.isEnabled()
        assert not window.auto_tab.isEnabled()
    finally:
        _close(window)


# Bugs caught: 0, False positives: 0
def test_closing_with_unsaved_changes_asks_inline_and_discards(app, settings, models, monkeypatch):
    from relay_server import tray as tray_module

    target = _write(models / "P.multi.json", {"stages": [{"model": UP2}]})
    before = target.read_bytes()
    tray = TrayApp(settings)
    try:
        tray.open_config()
        window = tray.config_window
        _select(window, "P")
        _type(window.presets_tab.description_edit, "unsaved")

        window.close()  # vetoed: a non-modal bar asks instead
        assert window.isVisible()
        assert window.discard_bar.isVisible()
        window.keep_button.click()
        assert window.isVisible() and not window.discard_bar.isVisible()
        assert window.presets_tab.has_changes()

        window.close()
        window.discard_button.click()
        assert not window.isVisible()
        assert target.read_bytes() == before

        tray.open_config()  # reopening rereads the folder: the edit is gone
        assert tray.config_window is window
        assert not window.presets_tab.has_changes()
        _select(window, "P")
        assert window.presets_tab.description_edit.text() == ""

        # A clean window closes at once; a quitting tray is never vetoed.
        window.close()
        assert not window.isVisible()
        tray.open_config()
        _select(window, "P")
        _type(window.presets_tab.description_edit, "again")
        quits = []
        monkeypatch.setattr(tray_module, "_arm_exit_watchdog", lambda: None)
        monkeypatch.setattr(QApplication, "quit", lambda: quits.append(True))

        async def stop():
            pass

        monkeypatch.setattr(tray.controller, "stop", stop)
        asyncio.run(tray.quit())
        assert quits == [True]
        window.close()  # what QApplication.quit() sends: not vetoed
        assert not window.isVisible()
        assert target.read_bytes() == before
    finally:
        tray.config_window.deleteLater()
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_reopening_an_open_window_keeps_its_edits(app, settings, models):
    _write(models / "P.multi.json", {"stages": [{"model": UP2}]})
    tray = TrayApp(settings)
    try:
        tray.open_config()
        window = tray.config_window
        _select(window, "P")
        _type(window.presets_tab.description_edit, "in progress")
        tray.open_config()
        assert tray.config_window is window
        assert window.presets_tab.has_changes()
    finally:
        _close(tray.config_window)
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_stage_editing_reorders_limits_and_keeps_a_missing_model(app, settings, models):
    target = _write(models / "Chain.multi.json", {"stages": [
        {"model": "absent.onnx", "source": "https://x.invalid/a"},
        {"model": UP2, "max_height": 720},
        {"model": CLEAN1},
    ]})
    window = _window(settings)
    try:
        tab = window.presets_tab
        _select(window, "Chain")
        assert [tab.stage_list.topLevelItem(i).text(4) for i in range(3)] == [
            "model default", "h ≤720", "model default",
        ]
        # Editing another field of a missing-model stage keeps its model.
        tab.stage_list.setCurrentItem(tab.stage_list.topLevelItem(0))
        tab.edit_stage_button.click()
        assert tab.stage_editor.model_combo.currentData() == "absent.onnx"
        tab.stage_editor.notes_edit.setText("fetch first")
        tab.stage_editor.max_width.mode.setCurrentIndex(1)  # No limit
        tab.stage_editor.ok_button.click()
        # Move stage 3 up to second place, then drop the old stage 2.
        tab.stage_list.setCurrentItem(tab.stage_list.topLevelItem(2))
        tab.up_button.click()
        assert tab.stage_list.currentItem().text(0) == "2"
        tab.stage_list.setCurrentItem(tab.stage_list.topLevelItem(2))
        assert not tab.down_button.isEnabled()
        tab.remove_stage_button.click()
        # Preset width: an explicit "no limit".
        tab.max_width.mode.setCurrentIndex(1)
        assert window.save()
    finally:
        _close(window)
    assert _read(target) == {
        "max_width": None,
        "stages": [
            {"model": "absent.onnx", "max_width": None, "source": "https://x.invalid/a",
             "notes": "fetch first"},
            {"model": CLEAN1},
        ],
    }


# Bugs caught: 0, False positives: 0
def test_stage_picker_offers_only_existing_models_and_chroma_needs_1x(app, settings, models):
    window = _window(settings)
    try:
        tab = window.presets_tab
        tab.new_button.click()
        tab.add_stage_button.click()
        combo = tab.stage_editor.model_combo
        assert [combo.itemData(i) for i in range(combo.count())] == [CLEAN1, UP2, UP4]
        assert combo.itemText(1) == f"{UP2}  (2x)"
        combo.setCurrentIndex(combo.findData(UP2))
        tab.stage_editor.channels_combo.setCurrentText("chroma")
        tab.stage_editor.ok_button.click()
        assert "chroma needs a 1x model" in tab.problems_label.text()
        assert window.save() is False
        assert not list(models.glob("*.multi.json"))
        assert "Not saved" in window.result_label.text()
    finally:
        _close(window)


# Bugs caught: 0, False positives: 0
def test_save_is_disabled_while_the_server_restarts(app, settings, models):
    _write(models / "P.multi.json", {"stages": [{"model": UP2}]})
    tray = TrayApp(settings)
    try:
        tray.open_config()
        window = tray.config_window
        tray._set_status("Restarting server…", busy=True)
        assert not window.save_button.isEnabled()
        _select(window, "P")
        _type(window.presets_tab.description_edit, "later")
        assert not window.save()
        assert "description" not in _read(models / "P.multi.json")
        tray._set_status("Running")
        assert window.save_button.isEnabled()
    finally:
        _close(tray.config_window)
        tray.tray.hide()


class _ExtraTab(QWidget):
    """Another models-folder tab on the shared save path."""

    changed = Signal()

    def __init__(self, order: list, *, writes: bool):
        super().__init__()
        self.order, self.writes = order, writes
        self.pending = False
        self.reloaded: list[str] = []

    def reload(self, models_dir: str) -> None:
        self.reloaded.append(models_dir)
        self.pending = False

    def has_changes(self) -> bool:
        return self.pending

    def save(self) -> TabSaveReport:
        self.order.append("extra")
        self.pending = False
        if self.writes:
            return TabSaveReport(saved=["Saved auto.json"])
        return TabSaveReport(skipped=["auto.json: a range has no model"])


# Bugs caught: 0, False positives: 0
def test_another_tab_joins_the_single_save_and_restart(app, settings, models, monkeypatch):
    from relay_server import presets_window

    _write(models / "P.multi.json", {"stages": [{"model": UP2}]})
    order: list[str] = []
    original_save = presets_window.PresetsTab.save

    def presets_save(self):
        order.append("presets")
        return original_save(self)

    monkeypatch.setattr(presets_window.PresetsTab, "save", presets_save)
    window = _window(settings)
    saved = []
    window.saved.connect(lambda: saved.append(True))
    try:
        extra = _ExtraTab(order, writes=True)
        window.add_tab(extra, "Extra")
        assert extra.reloaded == [str(models)]
        assert [window.tab_widget.tabText(i) for i in range(window.tab_widget.count())] == [
            "Server", "Presets", "Auto", "Extra",
        ]
        # Only the other tab has changes: it alone saves, and the server restarts.
        extra.pending = True
        assert window.has_changes()
        assert window.save()
        assert order == ["extra"] and saved == [True]
        assert "Saved auto.json" in window.result_label.text()
        # Both pending: presets save first; skipped items are reported too.
        order.clear()
        failing = _ExtraTab(order, writes=False)
        window.add_tab(failing, "Other")
        _select(window, "P")
        _type(window.presets_tab.description_edit, "x")
        failing.pending = True
        assert window.save()
        assert order == ["presets", "extra"]
        assert saved == [True, True]
        assert "auto.json: a range has no model" in window.result_label.text()
        # A save in which only skipped items remain requests no restart.
        failing.pending = True
        assert not window.save()
        assert saved == [True, True]
    finally:
        _close(window)


# Bugs caught: 0, False positives: 0
def test_limit_field_round_trips_three_states(app):
    from relay_server.presets_window import LimitEdit

    edit = LimitEdit("Default (2159)")
    try:
        for value in (DEFAULT, None, 1080, DEFAULT):
            edit.set_value(value)
            assert edit.value() == value if value is not None else edit.value() is None
        assert edit.mode.itemText(0) == "Default (2159)"
    finally:
        edit.deleteLater()


# Bugs caught: 0, False positives: 1
def test_an_open_stage_editor_is_never_dropped_by_save_or_close(app, settings, models):
    _write(models / "Edited.multi.json", {"stages": [{"model": UP2}]})
    target = _write(models / "Other.multi.json", {"stages": [{"model": UP2}]})
    before = target.read_bytes()
    window = _window(settings)
    try:
        tab = window.presets_tab
        _select(window, "Edited")
        _type(tab.description_edit, "saved")
        _select(window, "Other")
        tab.stage_list.setCurrentItem(tab.stage_list.topLevelItem(0))
        tab.edit_stage_button.click()
        tab.stage_editor.notes_edit.setText("typed, not confirmed")
        # Save writes the other preset but leaves the open form and its preset alone.
        assert window.save()
        assert _read(models / "Edited.multi.json")["description"] == "saved"
        assert target.read_bytes() == before
        assert "Other: confirm or cancel the open stage edit first" in window.result_label.text()
        assert tab.stage_editor.isVisible()
        assert tab.stage_editor.notes_edit.text() == "typed, not confirmed"
        # The open form alone counts as unsaved: Close asks first.
        assert window.has_changes()
        window.close()
        assert window.isVisible() and window.discard_bar.isVisible()
        window.keep_button.click()
        tab.stage_editor.ok_button.click()
        assert window.save()
        assert _read(target)["stages"][0]["notes"] == "typed, not confirmed"
        # Cancelling an untouched form leaves nothing pending.
        tab.edit_stage_button.click()
        assert window.has_changes()
        tab.stage_editor.cancel_button.click()
        assert not window.has_changes()
    finally:
        _close(window)


# Bugs caught: 0, False positives: 0
def test_saving_a_new_models_folder_saves_pending_presets_first_then_follows(
    app, settings, models, tmp_path, monkeypatch,
):
    # Migrated from the separate window's "follow a new models folder" test:
    # the folder is now edited in the same window, and one save writes the
    # presets into the folder they were edited in before switching.
    other = tmp_path / "other-models"
    other.mkdir()
    (other / UP2).write_bytes(b"")
    _write(other / "There.multi.json", {"stages": [{"model": UP2}]})
    _write(models / "Here.multi.json", {"stages": [{"model": UP2}]})
    tray, restarts = _tray_with_restarts(app, settings, monkeypatch)
    monkeypatch.setattr("relay_server.tray.configure_file_logging", lambda enabled: None)

    async def scenario():
        tray.open_config()
        window = tray.config_window
        assert window.presets_tab.preset_names() == ["Here"]
        _select(window, "Here")
        _type(window.presets_tab.description_edit, "pending")
        window.server_tab.models_edit.setText(str(other))
        assert window.save()
        await asyncio.sleep(0)
        assert window.models_dir == str(other)
        assert window.folder_label.text() == f"Models folder: {other}"
        assert window.presets_tab.preset_names() == ["There"]
        assert window.presets_tab.isEnabled() and not window.has_changes()
        return window

    try:
        window = asyncio.run(scenario())
        assert _read(models / "Here.multi.json")["description"] == "pending"
        assert settings.models_dir == str(other)
        assert restarts == [True]
    finally:
        _close(tray.config_window)
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_presets_changed_reports_in_memory_names(app, settings, models):
    _write(models / "A.multi.json", {"stages": [{"model": UP2}]})
    window = _window(settings)
    seen = []
    tab = window.presets_tab
    tab.presets_changed.connect(lambda: seen.append(tab.preset_names()))
    try:
        tab.new_button.click()
        _type(tab.name_edit, "B")
        _select(window, "A")
        tab.duplicate_button.click()
        tab.delete_button.click()  # deletes the selected copy
        assert seen == [["A", "New_preset"], ["A", "B"], ["A", "B", "A_copy"], ["A", "B"]]
    finally:
        _close(window)
