"""Offscreen coverage for the Auto tab of the tray's Configure window."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("qasync")

from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from relay_server import autostart
from relay_server.auto_tab import AutoTab
from relay_server.gui_settings import ServerSettings
from relay_server.server import discover_models
from relay_server.tray import TrayApp
from upscale_cli.auto_config import INVALID_MESSAGE, AutoRange
from upscale_cli.preset_store import PresetStore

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
    _write(folder / "Anime.multi.json", {"stages": [{"model": UP2}, {"model": CLEAN1}]})
    return folder


@pytest.fixture()
def settings(models):
    s = ServerSettings(scope="test-auto-tab")
    s.models_dir = str(models)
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


def _write(path: Path, data) -> Path:
    path.write_text(data if isinstance(data, str) else json.dumps(data, indent=2), encoding="utf-8")
    return path


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _type(edit, text: str) -> None:
    edit.setText(text)
    edit.textEdited.emit(text)


def _auto_tab(tray: TrayApp) -> AutoTab:
    tray.open_config()
    window = tray.config_window
    tab = window.tab_widget.widget(window.tab_widget.count() - 1)
    assert isinstance(tab, AutoTab)
    assert window.tab_widget.tabText(window.tab_widget.count() - 1) == "Auto"
    return tab


def _save(tray: TrayApp) -> bool:
    """Press Save and restart inside a running loop (the restart is a task)."""

    async def press():
        result = tray.config_window.save()
        await asyncio.sleep(0)
        return result

    return asyncio.run(press())


def _rows(tab: AutoTab) -> list[tuple[int | None, str]]:
    """Each range as the tab shows it: (bound box value or None, dropdown text)."""
    return [
        (row.spin.value() if row.spin is not None else None, row.combo.currentText())
        for row in tab.rows
    ]


def _pick(tab: AutoTab, index: int, name: str) -> None:
    combo = tab.rows[index].combo
    position = combo.findData(name)
    assert position >= 0, f"{name} is not offered"
    combo.setCurrentIndex(position)


def _select_preset(tray: TrayApp, name: str) -> None:
    presets = tray.config_window.presets_tab
    presets.preset_list.setCurrentRow(presets.preset_names().index(name))


# Bugs caught: 0, False positives: 0
def test_loads_table_edits_and_saves_ranges(tray, models):
    _write(models / "auto.json", {"ranges": [
        {"max_height": 479, "model": "Anime"},
        {"max_height": 1080, "model": "2x_Up"},
        {"max_height": None, "model": "passthrough"},
    ]})
    tab = _auto_tab(tray)
    assert _rows(tab) == [(479, "Anime"), (1080, "2x_Up"), (None, "Passthrough")]
    assert tab.note_label.isHidden() and not tab.has_changes()
    # Every bounded range can be removed; "above" cannot while they exist.
    assert [row.remove is not None for row in tab.rows] == [True, True, False]
    # Passthrough, presets, then models.
    combo = tab.rows[0].combo
    assert [combo.itemData(i) for i in range(combo.count())] == [
        "passthrough", "Anime", "1x_Clean", "2x_Up", "4x_Big",
    ]

    tab.rows[1].spin.setValue(720)
    _pick(tab, 1, "4x_Big")
    _pick(tab, 2, "1x_Clean")
    assert tab.has_changes() and tray.config_window.has_changes()
    assert _save(tray)
    assert _read(models / "auto.json") == {"ranges": [
        {"max_height": 479, "model": "Anime"},
        {"max_height": 720, "model": "4x_Big"},
        {"max_height": None, "model": "1x_Clean"},
    ]}
    assert tray.restarts == [True]
    assert not tab.has_changes()
    assert "Saved auto.json" in tray.config_window.result_label.text()


# Bugs caught: 0, False positives: 0
def test_first_add_on_empty_table_adds_above_passthrough(tray, models):
    tab = _auto_tab(tray)
    assert tab.rows == [] and not tab.empty_label.isHidden()
    tab.add_button.click()
    assert _rows(tab) == [(479, "Passthrough"), (None, "Passthrough")]
    assert tab.empty_label.isHidden()
    _pick(tab, 0, "Anime")
    # A second Add proposes the next bound above the highest one.
    tab.add_button.click()
    assert _rows(tab) == [(479, "Anime"), (720, "Passthrough"), (None, "Passthrough")]
    assert not (models / "auto.json").exists()
    assert _save(tray)
    assert _read(models / "auto.json") == {"ranges": [
        {"max_height": 479, "model": "Anime"},
        {"max_height": 720, "model": "passthrough"},
        {"max_height": None, "model": "passthrough"},
    ]}


# Bugs caught: 0, False positives: 0
def test_emptying_the_table_deletes_the_file(tray, models):
    _write(models / "auto.json", {"ranges": [
        {"max_height": 720, "model": "2x_Up"},
        {"max_height": None, "model": "passthrough"},
    ]})
    tab = _auto_tab(tray)
    tab.rows[0].remove.click()
    # "Above" alone is a valid table and becomes removable.
    assert _rows(tab) == [(None, "Passthrough")]
    assert tab.rows[0].remove is not None
    tab.rows[0].remove.click()
    assert tab.rows == [] and tab.has_changes()
    assert _save(tray)
    assert not (models / "auto.json").exists()
    assert tray.restarts == [True]
    assert "Deleted auto.json" in tray.config_window.result_label.text()


# Bugs caught: 0, False positives: 0
def test_missing_model_is_shown_and_untouched_file_survives_other_saves(tray, models):
    original = (
        '{"ranges": [{"max_height": 479, "model": "Gone"},\n'
        '  {"max_height": null, "model": "2x_Up"}]}'
    )
    _write(models / "auto.json", original)
    tab = _auto_tab(tray)
    # The range keeps its place and model; the note uses the server's wording.
    assert _rows(tab) == [(479, "Gone (missing)"), (None, "2x_Up")]
    assert tab.note_label.text() == (
        f"Auto disabled: the range up to 479 lines uses 'Gone', which was not found in {models}"
    )
    assert not tab.has_changes()
    # An unrelated preset edit saves; auto.json keeps its exact bytes.
    _select_preset(tray, "Anime")
    _type(tray.config_window.presets_tab.description_edit, "edited")
    assert _save(tray)
    assert _read(models / "Anime.multi.json")["description"] == "edited"
    assert (models / "auto.json").read_text(encoding="utf-8") == original
    assert "auto.json" not in tray.config_window.result_label.text()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("content", [
    "{not json",
    json.dumps({"ranges": [{"max_height": 720, "model": "2x_Up"}]}),  # no "above"
    json.dumps({"rows": []}),
])
def test_malformed_file_shows_generic_note_and_survives_other_saves(tray, models, content):
    _write(models / "auto.json", content)
    tab = _auto_tab(tray)
    assert tab.rows == []
    assert tab.note_label.text() == INVALID_MESSAGE
    assert not tab.has_changes()
    _select_preset(tray, "Anime")
    _type(tray.config_window.presets_tab.description_edit, "edited")
    assert _save(tray)
    assert (models / "auto.json").read_text(encoding="utf-8") == content
    # Building a new table replaces the invalid file.
    tab.add_button.click()
    assert _save(tray)
    assert _read(models / "auto.json")["ranges"][-1] == {"max_height": None, "model": "passthrough"}


# Bugs caught: 0, False positives: 0
def test_renaming_a_used_preset_marks_the_range_missing_before_saving(tray, models):
    _write(models / "auto.json", {"ranges": [
        {"max_height": 479, "model": "Anime"},
        {"max_height": None, "model": "passthrough"},
    ]})
    tab = _auto_tab(tray)
    _select_preset(tray, "Anime")
    _type(tray.config_window.presets_tab.name_edit, "Anime_v2")
    # Live: the old name is gone from the window, the new one is offered.
    assert _rows(tab) == [(479, "Anime (missing)"), (None, "Passthrough")]
    assert tab.rows[0].combo.findData("Anime_v2") >= 0
    assert "uses 'Anime', which was not found" in tab.note_label.text()


# Bugs caught: 0, False positives: 0
def test_invalid_auto_edit_is_not_written_while_a_preset_edit_is(tray, models):
    original = json.dumps({"ranges": [
        {"max_height": 479, "model": "Anime"},
        {"max_height": 1080, "model": "2x_Up"},
        {"max_height": None, "model": "passthrough"},
    ]})
    _write(models / "auto.json", original)
    tab = _auto_tab(tray)
    tab.rows[1].spin.setValue(400)  # below the previous range's bound
    assert "Cannot be saved yet: range bounds must be in strictly ascending order" == tab.note_label.text()
    _select_preset(tray, "Anime")
    _type(tray.config_window.presets_tab.description_edit, "edited")
    assert _save(tray)
    assert tray.restarts == [True]
    assert _read(models / "Anime.multi.json")["description"] == "edited"
    assert (models / "auto.json").read_text(encoding="utf-8") == original
    # The Auto edit stays pending and marked, and the report names it.
    assert tab.has_changes()
    assert tab.note_label.text().startswith("Not saved: range bounds must be in strictly ascending order")
    result = tray.config_window.result_label.text()
    assert "auto.json: range bounds must be in strictly ascending order" in result
    # Only the skipped Auto table left: no restart.
    assert not _save(tray)
    assert tray.restarts == [True]


# Bugs caught: 0, False positives: 0
def test_auto_validates_against_the_presets_as_the_same_save_leaves_them(tray, models):
    tab = _auto_tab(tray)
    presets = tray.config_window.presets_tab
    # An unsaved new preset is offered once it could run.
    presets.new_button.click()
    _type(presets.name_edit, "Fresh")
    assert tab.choices() == ["passthrough", "Anime", "1x_Clean", "2x_Up", "4x_Big"]
    presets.add_stage_button.click()
    editor = presets.stage_editor
    editor.model_combo.setCurrentIndex(editor.model_combo.findData(UP4))
    editor.ok_button.click()
    assert "Fresh" in tab.choices()
    tab.add_button.click()
    _pick(tab, 0, "Fresh")
    # A rename the same save performs: Auto must not point at the old name.
    _select_preset(tray, "Anime")
    _type(presets.name_edit, "Anime_v2")
    tab.add_button.click()
    _pick(tab, 1, "Anime_v2")
    assert tab.note_label.isHidden()
    assert _save(tray)
    assert (models / "Fresh.multi.json").exists() and (models / "Anime_v2.multi.json").exists()
    assert _read(models / "auto.json") == {"ranges": [
        {"max_height": 479, "model": "Fresh"},
        {"max_height": 720, "model": "Anime_v2"},
        {"max_height": None, "model": "passthrough"},
    ]}


# Bugs caught: 0, False positives: 0
def test_auto_edit_is_skipped_when_its_preset_fails_to_save(tray, models):
    tab = _auto_tab(tray)
    presets = tray.config_window.presets_tab
    _select_preset(tray, "Anime")
    _type(presets.name_edit, "Anime_v2")
    tab.add_button.click()
    _pick(tab, 0, "Anime_v2")
    # The preset's rename fails at save time (a file took the name meanwhile).
    _write(models / "Anime_v2.multi.json", "{taken")
    assert not _save(tray)  # nothing was written: no restart
    assert not (models / "auto.json").exists()
    assert tab.has_changes()
    assert "uses 'Anime_v2', which was not found" in tab.note_label.text()


# Bugs caught: 0, False positives: 0
def test_presets_the_server_would_skip_are_not_offered(tray, models):
    # The server omits presets with a missing stage model or a broken file, so
    # a range using one disables Auto there; the tab says so the same way.
    _write(models / "Partial.multi.json", {"stages": [{"model": UP2}, {"model": "absent.onnx"}]})
    _write(models / "Broken.multi.json", "{not json")
    _write(models / "auto.json", {"ranges": [
        {"max_height": 479, "model": "Partial"},
        {"max_height": None, "model": "passthrough"},
    ]})
    tab = _auto_tab(tray)
    assert tab.choices() == ["passthrough", "Anime", "1x_Clean", "2x_Up", "4x_Big"]
    assert _rows(tab) == [(479, "Partial (missing)"), (None, "Passthrough")]
    assert "uses 'Partial', which was not found" in tab.note_label.text()


# Bugs caught: 0, False positives: 0
def test_a_model_with_a_wrong_settings_file_is_neither_offered_nor_saved(tray, models):
    _write(models / "2x_Up.json", {"scale_factor": 2, "value_range": [0, 1]})
    _write(models / "4x_Big.json", {"scale_factor": 4, "value_range": 5})
    original = json.dumps({"ranges": [
        {"max_height": 479, "model": "4x_Big"},
        {"max_height": None, "model": "2x_Up"},
    ]})
    _write(models / "auto.json", original)
    tab = _auto_tab(tray)
    assert "4x_Big" not in tab.choices()
    # The model is there: the tab names the settings file, and what is wrong in it.
    assert _rows(tab) == [(479, "4x_Big (settings file is wrong)"), (None, "2x_Up")]
    note = tab.note_label.text()
    assert "uses '4x_Big', but its settings file is wrong" in note
    assert "4x_Big.json" in note and "value_range" in note and "not found" not in note
    # An edit elsewhere in the table does not get it past the save.
    tab.rows[0].spin.setValue(720)
    assert not _save(tray)
    assert (models / "auto.json").read_text(encoding="utf-8") == original
    _pick(tab, 0, "2x_Up")
    assert _save(tray)
    # The tab, upscale-cli and the server agree on what a range may use.
    models_found, presets_found = PresetStore(models).available()
    assert set(tab.choices()) == {"passthrough"} | models_found | presets_found
    assert models_found | presets_found == set(discover_models(str(models)))


# Bugs caught: 0, False positives: 0
def test_a_model_whose_settings_file_is_a_broken_link_is_not_offered(tray, models):
    link = models / "4x_Big.json"
    try:
        link.symlink_to(models / "gone.json")
    except OSError:
        pytest.skip("this user cannot create links")
    _write(models / "auto.json", {"ranges": [
        {"max_height": 479, "model": "4x_Big"},
        {"max_height": None, "model": "2x_Up"},
    ]})
    tab = _auto_tab(tray)
    assert "4x_Big" not in tab.choices()
    # Reported like any other settings file the server cannot read.
    assert _rows(tab)[0] == (479, "4x_Big (settings file is wrong)")
    assert "4x_Big.json" in tab.note_label.text()
    # The tab, upscale-cli and the server agree on what a range may use.
    models_found, presets_found = PresetStore(models).available()
    assert set(tab.choices()) == {"passthrough"} | models_found | presets_found
    assert models_found | presets_found == set(discover_models(str(models)))


# Bugs caught: 0, False positives: 0
def test_a_preset_the_server_accepts_is_offered_whatever_its_file_name(tray, models):
    # The Presets tab would not create this name, but the server runs the file.
    _write(models / ".Mine.multi.json", {"stages": [{"model": UP2}]})
    _write(models / "auto.json", {"ranges": [
        {"max_height": 479, "model": ".Mine"},
        {"max_height": None, "model": "passthrough"},
    ]})
    tab = _auto_tab(tray)
    assert _rows(tab) == [(479, ".Mine"), (None, "Passthrough")] and tab.note_label.isHidden()
    tab.rows[0].spin.setValue(720)
    assert _save(tray)
    assert _read(models / "auto.json")["ranges"][0] == {"max_height": 720, "model": ".Mine"}
    assert tab.note_label.isHidden()


# Bugs caught: 0, False positives: 0
def test_presets_and_models_the_server_rejects_are_not_offered(tray, models):
    # chroma needs a 1x model: the server refuses this preset at startup.
    _write(models / "Chroma2x.multi.json", {"stages": [{"model": UP2, "channels": "chroma"}]})
    # The server reserves both names; passthrough is offered once, as itself.
    (models / "Auto.onnx").write_bytes(b"")
    (models / "passthrough.onnx").write_bytes(b"")
    _write(models / "auto.json", {"ranges": [
        {"max_height": 479, "model": "Anime"},
        {"max_height": None, "model": "passthrough"},
    ]})
    tab = _auto_tab(tray)
    assert tab.choices() == ["passthrough", "Anime", "1x_Clean", "2x_Up", "4x_Big"]
    # A table using the rejected preset (it cannot be picked) is not written.
    tab.ranges[0] = AutoRange(479, "Chroma2x")
    assert not _save(tray)
    assert _read(models / "auto.json")["ranges"][0]["model"] == "Anime"
    assert "uses 'Chroma2x', which was not found" in tab.note_label.text()
    # An unsaved draft the Presets tab cannot save is not offered.
    presets = tray.config_window.presets_tab
    _select_preset(tray, "Anime")
    _type(presets.name_edit, "Auto")
    assert "Auto" not in tab.choices() and "Anime" not in tab.choices()


# Bugs caught: 0, False positives: 0
def test_fixing_the_presets_tab_replaces_a_stale_not_saved_note(tray, models):
    tab = _auto_tab(tray)
    presets = tray.config_window.presets_tab
    presets.new_button.click()
    _type(presets.name_edit, "Fresh")
    presets.add_stage_button.click()
    presets.stage_editor.model_combo.setCurrentIndex(presets.stage_editor.model_combo.findData(UP4))
    presets.stage_editor.ok_button.click()
    tab.add_button.click()
    _pick(tab, 0, "Fresh")
    # An open stage edit holds the new preset back, so Auto cannot save either.
    presets.add_stage_button.click()
    assert not _save(tray)
    assert not (models / "Fresh.multi.json").exists() and not (models / "auto.json").exists()
    assert tab.note_label.text().startswith("Not saved: Auto disabled: the range up to 479 lines uses 'Fresh'")
    # Closing the stage edit makes the table savable again; the note says so.
    presets.stage_editor.cancel_button.click()
    assert tab.note_label.isHidden()
    assert _save(tray)
    assert _read(models / "auto.json")["ranges"][0] == {"max_height": 479, "model": "Fresh"}


# Bugs caught: 0, False positives: 0
def test_a_clashing_draft_does_not_hide_the_saved_preset(tray, models):
    tab = _auto_tab(tray)
    presets = tray.config_window.presets_tab
    presets.new_button.click()
    _type(presets.name_edit, "anime")  # clashes with the saved Anime preset
    presets.add_stage_button.click()
    presets.stage_editor.model_combo.setCurrentIndex(presets.stage_editor.model_combo.findData(UP4))
    presets.stage_editor.ok_button.click()
    # The save would skip the new draft, not the saved preset.
    assert "Anime" in tab.choices() and "anime" not in tab.choices()
