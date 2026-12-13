"""The tray's "Presets & Auto" window: edit the models folder's presets.

A non-modal top-level window (``show()``, never ``exec()``) opened from the
tray menu. Every edit stays in memory until the single **Save and restart**
button, which saves each tab's pending changes and asks the tray to restart
the server when anything was written. Closing with unsaved changes shows an
inline discard / keep-editing bar instead of a modal prompt (CLAUDE.md: no
nested event loops under qasync).

The window holds one tab per editable area. A tab implements
:class:`WindowTab` (``reload`` / ``has_changes`` / ``save``), and the window's
save runs every tab with changes in order, so another tab (the Auto table)
joins the same Save-and-restart path by implementing that interface and being
passed to :meth:`PresetsWindow.add_tab`.

The preset rules (states, validation, patch-saving, batch saves) are
``upscale_cli.preset_store``'s, shared with ``upscale-cli preset``; this module
only presents them. Like the tray, it imports only the desktop client's Qt-only
theme and widgets (``tests/test_server_tray.py`` holds that line).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from desktop_client.widgets import WheelGuard
from upscale_cli.preset_store import (
    DEFAULT,
    DEFAULT_MAX_HEIGHT,
    INVALID_PRESET_FILE,
    Limit,
    ModelEntry,
    PresetDraft,
    PresetEntry,
    PresetStore,
    StageDraft,
)

_TITLE = "Upscale Relay Server — Presets & Auto"
RESTART_NOTE = "Saving restarts the server and disconnects active playback."
_LIMIT_MAX = 99999


def _label(text: str = "", role: str | None = None) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    if role:
        label.setProperty("role", role)
    return label


# -- the tab interface ---------------------------------------------------------


@dataclass
class TabSaveReport:
    """What one tab's save did: a line per written item and per item left
    unwritten (with why)."""

    saved: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    @property
    def written(self) -> bool:
        return bool(self.saved)


class WindowTab(Protocol):
    """A tab whose pending changes the window's Save-and-restart button saves.

    ``changed`` (a Qt signal) fires whenever ``has_changes`` may have changed.
    ``reload`` drops pending edits and rereads ``models_dir``. ``save`` writes
    every valid pending change, leaves invalid ones pending and marked, and
    reports both; the window restarts the server if any tab wrote anything.
    """

    changed: Signal

    def reload(self, models_dir: str) -> None: ...

    def has_changes(self) -> bool: ...

    def save(self) -> TabSaveReport: ...


# -- limit fields --------------------------------------------------------------


class LimitEdit(QWidget):
    """A height/width limit's three states: default (key absent), no limit
    (``None``) or a number of lines/pixels."""

    changed = Signal()

    _DEFAULT, _NONE, _NUMBER = range(3)

    def __init__(self, default_label: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.mode = QComboBox()
        self.mode.addItems((default_label, "No limit", "At most"))
        self.number = QSpinBox()
        self.number.setRange(1, _LIMIT_MAX)
        self.number.setValue(DEFAULT_MAX_HEIGHT)
        self.number.hide()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.mode, 1)
        layout.addWidget(self.number, 1)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.number.valueChanged.connect(lambda _value: self.changed.emit())

    def _mode_changed(self, index: int) -> None:
        self.number.setVisible(index == self._NUMBER)
        self.changed.emit()

    def value(self) -> Limit:
        index = self.mode.currentIndex()
        if index == self._DEFAULT:
            return DEFAULT
        if index == self._NONE:
            return None
        return self.number.value()

    def set_value(self, value: Limit) -> None:
        blocked = self.blockSignals(True)
        try:
            if value is DEFAULT:
                self.mode.setCurrentIndex(self._DEFAULT)
            elif value is None:
                self.mode.setCurrentIndex(self._NONE)
            else:
                self.number.setValue(min(max(int(value), 1), _LIMIT_MAX))
                self.mode.setCurrentIndex(self._NUMBER)
            self.number.setVisible(self.mode.currentIndex() == self._NUMBER)
        finally:
            self.blockSignals(blocked)


def _scale_text(scale: int | None) -> str:
    return f"{scale}x" if scale else "?"


def _limits_text(stage: StageDraft) -> str:
    parts = []
    for key, short in (("max_height", "h"), ("max_width", "w")):
        value = getattr(stage, key)
        if value is None:
            parts.append(f"{short} no limit")
        elif value is not DEFAULT:
            parts.append(f"{short} ≤{value}")
    return ", ".join(parts) or "model default"


# -- the stage editor -------------------------------------------------------------


class StageEditor(QFrame):
    """Inline editor for one stage (non-modal; shown under the stage list)."""

    accepted = Signal()
    cancelled = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.stage: StageDraft | None = None  # None while adding
        self.position = 1  # 1-based place of the stage being edited or added
        self.heading = _label("", "dim")
        self.model_combo = QComboBox()
        self.channels_combo = QComboBox()
        self.channels_combo.addItems(("rgb", "chroma"))
        self.channels_combo.setToolTip("chroma needs a 1x model")
        self.max_height = LimitEdit("Model default")
        self.max_width = LimitEdit("Model default")
        self.source_edit = QLineEdit()
        self.source_edit.setPlaceholderText("Optional, e.g. a download URL")
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("Optional")
        self.no_models = _label("No .onnx files in the models folder.", "faint")
        self.no_models.hide()

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(8)
        form.addRow(_label("Model", "dim"), self.model_combo)
        form.addRow(_label("Channels", "dim"), self.channels_combo)
        form.addRow(_label("Max height", "dim"), self.max_height)
        form.addRow(_label("Max width", "dim"), self.max_width)
        form.addRow(_label("Source", "dim"), self.source_edit)
        form.addRow(_label("Notes", "dim"), self.notes_edit)

        self.ok_button = QPushButton("OK")
        self.ok_button.setProperty("primary", True)
        self.ok_button.clicked.connect(self._accept)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel)
        buttons = QHBoxLayout()
        buttons.addWidget(self.no_models, 1)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.ok_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.heading)
        layout.addLayout(form)
        layout.addLayout(buttons)
        self.hide()

    def open_for(self, stage: StageDraft | None, models: list[ModelEntry], position: int) -> None:
        """Edit ``stage`` (``None`` adds a new stage at 1-based ``position``)."""
        self.stage, self.position = stage, position
        self.heading.setText(f"Edit stage {position}" if stage else f"New stage {position}")
        self.model_combo.clear()
        for model in models:
            self.model_combo.addItem(f"{model.file}  ({_scale_text(model.scale)})", model.file)
        current = stage.model if stage is not None else None
        if current is not None and self.model_combo.findData(current) < 0:
            # Keep a missing model selectable so editing other fields keeps it.
            self.model_combo.insertItem(0, f"{current}  (missing)", current)
        if current is not None:
            self.model_combo.setCurrentIndex(self.model_combo.findData(current))
        self.channels_combo.setCurrentText(stage.channels if stage else "rgb")
        self.max_height.set_value(stage.max_height if stage else DEFAULT)
        self.max_width.set_value(stage.max_width if stage else DEFAULT)
        self.source_edit.setText((stage.source or "") if stage else "")
        self.notes_edit.setText((stage.notes or "") if stage else "")
        self.no_models.setVisible(self.model_combo.count() == 0)
        self.ok_button.setEnabled(self.model_combo.count() > 0)
        self.show()
        self.model_combo.setFocus()

    def apply_to(self, stage: StageDraft) -> None:
        stage.model = self.model_combo.currentData()
        stage.channels = self.channels_combo.currentText()
        stage.max_height = self.max_height.value()
        stage.max_width = self.max_width.value()
        stage.source = self.source_edit.text().strip() or None
        stage.notes = self.notes_edit.text().strip() or None

    def _accept(self) -> None:
        if self.model_combo.count() == 0:
            return
        self.accepted.emit()

    def _cancel(self) -> None:
        self.stage = None
        self.hide()
        self.cancelled.emit()  # the tab forgets the open edit


# -- the Presets tab ----------------------------------------------------------------


@dataclass(eq=False)
class _Item:
    """One preset in the window: a file on disk, or a new unsaved draft."""

    entry: PresetEntry | None
    draft: PresetDraft | None  # None for an invalid file (delete only)
    errors: tuple[str, ...] = ()  # why the last save left it unwritten

    @property
    def name(self) -> str:
        return self.draft.name if self.draft is not None else self.entry.name

    @property
    def modified(self) -> bool:
        return self.draft is not None and self.draft.is_modified


class PresetsTab(QWidget):
    """Preset list, preset editor and stage editor (implements :class:`WindowTab`)."""

    changed = Signal()
    #: The in-memory preset names changed (for a tab that lists them, e.g. Auto).
    presets_changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.store: PresetStore | None = None
        self.items: list[_Item] = []
        self.deletes: list[str] = []
        self.models: list[ModelEntry] = []
        self._loading = False
        self._stage_edit_item: _Item | None = None  # the preset whose stage editor is open

        self.preset_list = QListWidget()
        self.preset_list.setMinimumWidth(240)
        self.preset_list.currentRowChanged.connect(self._show_current)
        self.new_button = QPushButton("New")
        self.duplicate_button = QPushButton("Duplicate")
        self.rename_button = QPushButton("Rename")
        self.delete_button = QPushButton("Delete")
        self.new_button.clicked.connect(self.new_preset)
        self.duplicate_button.clicked.connect(self.duplicate_preset)
        self.rename_button.clicked.connect(self.rename_preset)
        self.delete_button.clicked.connect(self.delete_preset)
        list_buttons = QHBoxLayout()
        for button in (self.new_button, self.duplicate_button, self.rename_button, self.delete_button):
            list_buttons.addWidget(button)
        left = QVBoxLayout()
        left.addWidget(self.preset_list, 1)
        left.addLayout(list_buttons)

        self.state_label = _label("", "dim")
        self.problems_label = _label("", "dim")
        self.name_edit = QLineEdit()
        self.description_edit = QLineEdit()
        self.description_edit.setPlaceholderText("Optional")
        self.max_height = LimitEdit(f"Default ({DEFAULT_MAX_HEIGHT})")
        self.max_width = LimitEdit("Default (16:9 of max height)")
        self.name_edit.textEdited.connect(self._name_edited)
        self.description_edit.textEdited.connect(self._description_edited)
        self.max_height.changed.connect(lambda: self._limit_edited("max_height", self.max_height))
        self.max_width.changed.connect(lambda: self._limit_edited("max_width", self.max_width))

        self.stage_list = QTreeWidget()
        self.stage_list.setHeaderLabels(("#", "Scale", "Model", "Channels", "Limits"))
        self.stage_list.setRootIsDecorated(False)
        self.stage_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.stage_list.setMinimumHeight(140)
        self.stage_list.setMaximumHeight(240)
        self.stage_list.currentItemChanged.connect(lambda *_: self._update_stage_buttons())
        self.stage_list.itemDoubleClicked.connect(lambda *_: self.edit_stage())
        self.add_stage_button = QPushButton("+ Add")
        self.edit_stage_button = QPushButton("Edit")
        self.up_button = QPushButton("↑")
        self.down_button = QPushButton("↓")
        self.remove_stage_button = QPushButton("Remove")
        self.up_button.setToolTip("Move the stage up")
        self.down_button.setToolTip("Move the stage down")
        self.add_stage_button.clicked.connect(self.add_stage)
        self.edit_stage_button.clicked.connect(self.edit_stage)
        self.up_button.clicked.connect(lambda: self.move_stage(-1))
        self.down_button.clicked.connect(lambda: self.move_stage(1))
        self.remove_stage_button.clicked.connect(self.remove_stage)
        stage_buttons = QHBoxLayout()
        for button in (self.add_stage_button, self.edit_stage_button, self.up_button,
                       self.down_button, self.remove_stage_button):
            stage_buttons.addWidget(button)
        stage_buttons.addStretch(1)
        self.stage_editor = StageEditor()
        self.stage_editor.accepted.connect(self._stage_accepted)
        self.stage_editor.cancelled.connect(self._close_stage_editor)

        self.editor = QWidget()
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        form.addRow(_label("Name", "dim"), self.name_edit)
        form.addRow(_label("Description", "dim"), self.description_edit)
        form.addRow(_label("Max height", "dim"), self.max_height)
        form.addRow(_label("Max width", "dim"), self.max_width)
        editor_layout = QVBoxLayout(self.editor)
        editor_layout.setContentsMargins(0, 0, 0, 0)
        editor_layout.setSpacing(8)
        editor_layout.addLayout(form)
        editor_layout.addWidget(_label("Stages", "dim"))
        editor_layout.addWidget(self.stage_list)
        editor_layout.addLayout(stage_buttons)
        editor_layout.addWidget(self.stage_editor)

        self.empty_label = _label("No presets yet. New creates one.", "faint")
        page = QWidget()
        right = QVBoxLayout(page)
        right.setContentsMargins(0, 0, 8, 0)
        right.setSpacing(8)
        right.addWidget(self.state_label)
        right.addWidget(self.editor)
        right.addWidget(self.problems_label)
        right.addWidget(self.empty_label)
        right.addStretch(1)
        # The stage editor opens below the stages; scroll rather than squeeze.
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setWidget(page)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        layout.addLayout(left, 2)
        layout.addWidget(self.scroll, 3)

        self._wheel_guard = WheelGuard(self, self.scroll.viewport())
        self._show_current(-1)

    # -- WindowTab -------------------------------------------------------------

    def reload(self, models_dir: str) -> None:
        self.store = PresetStore(models_dir)
        self.items = [_Item(entry, entry.draft) for entry in self.store.list_presets()]
        self.deletes = []
        self.models = self.store.list_models()
        self._rebuild_list(0 if self.items else -1)
        self.presets_changed.emit()
        self.changed.emit()

    def has_changes(self) -> bool:
        # An open stage editor holds an edit not yet applied to its preset.
        return (
            bool(self.deletes)
            or self._stage_edit_item is not None
            or any(item.modified for item in self.items)
        )

    def save(self) -> TabSaveReport:
        report = TabSaveReport()
        if self.store is None:
            return report
        editing = self._stage_edit_item
        if editing is not None:
            # Saving it now would drop the stage form's unconfirmed values.
            report.skipped.append(f"{editing.name or '(unnamed)'}: confirm or cancel the open stage edit first")
        pending = [item for item in self.items if item.modified and item is not editing]
        originals = [item.draft.original_name for item in pending]
        deletes = list(self.deletes)
        results = self.store.save_changes([item.draft for item in pending], deletes)
        for name, result in zip(deletes, results[:len(deletes)]):
            if result.written:
                report.saved.append(f"Deleted {name}")
            else:
                report.skipped.append(f"{name}: {'; '.join(result.errors)}")
        # A delete that failed stays pending only while its file still exists.
        self.deletes = [
            name for name, result in zip(deletes, results)
            if not result.written and self._preset_path(name).exists()
        ]
        for item, original, result in zip(pending, originals, results[len(deletes):]):
            item.errors = () if result.written else result.errors
            if result.action == "created":
                report.saved.append(f"Created {result.name}")
            elif result.action == "renamed":
                report.saved.append(f"Renamed {original} to {result.name}")
            elif result.written:
                report.saved.append(f"Saved {result.name}")
            elif result.action == "skipped":
                shown = result.name or original or "(unnamed)"
                report.skipped.append(f"{shown}: {'; '.join(result.errors)}")
        self.models = self.store.list_models()
        self._rebuild_list(self.preset_list.currentRow())
        self.presets_changed.emit()
        self.changed.emit()
        return report

    # -- queries ---------------------------------------------------------------

    def preset_names(self) -> list[str]:
        """The presets as the window holds them (unsaved names included)."""
        return [item.name for item in self.items]

    def usable_preset_names(self) -> list[str]:
        """In-memory presets the server could run as they stand: savable,
        with every stage model present (the Auto tab's choices).

        A saved preset that keeps its name stays usable even while a new or
        renamed draft clashes with it: that draft is the one a save skips.
        """
        if self.store is None:
            return []

        def usable(item: _Item) -> bool:
            draft = item.draft
            if draft is None:
                return False
            others = () if draft.original_name == item.name else self._other_names(item)
            return not self.store.validate(draft, other_presets=others) and not self.store.missing_models(draft)

        return [item.name for item in self.items if usable(item)]

    def current_item(self) -> _Item | None:
        row = self.preset_list.currentRow()
        return self.items[row] if 0 <= row < len(self.items) else None

    def item_text(self, item: _Item) -> str:
        text = item.name + (" *" if item.modified else "")
        note = self._note(item)
        return f"{text}  —  {note}" if note else text

    def _note(self, item: _Item) -> str:
        """The list's note: why the last save skipped it, else its state."""
        if item.errors:
            return "not saved: " + item.errors[0]
        return self._state_note(item)

    def _state_note(self, item: _Item) -> str:
        if item.draft is None:
            return INVALID_PRESET_FILE
        missing = self.store.missing_models(item.draft) if self.store else []
        return "missing model: " + ", ".join(missing) if missing else ""

    @staticmethod
    def _disk_name(item: _Item) -> str | None:
        """The name of the item's file, or ``None`` if it was never saved."""
        if item.draft is not None:
            return item.draft.original_name
        return item.entry.name if item.entry is not None else None

    def _preset_path(self, name: str) -> Path:
        return self.store.models_dir / f"{name}.multi.json"

    def _other_names(self, item: _Item) -> list[str]:
        return [other.name for other in self.items if other is not item and isinstance(other.name, str)]

    def _unique_name(self, base: str) -> str:
        taken = {name.casefold() for name in self.preset_names()}
        taken |= {model.name.casefold() for model in self.models}
        taken |= {name.casefold() for name in self.deletes}
        candidate, number = base, 2
        while candidate.casefold() in taken:
            candidate, number = f"{base}_{number}", number + 1
        return candidate

    # -- list actions ------------------------------------------------------------

    def new_preset(self) -> None:
        if self.store is None:
            return
        self._add_item(_Item(None, PresetDraft(name=self._unique_name("New_preset"))))
        self.name_edit.setFocus()
        self.name_edit.selectAll()

    def duplicate_preset(self) -> None:
        item = self.current_item()
        if item is None or item.draft is None:
            return
        self._add_item(_Item(None, item.draft.copy_as(self._unique_name(f"{item.name}_copy"))))

    def rename_preset(self) -> None:
        """Rename is the name field: focus it with the name selected."""
        item = self.current_item()
        if item is None or item.draft is None:
            return
        self.name_edit.setFocus()
        self.name_edit.selectAll()

    def delete_preset(self) -> None:
        row = self.preset_list.currentRow()
        if not 0 <= row < len(self.items):
            return
        item = self.items.pop(row)
        disk_name = self._disk_name(item)
        if disk_name is not None:
            self.deletes.append(disk_name)
        self._rebuild_list(min(row, len(self.items) - 1))
        self.presets_changed.emit()
        self.changed.emit()

    def _add_item(self, item: _Item) -> None:
        self.items.append(item)
        self._rebuild_list(len(self.items) - 1)
        self.presets_changed.emit()
        self.changed.emit()

    # -- stage actions -------------------------------------------------------------

    def _current_stage_row(self) -> int:
        current = self.stage_list.currentItem()
        return self.stage_list.indexOfTopLevelItem(current) if current is not None else -1

    def add_stage(self) -> None:
        item = self.current_item()
        if item is None or item.draft is None:
            return
        self.models = self.store.list_models()
        row = self._current_stage_row()
        position = (row + 2) if row >= 0 else len(item.draft.stages) + 1
        self.stage_editor.open_for(None, self.models, position)
        self._stage_editor_opened(item)

    def edit_stage(self) -> None:
        item = self.current_item()
        row = self._current_stage_row()
        if item is None or item.draft is None or row < 0:
            return
        self.models = self.store.list_models()
        self.stage_editor.open_for(item.draft.stages[row], self.models, row + 1)
        self._stage_editor_opened(item)

    def _stage_editor_opened(self, item: _Item) -> None:
        self._stage_edit_item = item
        # Scroll to it after the layout has made room for it.
        QTimer.singleShot(0, self, lambda: self.scroll.ensureWidgetVisible(self.stage_editor))
        self.changed.emit()

    def _close_stage_editor(self) -> None:
        was_open = self._stage_edit_item is not None
        self._stage_edit_item = None
        self.stage_editor.stage = None
        self.stage_editor.hide()
        if was_open:
            self.changed.emit()

    def move_stage(self, step: int) -> None:
        item = self.current_item()
        row = self._current_stage_row()
        if item is None or item.draft is None or row < 0:
            return
        target = row + step
        stages = item.draft.stages
        if not 0 <= target < len(stages):
            return
        stages[row], stages[target] = stages[target], stages[row]
        self._edited(stage_row=target)

    def remove_stage(self) -> None:
        item = self.current_item()
        row = self._current_stage_row()
        if item is None or item.draft is None or row < 0:
            return
        stage = item.draft.stages.pop(row)
        if self.stage_editor.stage is stage:
            self._close_stage_editor()
        self._edited(stage_row=min(row, len(item.draft.stages) - 1))

    def _stage_accepted(self) -> None:
        item = self.current_item()
        if item is None or item.draft is None:
            self._close_stage_editor()
            return
        stage = self.stage_editor.stage
        if stage is None or not any(s is stage for s in item.draft.stages):
            stage = StageDraft(model="")
            index = min(max(self.stage_editor.position - 1, 0), len(item.draft.stages))
            item.draft.stages.insert(index, stage)
        self.stage_editor.apply_to(stage)
        self._close_stage_editor()
        self._edited(stage_row=next(i for i, s in enumerate(item.draft.stages) if s is stage))

    # -- field edits ----------------------------------------------------------------

    def _name_edited(self, text: str) -> None:
        item = self.current_item()
        if self._loading or item is None or item.draft is None:
            return
        item.draft.name = text.strip()
        self._edited()
        self.presets_changed.emit()

    def _description_edited(self, text: str) -> None:
        item = self.current_item()
        if self._loading or item is None or item.draft is None:
            return
        item.draft.description = text
        self._edited()

    def _limit_edited(self, key: str, edit: LimitEdit) -> None:
        item = self.current_item()
        if self._loading or item is None or item.draft is None:
            return
        setattr(item.draft, key, edit.value())
        self._edited()

    def _edited(self, stage_row: int | None = None) -> None:
        """Refresh what depends on the current draft after an edit."""
        item = self.current_item()
        if item is None:
            return
        item.errors = ()  # the last save's verdict no longer applies
        list_item = self.preset_list.item(self.preset_list.currentRow())
        if list_item is not None:
            list_item.setText(self.item_text(item))
        if stage_row is not None:
            self._fill_stages(item, stage_row)
        self._show_problems(item)
        self.changed.emit()

    # -- presentation ----------------------------------------------------------------

    def _rebuild_list(self, row: int) -> None:
        blocked = self.preset_list.blockSignals(True)
        try:
            self.preset_list.clear()
            for item in self.items:
                list_item = QListWidgetItem(self.item_text(item))
                list_item.setToolTip(self._note(item) or item.name)
                self.preset_list.addItem(list_item)
            self.preset_list.setCurrentRow(row if 0 <= row < len(self.items) else -1)
        finally:
            self.preset_list.blockSignals(blocked)
        self._show_current(self.preset_list.currentRow())

    def _show_current(self, _row: int) -> None:
        item = self.current_item()
        if item is None or item is not self._stage_edit_item:
            self._close_stage_editor()  # kept open only while its preset stays shown
        editable = item is not None and item.draft is not None
        self.editor.setVisible(item is not None)
        self.editor.setEnabled(editable)
        self.empty_label.setVisible(not self.items and self.store is not None)
        self.duplicate_button.setEnabled(editable)
        self.rename_button.setEnabled(editable)
        self.delete_button.setEnabled(item is not None)
        self.new_button.setEnabled(self.store is not None)
        self._loading = True
        try:
            draft = item.draft if editable else None
            self.name_edit.setText(item.name if item is not None else "")
            self.description_edit.setText(draft.description if draft else "")
            self.max_height.set_value(draft.max_height if draft else DEFAULT)
            self.max_width.set_value(draft.max_width if draft else DEFAULT)
        finally:
            self._loading = False
        if item is None:
            self.state_label.hide()
            self.problems_label.hide()
            self.stage_list.clear()
            return
        self._fill_stages(item, 0)
        self._show_problems(item)

    def _fill_stages(self, item: _Item, row: int) -> None:
        self.stage_list.clear()
        stages = item.draft.stages if item.draft is not None else []
        absent = set(self.store.missing_models(item.draft)) if self.store and stages else set()
        for index, stage in enumerate(stages, start=1):
            scale = self.store.model_scale(stage.model) if self.store else None
            missing = stage.model in absent
            tree_item = QTreeWidgetItem((
                str(index), _scale_text(scale),
                stage.model + ("  (missing)" if missing else ""),
                stage.channels, _limits_text(stage),
            ))
            tree_item.setToolTip(2, stage.notes or stage.source or stage.model)
            self.stage_list.addTopLevelItem(tree_item)
        for column in (0, 1, 3):
            self.stage_list.resizeColumnToContents(column)
        if 0 <= row < len(stages):
            self.stage_list.setCurrentItem(self.stage_list.topLevelItem(row))
        self._update_stage_buttons()

    def _show_problems(self, item: _Item) -> None:
        note = self._state_note(item)
        if item.draft is None:
            note = f"{INVALID_PRESET_FILE}: it can only be deleted."
        self.state_label.setText(note)
        self.state_label.setVisible(bool(note))
        problems: tuple[str, ...] | list[str] = item.errors
        if not problems and item.draft is not None and item.modified and self.store is not None:
            problems = self.store.validate(item.draft, other_presets=self._other_names(item))
        self.problems_label.setText(
            ("Not saved: " if item.errors else "Cannot be saved yet: ") + "; ".join(problems)
            if problems else ""
        )
        self.problems_label.setVisible(bool(problems))

    def _update_stage_buttons(self) -> None:
        item = self.current_item()
        editable = item is not None and item.draft is not None
        row = self._current_stage_row()
        count = len(item.draft.stages) if editable else 0
        self.add_stage_button.setEnabled(editable)
        self.edit_stage_button.setEnabled(editable and row >= 0)
        self.remove_stage_button.setEnabled(editable and row >= 0)
        self.up_button.setEnabled(editable and row > 0)
        self.down_button.setEnabled(editable and 0 <= row < count - 1)


# -- the window ------------------------------------------------------------------------


class PresetsWindow(QWidget):
    """The "Presets & Auto" window: tabs plus one Save-and-restart button.

    ``saved`` fires after a save that wrote anything; the tray restarts the
    server on it. The window works on ``settings.models_dir``
    (``ServerSettings`` in-process, ``ServiceSettings`` for the systemd unit),
    reread on every :meth:`reload`.
    """

    saved = Signal()

    def __init__(self, settings, parent: QWidget | None = None):
        super().__init__(parent, Qt.Window)
        self._settings = settings
        self._tabs: list[WindowTab] = []
        self._models_dir: str | None = None
        self._error: str | None = None
        self._allow_close = False
        self._busy = False
        self.setWindowTitle(_TITLE)
        self.resize(980, 700)

        self.tab_widget = QTabWidget()
        self.folder_label = _label("", "faint")
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.discard_bar = QFrame()
        self.discard_label = _label("You have unsaved changes. Discard them?")
        self.keep_button = QPushButton("Keep editing")
        self.discard_button = QPushButton("Discard changes")
        self.keep_button.clicked.connect(self.keep_editing)
        self.discard_button.clicked.connect(self.discard_and_close)
        bar = QHBoxLayout(self.discard_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(self.discard_label, 1)
        bar.addWidget(self.keep_button)
        bar.addWidget(self.discard_button)
        self.discard_bar.hide()

        self.result_label = _label("", "dim")
        self.result_label.hide()
        self.error_label = _label()
        self.error_label.hide()
        self.unsaved_label = _label("Unsaved changes", "dim")
        self.unsaved_label.hide()
        self.save_button = QPushButton("Save and restart")
        self.save_button.setProperty("primary", True)
        self.save_button.clicked.connect(self.save)
        close_button = QPushButton("Close")
        close_button.setAutoDefault(False)
        close_button.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addWidget(self.unsaved_label)
        buttons.addStretch(1)
        note = _label(RESTART_NOTE, "faint")
        note.setWordWrap(False)
        buttons.addWidget(note)
        buttons.addWidget(close_button)
        buttons.addWidget(self.save_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(10)
        layout.addWidget(self.tab_widget, 1)
        layout.addWidget(self.folder_label)
        layout.addWidget(self.error_label)
        layout.addWidget(self.result_label)
        layout.addWidget(self.discard_bar)
        layout.addLayout(buttons)

        self.presets_tab = PresetsTab()
        self.add_tab(self.presets_tab, "Presets")

    # -- tabs ----------------------------------------------------------------

    def add_tab(self, tab: WindowTab, title: str) -> None:
        """Add a tab whose pending changes Save-and-restart also saves.

        Tabs save in the order they were added (Presets first, so a later
        tab sees the presets as just written).
        """
        self._tabs.append(tab)
        self.tab_widget.addTab(tab, title)
        tab.changed.connect(self._tabs_changed)
        if self._models_dir is not None:
            tab.reload(self._models_dir)

    @property
    def models_dir(self) -> str | None:
        """The models folder the tabs edit, as of the last :meth:`reload`."""
        return self._models_dir

    def reload(self) -> None:
        """Reread the configured models folder; drops every pending edit."""
        self._error = None
        if hasattr(self._settings, "load"):  # ServiceSettings: server.env may have changed
            self._settings.load()
            # Unreadable server.env: the unit's real models folder is unknown.
            self._error = getattr(self._settings, "error", None)
        self._models_dir = str(self._settings.models_dir)
        self.folder_label.setText(f"Models folder: {self._models_dir}")
        self.error_label.setText(self._error or "")
        self.error_label.setVisible(bool(self._error))
        self.folder_label.setVisible(not self._error)
        self.tab_widget.setEnabled(not self._error)
        self._allow_close = False
        self.result_label.hide()
        self.discard_bar.hide()
        for tab in self._tabs:
            tab.reload(self._models_dir)
        self._update_save_button()

    def has_changes(self) -> bool:
        return any(tab.has_changes() for tab in self._tabs)

    # -- saving --------------------------------------------------------------

    def set_server_busy(self, busy: bool) -> None:
        """Saving is off while the server (re)starts: the restart it asks for
        would be dropped."""
        self._busy = busy
        self._update_save_button()

    def _update_save_button(self) -> None:
        self.save_button.setEnabled(not self._busy and not self._error)

    def save(self) -> bool:
        """Save every tab's pending changes; True (and ``saved``) if anything
        was written."""
        if not self.save_button.isEnabled():
            return False
        self.discard_bar.hide()
        saved: list[str] = []
        skipped: list[str] = []
        for tab in self._tabs:
            if tab.has_changes():
                report = tab.save()
                saved += report.saved
                skipped += report.skipped
        lines = []
        if not saved and not skipped:
            lines.append("Nothing to save.")
        if saved:
            lines.append("Saved: " + "; ".join(saved) + ". Restarting the server…")
        if skipped:
            lines.append("Not saved (fix and save again):")
            lines += [f"  {line}" for line in skipped]
        self.result_label.setText("\n".join(lines))
        self.result_label.show()
        if saved:
            self.saved.emit()
        return bool(saved)

    def _tabs_changed(self) -> None:
        self.unsaved_label.setVisible(self.has_changes())
        if not self.has_changes():
            self.discard_bar.hide()

    # -- closing -------------------------------------------------------------

    def keep_editing(self) -> None:
        self.discard_bar.hide()

    def discard_and_close(self) -> None:
        self.discard_bar.hide()
        self.reload()
        self._allow_close = True
        try:
            self.close()
        finally:
            self._allow_close = False

    def release(self) -> None:
        """Let the next close through without asking (the tray is quitting)."""
        self._allow_close = True

    def closeEvent(self, event) -> None:
        # Synchronous slot, never a nested loop: unsaved changes keep the
        # window open with an inline Discard / Keep editing bar.
        try:
            if self._allow_close or not self.has_changes():
                event.accept()
                return
            event.ignore()
            self.discard_bar.show()
            self.discard_button.setFocus()
        except Exception:  # an exception escaping a Qt virtual aborts the process
            event.accept()
