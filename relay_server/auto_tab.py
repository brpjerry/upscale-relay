"""The "Auto" tab of the tray's "Presets & Auto" window: edit ``auto.json``.

The table is an ordered list of ranges, each "Up to [N] lines → [model]",
ending with "Above → [model]". Each dropdown offers Passthrough, the presets
the window holds in memory (unsaved new and renamed ones included, so the
Presets tab's edits show here at once) and the folder's ``.onnx`` models. A
range whose model is not among them keeps its place and reads
``<name> (missing)`` with the server's wording in the note.

The rules are ``upscale_cli.auto_config``'s, shared with the server and
``upscale-cli auto``: an untouched table never rewrites ``auto.json``; an
edited table is written only when valid against the folder as the window's
save leaves it (the Presets tab saves first); an empty table deletes the file.
Any other problem with the file on disk shows the one generic message and an
empty table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from desktop_client.widgets import WheelGuard
from upscale_cli.auto_config import (
    AUTO_MODEL_NAME,
    INVALID_MESSAGE,
    PASSTHROUGH_MODEL_NAME,
    AutoConfig,
    AutoConfigError,
    AutoRange,
    auto_config_path,
    auto_status,
    check_auto_config,
    missing_model_messages,
    set_range,
    write_auto_config,
)
from upscale_cli.preset_store import PresetState, PresetStore

from .presets_window import PresetsTab, TabSaveReport

_BOUND_MAX = 99999
# Bounds "+ Add range" proposes: the first one above the table's highest.
_BOUND_STEPS = (479, 720, 1080, 1440, 2160)
PASSTHROUGH_LABEL = "Passthrough"
EMPTY_NOTE = "No Auto table: Auto is off. + Add range creates one."


def _label(text: str = "", role: str | None = None) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    if role:
        label.setProperty("role", role)
    return label


def _row_label(text: str) -> QLabel:
    label = _label(text)
    label.setWordWrap(False)
    return label


def model_label(name: str) -> str:
    return PASSTHROUGH_LABEL if name == PASSTHROUGH_MODEL_NAME else name


@dataclass(eq=False)
class RangeRow:
    """The widgets of one range; ``spin`` is ``None`` on the "above" range,
    ``remove`` on an "above" range that cannot be removed."""

    index: int
    spin: QSpinBox | None
    combo: QComboBox
    remove: QPushButton | None


class AutoTab(QWidget):
    """The Auto table editor (implements ``presets_window.WindowTab``)."""

    changed = Signal()

    def __init__(self, presets_tab: PresetsTab, parent: QWidget | None = None):
        super().__init__(parent)
        self.presets_tab = presets_tab
        self.models_dir: str | None = None
        self.ranges: list[AutoRange] = []
        self._baseline: tuple[AutoRange, ...] = ()
        self._model_names: list[str] = []
        self._invalid_file = False  # auto.json exists but is unusable
        self._errors: tuple[str, ...] = ()  # why the last save left the table unwritten
        self.rows: list[RangeRow] = []

        intro = _label(
            "Auto picks a model from the source's height (16:9 equivalent) "
            "and skips upscaling stages the client's screen does not need.",
            "faint",
        )
        self.note_label = _label("", "dim")
        self.note_label.hide()
        self.empty_label = _label(EMPTY_NOTE, "faint")
        self.add_button = QPushButton("+ Add range")
        self.add_button.clicked.connect(self.add_range)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addStretch(1)

        self._rows_holder = QVBoxLayout()
        self._rows_holder.setContentsMargins(0, 0, 0, 0)
        self._rows_widget: QWidget | None = None
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 8, 0)
        column.setSpacing(10)
        column.addWidget(intro)
        column.addLayout(self._rows_holder)
        column.addWidget(self.empty_label)
        column.addLayout(buttons)
        column.addWidget(self.note_label)
        column.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setWidget(page)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.scroll)

        # Rows are rebuilt later; each new combo and spin box is guarded too.
        self._wheel_guard = WheelGuard(self, self.scroll.viewport())
        # ``changed`` accompanies every ``presets_changed`` and also covers
        # stage edits, which can make a preset usable or not without a rename.
        presets_tab.changed.connect(self._presets_edited)
        self._rebuild_rows()

    # -- WindowTab -------------------------------------------------------------

    def reload(self, models_dir: str) -> None:
        self.models_dir = models_dir
        self._model_names = self._scan_models()
        status = auto_status(models_dir, self._disk_available())
        self._invalid_file = status.state == "invalid"
        self.ranges = list(status.config.ranges) if status.config else []
        self._baseline = tuple(self.ranges)
        self._errors = ()
        self._rebuild_rows()
        self.changed.emit()

    def has_changes(self) -> bool:
        return tuple(self.ranges) != self._baseline

    def save(self) -> TabSaveReport:
        report = TabSaveReport()
        if self.models_dir is None or not self.has_changes():
            return report
        config = self.config()
        # The Presets tab saved first: the folder now holds what the save leaves.
        self._model_names = self._scan_models()
        try:
            check_auto_config(config)
            errors = missing_model_messages(config, self._disk_available(), self.models_dir)
        except AutoConfigError as err:
            errors = [str(err)]
        if not errors:
            existed = auto_config_path(self.models_dir).exists()
            try:
                write_auto_config(self.models_dir, config)
            except (OSError, AutoConfigError) as err:
                errors = [f"cannot write auto.json: {err}"]
            else:
                if config:
                    report.saved.append("Saved auto.json")
                elif existed:
                    report.saved.append("Deleted auto.json (Auto off)")
                self._baseline = tuple(self.ranges)
                self._invalid_file = False
        self._errors = tuple(errors)
        if errors:
            report.skipped.append("auto.json: " + "; ".join(errors))
        self._refresh_choices()
        self.changed.emit()
        return report

    # -- queries ---------------------------------------------------------------

    def config(self) -> AutoConfig:
        """The table as edited (possibly malformed while being edited)."""
        return AutoConfig(tuple(self.ranges))

    def choices(self) -> list[str]:
        """Model names a range may pick: passthrough, presets, then models."""
        models = set(self._model_names)
        presets = [name for name in self.presets_tab.usable_preset_names() if name not in models]
        return [PASSTHROUGH_MODEL_NAME, *presets, *self._model_names]

    def problems(self) -> list[str]:
        """Why the table cannot be saved (or the file's state when untouched)."""
        if self._errors:
            return list(self._errors)
        if self._invalid_file and not self.has_changes():
            return [INVALID_MESSAGE]
        config = self.config()
        try:
            check_auto_config(config)
        except AutoConfigError as err:
            return [str(err)]
        if self.models_dir is None:
            return []
        return missing_model_messages(config, self.choices(), self.models_dir)

    def _scan_models(self) -> list[str]:
        # The server reserves "Auto" and "passthrough" (offered separately).
        stems = (path.stem for path in Path(self.models_dir).glob("*.onnx"))
        return sorted(
            (stem for stem in stems if stem not in (AUTO_MODEL_NAME, PASSTHROUGH_MODEL_NAME)),
            key=str.casefold,
        )

    def _disk_available(self) -> set[str]:
        """Names the server would find in the folder now (``discover_models``:
        models plus presets that load with every stage model present)."""
        store = PresetStore(self.models_dir)
        return set(self._model_names) | {
            entry.name for entry in store.list_presets()
            if entry.state is PresetState.OK and not store.validate(entry.draft, other_presets=())
        }

    def _next_bound(self) -> int | None:
        top = max((r.max_height for r in self.ranges if r.max_height is not None), default=0)
        for step in _BOUND_STEPS:
            if step > top:
                return step
        return min(top * 2, _BOUND_MAX) if top < _BOUND_MAX else None

    # -- edits -----------------------------------------------------------------

    def add_range(self) -> None:
        """Add a bounded range above the highest one, using Passthrough.

        On an empty table this also adds "Above → Passthrough"."""
        bound = self._next_bound()
        if self.models_dir is None or bound is None:
            return
        try:
            self.ranges = list(set_range(self.config(), bound, PASSTHROUGH_MODEL_NAME).ranges)
        except AutoConfigError:
            # Mid-edit bounds out of order: add it anyway, before "above".
            self.ranges.insert(len(self.ranges) - 1, AutoRange(bound, PASSTHROUGH_MODEL_NAME))
        self._edited(rebuild=True)

    def remove_range(self, index: int) -> None:
        """Remove a range; "above" goes only once no bounded range is left."""
        if not 0 <= index < len(self.ranges):
            return
        if self.ranges[index].max_height is None and len(self.ranges) > 1:
            return
        del self.ranges[index]
        self._edited(rebuild=True)

    def _bound_edited(self, index: int, value: int) -> None:
        if 0 <= index < len(self.ranges):
            self.ranges[index] = AutoRange(value, self.ranges[index].model)
            self._edited()

    def _presets_edited(self) -> None:
        # The last save's verdict depended on the presets; show the live one.
        self._errors = ()
        self._refresh_choices()

    def _model_edited(self, index: int, combo: QComboBox) -> None:
        name = combo.currentData()
        if 0 <= index < len(self.ranges) and isinstance(name, str):
            self.ranges[index] = AutoRange(self.ranges[index].max_height, name)
            self._edited()

    def _edited(self, rebuild: bool = False) -> None:
        self._errors = ()  # the last save's verdict no longer applies
        if rebuild:
            self._rebuild_rows()
        else:
            self._update_note()
        self.changed.emit()

    # -- presentation ------------------------------------------------------------

    def _rebuild_rows(self) -> None:
        if self._rows_widget is not None:
            self._rows_holder.removeWidget(self._rows_widget)
            self._rows_widget.deleteLater()
        self._rows_widget = QWidget()
        grid = QGridLayout(self._rows_widget)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(3, 1)
        self.rows = []
        bounded = sum(1 for r in self.ranges if r.max_height is not None)
        for index, entry in enumerate(self.ranges):
            combo = QComboBox()
            combo.setMinimumWidth(260)
            spin = None
            if entry.max_height is None:
                grid.addWidget(_row_label("Above  →" if bounded else "Every source height  →"), index, 0, 1, 3)
            else:
                spin = QSpinBox()
                spin.setRange(1, _BOUND_MAX)
                spin.setValue(min(entry.max_height, _BOUND_MAX))
                spin.valueChanged.connect(lambda value, i=index: self._bound_edited(i, value))
                grid.addWidget(_row_label("Up to"), index, 0)
                grid.addWidget(spin, index, 1)
                grid.addWidget(_row_label("lines  →"), index, 2)
            grid.addWidget(combo, index, 3)
            remove = None
            if entry.max_height is not None or not bounded:
                remove = QPushButton("Remove")
                remove.clicked.connect(lambda _checked=False, i=index: self.remove_range(i))
                grid.addWidget(remove, index, 4)
            for widget in (combo, spin):
                if widget is not None:
                    widget.setFocusPolicy(Qt.StrongFocus)
                    widget.installEventFilter(self._wheel_guard)
            row = RangeRow(index, spin, combo, remove)
            combo.currentIndexChanged.connect(lambda _i, i=index, c=combo: self._model_edited(i, c))
            self.rows.append(row)
        self._rows_holder.addWidget(self._rows_widget)
        self.empty_label.setVisible(not self.ranges)
        self.add_button.setEnabled(self.models_dir is not None)
        self._refresh_choices()

    def _refresh_choices(self) -> None:
        """Refill every dropdown from the current presets and models, keeping
        each range's model (shown as ``(missing)`` when it is not offered)."""
        if self.models_dir is None:
            self._update_note()
            return
        choices = self.choices()
        for row in self.rows:
            current = self.ranges[row.index].model if row.index < len(self.ranges) else None
            blocked = row.combo.blockSignals(True)
            try:
                row.combo.clear()
                for name in choices:
                    row.combo.addItem(model_label(name), name)
                if current is not None and current not in choices:
                    row.combo.insertItem(0, f"{current} (missing)", current)
                row.combo.setCurrentIndex(max(row.combo.findData(current), 0))
            finally:
                row.combo.blockSignals(blocked)
        self._update_note()

    def _update_note(self) -> None:
        problems = self.problems()
        if problems and self._errors:
            text = "Not saved: " + "\n".join(problems)
        elif problems and self.has_changes():
            text = "Cannot be saved yet: " + "\n".join(problems)
        else:
            text = "\n".join(problems)
        self.note_label.setText(text)
        self.note_label.setVisible(bool(text))
