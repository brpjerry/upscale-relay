"""The tray's Configure window: Server, Presets and Auto tabs, one save.

A non-modal top-level window (``show()``, never ``exec()``) opened from the
tray menu's "Configure…" or a click on the tray icon. Every edit stays in
memory until the single **Save and restart** button, which saves each tab's
pending changes and asks the tray to restart the server when anything was
written. Closing with unsaved changes shows an inline discard / keep-editing
bar instead of a modal prompt (CLAUDE.md: no nested event loops under qasync).

Each tab implements :class:`~relay_server.presets_window.WindowTab`
(``reload`` / ``has_changes`` / ``save``). The Server tab (``tray.ServerTab``)
is passed in; the Presets (``presets_window.py``) and Auto (``auto_tab.py``)
tabs edit the models folder. Saving runs Presets, Auto, then Server: the
folder tabs write into the folder they show before a new models folder takes
effect. While the Server tab holds an unsaved models-folder change, the folder
tabs are disabled; after a save switches the folder they reload on it.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .auto_tab import AutoTab
from .presets_window import PresetsTab, TabSaveReport, WindowTab  # noqa: F401  (re-exported)

TITLE = "Upscale Relay Server — Configuration"
RESTART_NOTE = "Saving restarts the server and disconnects active playback."
FOLDER_PENDING_NOTE = "Save to switch to the new models folder."
FOLDER_SWITCH_DROPPED = "Unsaved Presets and Auto edits for the previous models folder were discarded."


def _label(text: str = "", role: str | None = None) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    if role:
        label.setProperty("role", role)
    return label


class ConfigWindow(QWidget):
    """Tabs plus one Save-and-restart button.

    ``saved`` fires after a save that wrote anything; the tray restarts the
    server on it. The folder tabs work on ``settings.models_dir``
    (``ServerSettings`` in-process, ``ServiceSettings`` for the systemd unit),
    reread on every :meth:`reload`.
    """

    saved = Signal()

    def __init__(self, settings, server_tab: QWidget, parent: QWidget | None = None):
        super().__init__(parent, Qt.Window)
        self._settings = settings
        self.server_tab = server_tab
        self._tabs: list[WindowTab] = []  # the models-folder tabs, in save order
        self._models_dir: str | None = None
        self._error: str | None = None
        self._allow_close = False
        self._busy = False
        self.setWindowTitle(TITLE)
        self.resize(980, 720)

        self.tab_widget = QTabWidget()
        self.folder_label = _label("", "faint")
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.folder_note = _label(FOLDER_PENDING_NOTE, "dim")
        self.folder_note.hide()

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
        layout.addWidget(self.folder_note)
        layout.addWidget(self.folder_label)
        layout.addWidget(self.error_label)
        layout.addWidget(self.result_label)
        layout.addWidget(self.discard_bar)
        layout.addLayout(buttons)

        self.tab_widget.addTab(server_tab, "Server")
        server_tab.changed.connect(self._tabs_changed)
        self.presets_tab = PresetsTab()
        self.add_tab(self.presets_tab, "Presets")
        self.auto_tab = AutoTab(self.presets_tab)
        self.add_tab(self.auto_tab, "Auto")

    # -- tabs ----------------------------------------------------------------

    def add_tab(self, tab: WindowTab, title: str) -> None:
        """Add a models-folder tab whose pending changes Save-and-restart
        also saves.

        Folder tabs save in the order they were added (Presets first, so a
        later tab sees the presets as just written), all before the Server tab.
        """
        self._tabs.append(tab)
        self.tab_widget.addTab(tab, title)
        tab.changed.connect(self._tabs_changed)
        if self._models_dir is not None:
            tab.reload(self._models_dir)
        self._update_tab_access()

    def _save_order(self) -> list[WindowTab]:
        return [*self._tabs, self.server_tab]

    @property
    def models_dir(self) -> str | None:
        """The models folder the folder tabs edit, as of the last :meth:`reload`."""
        return self._models_dir

    def reload(self) -> None:
        """Reread the settings and the models folder; drops every pending edit."""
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
        self._allow_close = False
        self.result_label.hide()
        self.discard_bar.hide()
        for tab in self._save_order():
            tab.reload(self._models_dir)
        self._update_tab_access()
        self._update_save_button()

    def has_changes(self) -> bool:
        return any(tab.has_changes() for tab in self._save_order())

    def _update_tab_access(self) -> None:
        """Folder tabs are off while the folder is unknown (unreadable
        server.env) or about to change (an unsaved models-folder edit)."""
        # An emptied field is a pending change too ("" is a folder to switch to).
        pending = self.server_tab.models_dir_pending() is not None and not self._error
        for tab in self._tabs:
            # Disables the tab-bar entry and its page.
            self.tab_widget.setTabEnabled(self.tab_widget.indexOf(tab), not self._error and not pending)
        self.folder_note.setVisible(pending)

    # -- saving --------------------------------------------------------------

    def set_server_status(self, status: str, address: str, busy: bool = False) -> None:
        self.server_tab.set_server_status(status, address, busy)
        self.set_server_busy(busy)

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
        for tab in self._save_order():
            if tab.has_changes():
                report: TabSaveReport = tab.save()
                saved += report.saved
                skipped += report.skipped
        notes = []
        if str(self._settings.models_dir) != self._models_dir:
            # The Server tab switched the folder: the folder tabs follow it.
            if any(tab.has_changes() for tab in self._tabs):
                notes.append(FOLDER_SWITCH_DROPPED)
            self._follow_models_dir()
        lines = []
        if not saved and not skipped:
            lines.append("Nothing to save.")
        if saved:
            lines.append("Saved: " + "; ".join(saved) + ". Restarting the server…")
        if skipped:
            lines.append("Not saved (fix and save again):")
            lines += [f"  {line}" for line in skipped]
        self.result_label.setText("\n".join(lines + notes))
        self.result_label.show()
        if saved:
            self.saved.emit()
        return bool(saved)

    def _follow_models_dir(self) -> None:
        self._models_dir = str(self._settings.models_dir)
        self.folder_label.setText(f"Models folder: {self._models_dir}")
        for tab in self._tabs:
            tab.reload(self._models_dir)
        self._update_tab_access()

    def _tabs_changed(self) -> None:
        self.unsaved_label.setVisible(self.has_changes())
        if not self.has_changes():
            self.discard_bar.hide()
        self._update_tab_access()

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
