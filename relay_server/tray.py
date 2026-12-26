"""System-tray front end for the relay server (Windows, and Linux desktops
with a StatusNotifierItem tray).

Double-clicking the frozen ``upscale-relay-server-gui.exe`` (or running
``relay-server-gui``) starts the server with the last-saved configuration and
drops an icon in the notification area.
The tray menu's "Configure…" (or a click on the icon) opens one tabbed window
(``config_window.py``): Server (execution provider, control port, media library
folders, models folder, reuse of held frames, mDNS, pairing, logging, sign-in
start; :class:`ServerTab`),
Presets (``presets_window.py``) and Auto (``auto_tab.py``). Its one Save and
restart writes every tab's edits and restarts the server in place; only pairing
codes and revoking a device act at once. The whole
GUI uses the OLED palette (``desktop_client.theme.apply_oled_theme``).

On Linux with the packaged systemd user unit installed, the tray controls that
service instead of running a server itself (``user_service.py``): it attaches
to the running unit or starts it, and Quit leaves it running.

The asyncio ``RelayServer`` and the Qt event loop are married with qasync, the
same integration the desktop client uses. ``relay_server.server`` stays free of
any Qt import so the headless ``relay-server`` CLI is unaffected.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QProgressBar,
    QSpinBox,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

# The desktop client's style sheet and custom-painted controls are imported,
# not copied, so the two stay in step; the server GUI lays the OLED palette
# over them. Both modules are Qt-only (no mpv), which is what keeps the server
# GUI free of the client's other dependencies — tests/test_server_tray.py
# holds that line.
from desktop_client import theme
from desktop_client.theme import Icons
from desktop_client.widgets import FlatSwitch, Spinner, StatusDot, WheelGuard

from . import autostart
from .gui_settings import ServerSettings, available_ep_choices
from .instance_lock import (
    TRAY_LOCK_NAME,
    AlreadyRunningError,
    InstanceLock,
    acquire_instance_lock,
)
from .logo import make_icon, paint_logo  # noqa: F401  (re-exported; tests import from here)
from .config_window import ConfigWindow
from .presets_window import TabSaveReport
from .display_mapping import DisplayMapper
from .pairing import CODE_LIFETIME_S, Pairing
from .downloads import default_downloads_dir
from .server import RelayServer
from .server_id import load_or_create_server_id
from .user_service import (
    ServiceError,
    ServiceSettings,
    ServiceState,
    UserService,
    find_user_service,
)

log = logging.getLogger("relay.tray")

_APP_NAME = "Upscale Relay Server"

# Kept alive while file logging is enabled: faulthandler holds this file's fd,
# so reconfiguration redirects faulthandler before closing it.
_diagnostics_log = None
_diagnostics_handler = None
_console_stderr = None
_LOG_MAX_BYTES = 8 * 1024 * 1024
_LOG_BACKUPS = 3

def apply_theme(app: QApplication) -> theme.Theme:
    """Install the OLED black + salmon palette, whatever the system light/dark
    setting (the style sheet also covers the stock widgets only this GUI uses)."""
    return theme.apply_oled_theme(app)


def _label(text: str = "", role: str | None = None) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    if role:
        label.setProperty("role", role)
    return label


class RuntimeSetupDialog(QDialog):
    """Non-modal first-run progress for the large NVIDIA runtime download."""

    status = Signal(str)
    closed = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{_APP_NAME} — NVIDIA setup")
        self.setMinimumWidth(520)
        self._process = None
        self.cancelled = False
        self.failed = False

        heading = QLabel("Setting up the NVIDIA runtime")
        heading.setObjectName("heading")
        self.label = QLabel(
            "Installing the pinned TensorRT/CUDA runtime. This one-time "
            "download is several gigabytes and may take a while."
        )
        self.label.setWordWrap(True)
        self.label.setProperty("role", "dim")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.install_button = QPushButton("Install")
        self.install_button.clicked.connect(self._install)
        self.install_button.hide()
        self._choice: asyncio.Future | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        layout.addWidget(heading)
        layout.addWidget(self.label)
        layout.addWidget(self.progress)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.install_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        self.status.connect(self._set_status)

    def ask(self) -> asyncio.Future:
        """Offer the download rather than start it; resolves True to install.

        Linux, where setup is an explicit choice: CUDA and cuDNN come from
        the system, and passthrough sessions run without the runtime.
        """
        from .runtime_bootstrap import runtime_dir

        self._choice = asyncio.get_running_loop().create_future()
        self.label.setText(
            "Model sessions need ONNX Runtime and TensorRT: a one-time download "
            f"of about 4 GB into {runtime_dir()}. Passthrough sessions work "
            "without it."
        )
        self.progress.hide()
        self.install_button.show()
        self.cancel_button.setText("Not now")
        return self._choice

    def _install(self, _checked: bool = False) -> None:
        self._answer(True)

    def _answer(self, install: bool) -> None:
        if self._choice is None or self._choice.done():
            return
        self._choice.set_result(install)
        self.install_button.hide()
        if install:
            self.label.setText(
                "Installing the pinned ONNX Runtime and TensorRT. This one-time "
                "download is about 4 GB and may take a while."
            )
            self.progress.show()
            self.cancel_button.setText("Cancel")
        else:
            self.hide()

    def _set_status(self, line: str) -> None:
        if line:
            self.label.setText(line[-500:])

    def set_process(self, process) -> None:
        self._process = process
        if self.cancelled:
            self._stop_installer()

    def _stop_installer(self) -> None:
        from .runtime_bootstrap import terminate_process_tree

        if self._process is not None:
            terminate_process_tree(self._process)

    def cancel(self) -> None:
        if self._choice is not None and not self._choice.done():
            self._answer(False)
            return
        self.cancelled = True
        self.label.setText("Cancelling setup…")
        self.cancel_button.setEnabled(False)
        self._stop_installer()
        # Close at once: a dialog that stays up until the installer's pipe
        # drains cannot be closed if that never happens, and a refused close
        # also vetoes QApplication.quit().
        self.hide()

    def reject(self) -> None:
        # Treat the title-bar close gesture exactly like the visible Cancel
        # button; never leave a several-GB installer running invisibly.
        if self.failed:
            self.close_after_failure()
        else:
            self.cancel()

    def show_failure(self, detail: str) -> None:
        self.failed = True
        self.progress.hide()
        self.label.setText(
            "NVIDIA runtime setup failed:\n\n"
            f"{detail or 'No error detail was reported.'}\n\n"
            f"Full log: {diagnostics_log_path()}"
        )
        self.cancel_button.setText("Close")
        self.cancel_button.setEnabled(True)
        self.cancel_button.clicked.disconnect()
        self.cancel_button.clicked.connect(self.close_after_failure)

    def close_after_failure(self, _checked: bool = False) -> None:
        self.hide()
        self.closed.emit()


def _setup_is_explicit() -> bool:
    """Linux asks before the runtime download and runs passthrough without it;
    Windows installs at first launch and needs it."""
    return sys.platform.startswith("linux")


async def ensure_runtime_gui(ep: str = "auto") -> tuple[bool, RuntimeSetupDialog | None]:
    """Install the external runtime without blocking Qt's event loop."""
    from .runtime_bootstrap import activate_runtime, run_installer_process, source_runtime_ready

    linux = _setup_is_explicit()
    # Linux: the managed runtime goes first, so the source check below sees it.
    if linux and activate_runtime():
        return True, None
    if not getattr(sys, "frozen", False) and await asyncio.to_thread(source_runtime_ready, ep):
        return True, None
    if activate_runtime():
        return True, None

    if linux and autostart.AUTOSTART_ARG in sys.argv[1:]:
        # Unattended sign-in: serve passthrough now rather than wait on a
        # question nobody may be there to answer. A manual launch asks.
        log.warning(
            "NVIDIA runtime not installed: only passthrough sessions can run. Run "
            "relay-server --install-nvidia-runtime and relaunch the tray for models."
        )
        return True, None

    dialog = RuntimeSetupDialog()
    dialog.show()
    if linux and not await dialog.ask():
        log.warning("NVIDIA runtime not installed: only passthrough sessions can run")
        dialog.deleteLater()
        return True, None
    last_line = ""

    def report(line: str) -> None:
        nonlocal last_line
        if line:
            last_line = line
        log.info("runtime setup: %s", line)
        dialog.status.emit(line)

    result = await asyncio.to_thread(
        run_installer_process, report, dialog.set_process,
    )
    if result == 0 and activate_runtime():
        dialog.hide()
        dialog.deleteLater()
        return True, None
    if dialog.cancelled:
        dialog.hide()
    else:
        dialog.show_failure(last_line)
        closed = asyncio.get_running_loop().create_future()

        def finish_close() -> None:
            if not closed.done():
                closed.set_result(None)

        dialog.closed.connect(finish_close)
        await closed
    if linux:
        # The server still runs passthrough sessions without the runtime.
        return True, dialog
    return False, dialog


async def _prepare_own_server(ep: str) -> bool:
    """What a tray that runs the server itself does first. False: do not start."""
    from .runtime_bootstrap import remove_old_runtimes_at_start

    runtime_ok, _setup_dialog = await ensure_runtime_gui(ep)
    if runtime_ok:
        remove_old_runtimes_at_start(log.info)
    return runtime_ok


def diagnostics_log_path() -> Path:
    """Return the visible, user-owned log path used by the tray GUI."""
    override = os.environ.get("RELAY_GUI_LOG_DIR")
    documents = override or QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
    base = Path(documents) if documents else Path.home() / "Documents"
    return base / "upscale-relay-server.log"


def _open_diagnostics_log():
    """A writable log file for the windowed (frozen) build, which has no console.

    Returns an open text file in the user's Documents directory (or ``None``
    if it cannot be created). ``sys.stderr`` is ``None`` in a --windowed
    PyInstaller binary, so faulthandler and logging need a real file when file
    logging is enabled.
    """
    log_path = diagnostics_log_path()
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        return open(log_path, "a", buffering=1, encoding="utf-8")
    except OSError:
        return None


class _DiagnosticsHandler(logging.StreamHandler):
    """Rotate snapshots without replacing the fd held by native crash writers.

    faulthandler and already-running inference children retain the open file
    descriptor. Copy/truncate keeps those writers attached to the current log.
    Snapshots retain at most the final limit bytes, even after native log bursts.
    """

    def emit(self, record) -> None:
        try:
            if os.fstat(self.stream.fileno()).st_size >= _LOG_MAX_BYTES:
                self._rotate()
        except OSError:
            # A failed backup must not suppress current diagnostic output.
            pass
        super().emit(record)

    def _rotate(self) -> None:
        self.stream.flush()
        path = Path(self.stream.name)
        for index in range(_LOG_BACKUPS - 1, 0, -1):
            previous = path.with_name(f"{path.name}.{index}")
            if previous.exists():
                previous.replace(path.with_name(f"{path.name}.{index + 1}"))
        with path.open("rb") as source, path.with_name(f"{path.name}.1").open("wb") as backup:
            size = os.fstat(source.fileno()).st_size
            source.seek(max(0, size - _LOG_MAX_BYTES))
            remaining = min(size, _LOG_MAX_BYTES)
            while remaining:
                chunk = source.read(min(65536, remaining))
                if not chunk:
                    break
                backup.write(chunk)
                remaining -= len(chunk)
        self.stream.seek(0)
        self.stream.truncate()


def configure_file_logging(enabled: bool) -> Path | None:
    """Apply the GUI file-logging preference immediately."""
    import faulthandler

    global _diagnostics_log, _diagnostics_handler

    root = logging.getLogger()
    if _diagnostics_handler is not None:
        root.removeHandler(_diagnostics_handler)
        _diagnostics_handler.flush()
        _diagnostics_handler.close()

    if _diagnostics_log is not None:
        faulthandler.disable()
        if sys.stderr is _diagnostics_log:
            sys.stderr = _console_stderr
        _diagnostics_log.close()

    _diagnostics_log = None
    _diagnostics_handler = None

    if not enabled:
        if _console_stderr is not None:
            try:
                faulthandler.enable(file=_console_stderr)
            except (RuntimeError, ValueError):
                pass
        return None

    stream = _open_diagnostics_log()
    if stream is None:
        return None

    _diagnostics_log = stream
    handler = _DiagnosticsHandler(stream)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(name)s %(levelname)s %(message)s"
    ))
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    _diagnostics_handler = handler

    if _console_stderr is None:
        sys.stderr = stream
    try:
        faulthandler.enable(file=stream)
    except (RuntimeError, ValueError):
        pass
    return diagnostics_log_path()


_SERVICE_POLL_S = 3.0
# Longer than a failing server takes to fail again, so one that keeps
# restarting is announced once.
_SERVICE_STEADY_POLLS = 10
_QUIT_STOP_TIMEOUT_S = 10.0
_QUIT_EXIT_TIMEOUT_S = 25.0


def _arm_exit_watchdog(timeout: float = _QUIT_EXIT_TIMEOUT_S) -> None:
    """Guarantee that Quit ends the process, and say why it had to be forced.

    Interpreter exit joins every non-daemon thread, so one stage or
    ``to_thread`` worker stuck in a native call keeps the process alive after
    the tray icon is gone. If that happens, write every thread's stack to the
    log (the evidence a hang otherwise never leaves) and exit hard.
    """
    import faulthandler
    import threading

    def expire() -> None:
        log.error("still running %.0f s after Quit; dumping threads and forcing exit", timeout)
        stream = _diagnostics_log or _console_stderr
        if stream is not None:
            try:
                faulthandler.dump_traceback(file=stream, all_threads=True)
                stream.flush()
            except (OSError, ValueError):
                pass
        os._exit(1)

    timer = threading.Timer(timeout, expire)
    timer.daemon = True
    timer.start()


class ServerController:
    """Owns the current ``RelayServer`` and rebuilds it on a config change.

    Port, execution provider, and library/models folders are all
    construction-time parameters of ``RelayServer``, so applying new settings
    means tearing the running listeners down and starting a fresh instance.
    """

    def __init__(self, settings: ServerSettings):
        self.settings = settings
        self.server: RelayServer | None = None
        self._lifecycle_lock = asyncio.Lock()
        # Display mapping's ffmpeg ($RELAY_FFMPEG or PATH), kept once found.
        # Until then every (re)start probes again: autostart can run before
        # the GPU driver is ready, and a settings restart then finds it.
        self._display_mapper: DisplayMapper | None = None
        # Set by TrayApp; wired onto every new RelayServer instance so
        # connection/playback events survive config-applied restarts.
        self.event_callback = None

    @property
    def running(self) -> bool:
        return self.server is not None

    async def start(self) -> None:
        """(Re)start the server from the persisted settings.

        Raises whatever ``RelayServer`` construction/startup raises (e.g. an
        invalid library folder, or a port already in use) after ensuring any
        previously running instance is stopped.
        """
        async with self._lifecycle_lock:
            await self._stop_locked()
            s = self.settings
            server_id = await asyncio.to_thread(load_or_create_server_id)
            if self._display_mapper is None:
                self._display_mapper = await asyncio.to_thread(DisplayMapper.detect)
            server = RelayServer(
                s.models_dir,
                s.port,
                ep=s.ep,
                stats_interval=2.0 if s.file_logging else None,
                library_roots=s.library_dirs or None,
                mdns=s.mdns,
                server_id=server_id,
                display_mapper=self._display_mapper,
                pairing=Pairing() if s.require_pairing else None,
                reuse_held_frames=s.reuse_held_frames,
                downloads_dir=default_downloads_dir(),
            )
            server.event_callback = self.event_callback
            try:
                await server.start()
            except BaseException:
                try:
                    await server.stop()
                except Exception:
                    log.exception("could not finish cleanup after server startup failed")
                raise
            self.server = server

    async def restart(self) -> None:
        await self.start()

    async def stop(self) -> None:
        async with self._lifecycle_lock:
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        if self.server is not None:
            await self.server.stop()
            self.server = None


class ServiceController:
    """The systemd user unit behind ``ServerController``'s lifecycle calls."""

    server = None  # it runs in the unit's process

    def __init__(self, service: UserService):
        self.service = service

    async def state(self) -> ServiceState:
        return await asyncio.to_thread(self.service.state)

    async def start(self) -> None:
        await asyncio.to_thread(self.service.start)

    async def restart(self) -> None:
        await asyncio.to_thread(self.service.restart)

    async def stop(self) -> None:
        await asyncio.to_thread(self.service.stop)


def _folder_row(edit: QLineEdit, dialog: QWidget) -> QWidget:
    """A line edit paired with a Browse… button that picks a directory."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(edit, 1)
    button = QPushButton("Browse…")

    def browse() -> None:
        chosen = QFileDialog.getExistingDirectory(dialog, "Select folder", edit.text())
        if chosen:
            edit.setText(chosen)

    button.clicked.connect(browse)
    layout.addWidget(button)
    return row


class _Page(QWidget):
    """The part of a tab that scrolls. The library list takes no height of its
    own there, so Qt would leave its minimum out where text wraps, and squeeze
    every row to make up for it."""

    def heightForWidth(self, width: int) -> int:
        return self.layout().minimumHeightForWidth(width)


class _PairingBox(QWidget):
    """The paired devices, and a code for the next one. Unlike the rest of the
    tab this acts at once: the server reads the same files (``pairing.py``)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._pairing = Pairing()
        self.device_list = QListWidget()
        self.device_list.setFixedHeight(72)
        self.code_button = QPushButton("Show a pairing code")
        self.revoke_button = QPushButton("Revoke selected")
        self.code_label = _label()
        self.code_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        buttons = QHBoxLayout()
        buttons.addWidget(self.code_button)
        buttons.addWidget(self.revoke_button)
        buttons.addSpacing(8)
        buttons.addWidget(self.code_label, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.device_list)
        layout.addLayout(buttons)
        self.error_label = _label()
        self.error_label.hide()
        layout.addWidget(self.error_label)
        self.code_button.clicked.connect(self._show_code)
        self.revoke_button.clicked.connect(self._revoke)
        self.device_list.itemSelectionChanged.connect(self._enable_revoke)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.refresh)
        self.hide()

    def set_active(self, active: bool) -> None:
        if active == self.isHidden():
            self.setVisible(active)
            self.code_label.clear()
            self._show_error("")
        if active:
            self.refresh()

    def refresh(self) -> None:
        """Show the devices as they are now, and drop a code that is used up."""
        devices = [
            (device.id, f"{device.name}  ·  paired {datetime.fromtimestamp(device.paired_at):%b %d, %Y}"
                        f"  ·  {device.id}")
            for device in self._pairing.devices()
        ]
        shown = [(item.data(Qt.UserRole), item.text()) for item in map(
            self.device_list.item, range(self.device_list.count()))]
        if devices != shown:
            self.device_list.clear()
            for device_id, text in devices:
                item = QListWidgetItem(text, self.device_list)
                item.setData(Qt.UserRole, device_id)
        if self.code_label.text() and not self._pairing.code_is_open():
            self.code_label.clear()
        self.code_label.setVisible(bool(self.code_label.text()))
        self._enable_revoke()

    # Other processes change the devices too: the server that pairs one, and
    # relay-server --revoke.
    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self.refresh)  # reads files: not inside a Qt virtual
        self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _show_error(self, text: str) -> None:
        self.error_label.setText(text)
        self.error_label.setVisible(bool(text))

    def _show_code(self) -> None:
        try:
            code = self._pairing.open_code()
        except OSError as err:
            log.warning("could not write the pairing code: %r", err)
            self._show_error("A new code could not be saved. An earlier one may still work.")
            return
        self._show_error("")
        self.code_label.setText(
            f"Code {code[:3]} {code[3:]}  ·  for one device, within {CODE_LIFETIME_S // 60} minutes")
        self.refresh()

    def _revoke(self) -> None:
        try:
            for item in self.device_list.selectedItems():
                self._pairing.revoke(item.data(Qt.UserRole))
        except OSError as err:
            log.warning("could not revoke a device: %r", err)
            self._show_error("The device could not be revoked. It still has access.")
            return
        self._show_error("")
        self.refresh()

    def _enable_revoke(self) -> None:
        self.revoke_button.setEnabled(bool(self.device_list.selectedItems()))


class ServerTab(QWidget):
    """The Configure window's Server tab (a ``presets_window.WindowTab``).

    Edits stay on the form until the window's Save and restart, which calls
    :meth:`save`; :meth:`has_changes` compares the form with what was loaded.
    In service mode the values go to the unit's ``server.env`` and the models
    folder is only displayed.
    """

    changed = Signal()

    def __init__(
        self, settings: ServerSettings | ServiceSettings, parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._settings = settings
        self._service = isinstance(settings, ServiceSettings)
        self._baseline: dict | None = None
        self._autostart_loaded = False
        self._loading = False
        self.status_dot = StatusDot()
        self.status_label = _label("Stopped")
        self.status_label.setObjectName("heading")
        self.busy_spinner = Spinner(18)
        self.busy_spinner.hide()
        self.address_label = _label(role="dim")
        self.address_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.ep_combo = QComboBox()
        # The unit's server activates its own runtime; this process has none to
        # ask which providers exist.
        self.ep_combo.addItems(
            ("auto", "tensorrt", "cuda", "cpu") if self._service else available_ep_choices()
        )
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65534)
        self.port_spin.setToolTip("The media listener uses the next port (control + 1).")
        self.library_list = QListWidget()
        self.library_list.setMinimumHeight(90)
        # Its size hint would fill the tab: it takes what the rest leaves over.
        self.library_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.library_add_button = QPushButton("Add folder…")
        self.library_remove_button = QPushButton("Remove selected")
        self.library_add_button.clicked.connect(self._add_library_folder)
        self.library_remove_button.clicked.connect(self._remove_library_folders)
        library_buttons = QHBoxLayout()
        library_buttons.addWidget(self.library_add_button)
        library_buttons.addWidget(self.library_remove_button)
        library_buttons.addStretch(1)
        self.models_edit = QLineEdit()
        self.held_frames_check = FlatSwitch("Reuse held frames")
        self.mdns_check = FlatSwitch("Advertise on the LAN via mDNS/DNS-SD")
        self.pairing_check = FlatSwitch("Only let in paired devices")
        self.pairing_check.setToolTip(
            "Each device pairs once, with a code. The connection stays unencrypted.")
        self.pairing_box = _PairingBox()
        self.logging_check = FlatSwitch("Write a server log")
        self.logging_check.setToolTip(str(diagnostics_log_path()))
        self.autostart_check = FlatSwitch(autostart.sign_in_label())

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # Not on the page that scrolls: a restart that failed must be seen.
        header = QVBoxLayout()
        header.setContentsMargins(4, 8, 4, 0)
        header.setSpacing(10)
        outer.addLayout(header)
        page = _Page()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 8, 4, 0)
        layout.setSpacing(10)

        status_row = QHBoxLayout()
        status_row.setSpacing(10)
        status_row.addWidget(self.status_dot, 0, Qt.AlignVCenter)
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.busy_spinner, 0, Qt.AlignVCenter)
        header.addLayout(status_row)
        header.addWidget(self.address_label)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.addRow(_label("Execution provider", "dim"), self.ep_combo)
        form.addRow(_label("Control port", "dim"), self.port_spin)
        form.addRow(_label("Models folder", "dim"), _folder_row(self.models_edit, self))
        layout.addLayout(form)
        layout.addSpacing(8)

        layout.addWidget(_label("Media library folders", "dim"))
        layout.addWidget(self.library_list, 1)
        layout.addLayout(library_buttons)
        layout.addSpacing(8)

        layout.addWidget(self.held_frames_check)
        layout.addWidget(_label(
            "Saves GPU work when animation holds a drawing. Very slow movement can count as a "
            "repeat, and the lossless quality levels gain almost nothing.",
            "faint",
        ))
        layout.addWidget(self.mdns_check)
        layout.addWidget(self.pairing_check)
        layout.addWidget(self.pairing_box)
        layout.addWidget(self.logging_check)
        models_row = self.models_edit.parentWidget()
        if self._service:
            models_row.setEnabled(False)
            models_row.setToolTip("The systemd unit sets the models folder.")
            self.logging_check.hide()
        if autostart.is_supported():
            layout.addWidget(self.autostart_check)
        else:
            self.autostart_check.hide()

        if self._service:
            layout.addSpacing(8)
            hint = _label(
                "Saved in server.env for the systemd user service, which logs to the journal.",
                "faint",
            )
            hint.setToolTip(str(settings.path))
            layout.addWidget(hint)

        self.ep_combo.currentTextChanged.connect(self._edited)
        self.port_spin.valueChanged.connect(self._edited)
        self.library_list.model().rowsInserted.connect(self._edited)
        self.library_list.model().rowsRemoved.connect(self._edited)
        self.models_edit.textChanged.connect(self._edited)
        self.changed.connect(self._show_pairing_box)
        for switch in (self.held_frames_check, self.mdns_check, self.pairing_check,
                       self.logging_check, self.autostart_check):
            switch.toggled.connect(self._edited)

        # The window's own buttons stay in reach on a small screen.
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setWidget(page)
        outer.addWidget(self.scroll, 1)

        # Kept on the instance: a wheel turn over the tab must not change a value.
        self._wheel_guard = WheelGuard(self, self.scroll.viewport())
        self.load()

    def set_server_status(self, status: str, address: str, busy: bool = False) -> None:
        self.status_label.setText(status)
        self.address_label.setText(address)
        self.busy_spinner.setVisible(busy)
        if busy:
            self.status_dot.set_state("warn")
        elif status == "Running":
            self.status_dot.set_state("good")
            if self._service and not self._settings.error:
                self._show_unit_option("require_pairing", self.pairing_check)
                self._show_unit_option("reuse_held_frames", self.held_frames_check)
        elif status.startswith("Could not"):
            self.status_dot.set_state("bad")
        else:
            self.status_dot.set_state("text_faint")

    def _show_unit_option(self, key: str, switch: FlatSwitch) -> None:
        """What the running service does, if server.env was edited by hand: the
        form must not claim the opposite. Its other edits stay."""
        on = getattr(self._settings, key)
        if self._baseline[key] == on:
            return
        self._baseline[key] = on
        if switch.isChecked() == on:
            self.changed.emit()
        else:
            switch.setChecked(on)

    # -- WindowTab -------------------------------------------------------------

    def reload(self, _models_dir: str | None = None) -> None:
        self.load()

    def load(self) -> None:
        """Populate the fields from the persisted settings; drops edits."""
        s = self._settings
        self._loading = True
        try:
            if self._service:
                s.load()
                if self.ep_combo.findText(s.ep) < 0:
                    self.ep_combo.addItem(s.ep)
            self.ep_combo.setCurrentText(s.ep)
            self.port_spin.setValue(s.port)
            self.library_list.clear()
            self.library_list.addItems(s.library_dirs)
            self.models_edit.setText(str(s.models_dir))
            self.held_frames_check.setChecked(s.reuse_held_frames)
            self.mdns_check.setChecked(s.mdns)
            self.pairing_check.setChecked(s.require_pairing)
            self.logging_check.setChecked(s.file_logging)
            self._autostart_loaded = autostart.is_enabled()
            self.autostart_check.setChecked(self._autostart_loaded)
        finally:
            self._loading = False
        self._baseline = self._values()
        self.changed.emit()

    def has_changes(self) -> bool:
        return self._values() != self._baseline

    def models_dir_pending(self) -> str | None:
        """The models folder typed but not yet saved (in-process mode), else None."""
        if self._service or self._baseline is None:
            return None
        typed = self.models_edit.text().strip()
        return typed if typed != self._baseline["models_dir"] else None

    def save(self) -> TabSaveReport:
        report = TabSaveReport()
        values = self._values()
        if self._without_autostart(values) != self._without_autostart(self._baseline):
            if not self._save_settings(values, report):
                return report
            report.saved.append("Saved server settings")
        # Linux: only a change made here, since the desktop may have disabled
        # the entry while the window was open. Windows: on every save of this
        # tab, as before, so a save from a moved or upgraded copy re-registers
        # its own path (a disabled Startup entry lives in a separate key the
        # Run value keeps).
        wanted = self.autostart_check.isChecked()
        changed = wanted != self._autostart_loaded
        if autostart.is_supported() and (changed or sys.platform == "win32"):
            try:
                autostart.set_enabled(wanted)
            except OSError as err:
                log.warning("could not update autostart: %r", err)
                report.skipped.append(f"{autostart.sign_in_label()}: {err}")
            else:
                self._autostart_loaded = wanted
                if changed:
                    report.saved.append(
                        f"{'Turned on' if wanted else 'Turned off'} {autostart.sign_in_label()}"
                    )
        self._baseline = self._values()
        if autostart.is_supported():
            self._baseline["autostart"] = self._autostart_loaded  # pending if it failed
        hidden = self.pairing_box.isHidden()
        self.changed.emit()
        if hidden and not self.pairing_box.isHidden():
            QTimer.singleShot(0, self._reveal_pairing)  # once it has its place
        return report

    def _reveal_pairing(self) -> None:
        self.scroll.ensureWidgetVisible(self.pairing_box)

    def _save_settings(self, values: dict, report: TabSaveReport) -> bool:
        """Write the form's server settings; False (with why in ``report``) if not."""
        s = self._settings
        if self._service:
            s.load()  # options added by hand while the window was open survive
            if s.error:
                report.skipped.append(f"Server settings: {s.error}")
                return False
        s.ep = values["ep"]
        s.port = values["port"]
        s.library_dirs = values["library_dirs"]
        s.mdns = values["mdns"]
        # Never by accident: the option may have been added by hand meanwhile.
        for key in ("require_pairing", "reuse_held_frames"):
            if not self._service or values[key] != self._baseline[key]:
                setattr(s, key, values[key])
        if not self._service:
            s.models_dir = values["models_dir"]
            s.file_logging = values["file_logging"]
        try:
            s.save()
        except OSError as err:
            why = str(err)
            if self._service:
                s.load()  # the tray shows the values server.env really holds
                why = f"could not save {s.path}: {err}"
            report.skipped.append(f"Server settings: {why}")
            return False
        if not self._service:
            return True
        self._loading = True
        try:
            self.models_edit.setText(str(s.models_dir))  # the unit's, maybe edited by hand
            self.pairing_check.setChecked(s.require_pairing)
            self.held_frames_check.setChecked(s.reuse_held_frames)
        finally:
            self._loading = False
        return True

    @staticmethod
    def _without_autostart(values: dict | None) -> dict:
        return {key: value for key, value in (values or {}).items() if key != "autostart"}

    # -- the form --------------------------------------------------------------

    def _values(self) -> dict:
        values = {
            "ep": self.ep_combo.currentText(),
            "port": self.port_spin.value(),
            "library_dirs": [
                self.library_list.item(index).text().strip()
                for index in range(self.library_list.count())
                if self.library_list.item(index).text().strip()
            ],
            "reuse_held_frames": self.held_frames_check.isChecked(),
            "mdns": self.mdns_check.isChecked(),
            "require_pairing": self.pairing_check.isChecked(),
            "autostart": self.autostart_check.isChecked() if autostart.is_supported() else None,
        }
        if not self._service:
            values["models_dir"] = self.models_edit.text().strip()
            values["file_logging"] = self.logging_check.isChecked()
        return values

    def _show_pairing_box(self) -> None:
        # A server that does not require pairing yet takes no code.
        self.pairing_box.set_active(
            self.pairing_check.isChecked() and bool((self._baseline or {}).get("require_pairing")))

    def _edited(self, *_args) -> None:
        if not self._loading:
            self.changed.emit()

    def _add_library_folder(self) -> None:
        selected = self.library_list.currentItem()
        initial = selected.text() if selected is not None else ""
        chosen = QFileDialog.getExistingDirectory(self, "Select media library folder", initial)
        if not chosen:
            return
        identity = os.path.normcase(os.path.abspath(chosen))
        existing = {
            os.path.normcase(os.path.abspath(self.library_list.item(index).text()))
            for index in range(self.library_list.count())
        }
        if identity not in existing:
            self.library_list.addItem(chosen)

    def _remove_library_folders(self) -> None:
        for item in self.library_list.selectedItems():
            self.library_list.takeItem(self.library_list.row(item))


class TrayApp:
    """The tray icon, its menu, and the Configure window wired to the controller."""

    def __init__(
        self, settings: ServerSettings | ServiceSettings, service: UserService | None = None,
    ):
        self.settings = settings
        self.service = service
        if service is not None:
            self.controller = ServiceController(service)
        else:
            self.controller = ServerController(settings)
            self.controller.event_callback = self._server_event
        self._watch_task: asyncio.Task | None = None
        self._action_failed = False
        self._failure_notified = False
        self._steady_polls = 0
        self._invocation = ""  # of the service, when its settings were last read
        self.config_window: ConfigWindow | None = None
        # As setup_diagnostics() applied it at launch; a save that changes it
        # reconfigures the log file.
        self._file_logging = settings.file_logging
        self._busy = False
        self._quitting = False
        self._status = "Stopped"

        self.tray = QSystemTrayIcon(make_icon())
        self.tray.setToolTip(_APP_NAME)
        # Held on the instance: setContextMenu does not give Qt Python-side
        # ownership, so a local would be garbage-collected out from under it.
        self._menu = menu = QMenu()
        theme.style_menu(menu)
        self._configure_action = QAction(theme.icon(Icons.settings), "Configure…", menu)
        self._configure_action.triggered.connect(self.open_config)
        self._restart_action = QAction(theme.icon(Icons.refresh), "Restart server", menu)
        self._restart_action.triggered.connect(lambda: asyncio.ensure_future(self.restart()))
        self._stop_action = QAction(theme.icon(Icons.stop), "Stop server", menu)
        self._stop_action.triggered.connect(lambda: asyncio.ensure_future(self.stop_service()))
        self._stop_action.setVisible(service is not None)
        self._quit_action = QAction(theme.icon(Icons.close), "Quit", menu)
        self._quit_action.triggered.connect(lambda: asyncio.ensure_future(self.quit()))
        self._status_action = QAction(self._status, menu)
        self._status_action.setEnabled(False)
        self._address_action = QAction("", menu)
        self._address_action.setEnabled(False)
        menu.addAction(self._status_action)
        menu.addAction(self._address_action)
        menu.addSeparator()
        menu.addAction(self._configure_action)
        menu.addAction(self._restart_action)
        menu.addAction(self._stop_action)
        menu.addSeparator()
        menu.addAction(self._quit_action)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_activated)
        self.tray.show()
        self._set_status("Stopped")

    # -- lifecycle ------------------------------------------------------------

    async def start(self) -> None:
        """Start the server; on failure notify and open the Configure window."""
        if self.service is not None:
            await self._start_service()
            return
        self._set_status("Starting server…", busy=True)
        try:
            await self.controller.start()
        except Exception as err:  # bad folder, port in use, EP unavailable…
            log.warning("server start failed: %r", err)
            self._set_status(f"Could not start: {err}")
            self._notify(f"Could not start: {err}", error=True)
            self.open_config()
            return
        self._set_status("Running")
        self._notify(f"Listening on port {self.settings.port}")

    async def restart(self) -> None:
        if self._busy:
            return
        starting = self.service is not None and self._status == "Stopped"
        self._set_status("Starting server…" if starting else "Restarting server…", busy=True)
        self._action_failed = False
        self._failure_notified = False
        try:
            await self.controller.restart()
        except Exception as err:
            log.warning("server restart failed: %r", err)
            self._action_failed = True
            self._set_status(f"Could not start: {err}")
            self._notify(f"Could not start: {err}", error=True)
            return
        if self.service is not None:
            self.settings.load()  # server.env may have been edited by hand
        self._set_status("Running")
        self._notify(f"{'Started' if starting else 'Restarted'} on port {self.settings.port}")

    # -- the systemd user unit --------------------------------------------------

    async def _start_service(self) -> None:
        """Attach to the unit, starting it if it is not running."""
        self._set_status("Connecting to the server service…", busy=True)
        try:
            state = await self.controller.state()
            if not state.started:
                self._set_status("Starting server…", busy=True)
                await self.controller.start()
                state = await self.controller.state()
                if not state.failing:
                    self._notify(f"Started the server service on port {self.settings.port}")
            elif not state.failing:
                self._notify("Connected to the running server service")
        except ServiceError as err:
            log.warning("server service start failed: %s", err)
            self._action_failed = True
            self._set_status(f"Could not start: {err}")
            self._notify(f"Could not start: {err}", error=True)
            self.open_config()
        else:
            self._show_service_state(state)
        self._watch_task = asyncio.ensure_future(self._watch_service())

    async def stop_service(self) -> None:
        if self._busy:
            return
        self._set_status("Stopping server…", busy=True)
        self._action_failed = False
        try:
            await self.controller.stop()
        except ServiceError as err:
            log.warning("server service stop failed: %s", err)
            self._set_status(f"Could not stop: {err}")
            self._notify(f"Could not stop: {err}", error=True)
            return
        self._set_status("Stopped")

    async def _watch_service(self) -> None:
        """Follow the unit, whoever starts, stops or crashes it."""
        while True:
            await asyncio.sleep(_SERVICE_POLL_S)
            if self._busy:
                continue
            try:
                state = await self.controller.state()
            except ServiceError as err:
                log.warning("could not read the service state: %s", err)
                continue
            if not self._busy:  # an action may have begun meanwhile
                self._show_service_state(state)

    def _show_service_state(self, state: ServiceState) -> None:
        self._steady_polls = self._steady_polls + 1 if state.active == "active" else 0
        if self._steady_polls >= _SERVICE_STEADY_POLLS:
            self._failure_notified = False
        if state.failing:
            status = (
                "Could not keep the server running. See: "
                f"journalctl --user -u {self.service.unit}"
            )
            # A server that cannot start fails again every few seconds.
            if not self._failure_notified:
                self._failure_notified = True
                self._notify(status, error=True)
        elif state.active == "active":
            status = "Running"
        elif state.started:
            status = "Starting server…"
        elif state.active == "deactivating":
            status = "Stopping server…"
        elif self._action_failed:
            return  # keep saying why it is not running
        else:
            status = "Stopped"
        self._action_failed = False
        # A restart between two looks leaves the status as it was.
        if status != self._status or self._busy or state.invocation != self._invocation:
            self.settings.load()  # server.env may have changed with the restart
            if not self.settings.error:  # else read again at the next look
                self._invocation = state.invocation
            self._set_status(status)

    async def quit(self) -> None:
        """Stop the server and exit. Always available, and always ends.

        The systemd service is left running: only the tray goes away.

        Quit used to be refused while a start/restart was in flight and then
        waited on the server without limit, so one stuck await left a process
        that could only be killed from Task Manager, with nothing in the log.
        """
        if self._quitting:
            return
        self._quitting = True
        log.info("quit requested (status: %s)", self._status)
        _arm_exit_watchdog()
        if self.config_window is not None:
            self.config_window.release()  # unsaved edits must not veto the quit
        if self.service is not None:
            if self._watch_task is not None:
                self._watch_task.cancel()
            QApplication.quit()
            return
        self._set_status("Stopping server…", busy=True)
        try:
            await asyncio.wait_for(self.controller.stop(), _QUIT_STOP_TIMEOUT_S)
        except Exception as err:  # includes the timeout
            log.error("server did not stop cleanly before exit: %r", err)
        else:
            log.info("server stopped; exiting")
        QApplication.quit()

    def _connection_address(self) -> str:
        from .mdns import primary_ipv4
        # server.env may limit the service to certain addresses.
        listen = getattr(self.settings, "listen", ())
        if not listen or "0.0.0.0" in listen:
            address = primary_ipv4() or "localhost"
        else:  # "::" takes IPv6 connections only
            address = next((a for a in listen if a != "::"), "::1")
        if ":" in address:
            address = f"[{address}]"
        server = self.controller.server
        port = server.port if server is not None else self.settings.port
        return f"Control {address}:{port} · Media {address}:{port + 1}"

    def _set_status(self, status: str, *, busy: bool = False) -> None:
        self._status, self._busy = status, busy
        address = self._connection_address()
        self._status_action.setText(status)
        self._address_action.setText(address)
        self.tray.setToolTip(f"{_APP_NAME}\n{status}\n{address}")
        self._restart_action.setEnabled(not busy)
        if self.service is not None:
            stopped = status == "Stopped"
            self._restart_action.setText("Start server" if stopped else "Restart server")
            self._stop_action.setEnabled(not busy and not stopped)
        if self.config_window is not None:
            self.config_window.set_server_status(status, address, busy)

    # -- ui slots -------------------------------------------------------------

    def open_config(self) -> None:
        """Show the one Configure window (Server, Presets, Auto), rereading
        the settings and models folder unless it is already open (then it is
        only raised, edits kept)."""
        if self.config_window is None:
            self.config_window = ConfigWindow(self.settings, ServerTab(self.settings))
            self.config_window.saved.connect(self._config_saved)
        if not self.config_window.isVisible():
            self.config_window.reload()
        self.config_window.set_server_status(self._status, self._connection_address(), self._busy)
        self.config_window.show()
        self.config_window.raise_()
        self.config_window.activateWindow()

    def _config_saved(self) -> None:
        if self.settings.file_logging != self._file_logging:
            self._file_logging = self.settings.file_logging
            path = configure_file_logging(self._file_logging)
            if self._file_logging and path is None:
                self._notify("Could not open the selected Documents log file", error=True)
            elif path is not None:
                log.info("file logging enabled: %s", path)
        asyncio.ensure_future(self.restart())

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.open_config()

    def _server_event(self, message: str) -> None:
        """Toast for server-side events (new client IP, playback start).

        The server already logs these lines itself, so unlike _notify this
        only raises the balloon and does not log again.
        """
        if self.tray.supportsMessages():
            self.tray.showMessage(_APP_NAME, message, QSystemTrayIcon.Information, 5000)

    def _notify(self, message: str, *, error: bool = False) -> None:
        icon = QSystemTrayIcon.Critical if error else QSystemTrayIcon.Information
        if self.tray.supportsMessages():
            self.tray.showMessage(_APP_NAME, message, icon, 5000)
        log.info("%s", message)


def setup_diagnostics(file_logging: bool = True) -> None:
    """Enable faulthandler + logging without assuming a console exists.

    Native faults (libav/ORT/TRT) kill the process silently otherwise — the
    faulting thread's Python stack is printed instead. In a --windowed frozen
    build there is no console: ``sys.stderr`` is ``None`` and both
    ``faulthandler.enable()`` and ``logging`` default to it, so a bare
    ``faulthandler.enable()`` raises "sys.stderr is None" and the app never
    starts. Fall back to a log file, which also makes such failures diagnosable.
    """
    import faulthandler

    global _console_stderr
    _console_stderr = sys.stderr

    if _console_stderr is not None:
        try:
            faulthandler.enable(file=_console_stderr)
        except (RuntimeError, ValueError):
            pass
        logging.basicConfig(
            level=logging.INFO,
            stream=_console_stderr,
            format="%(asctime)s %(name)s %(levelname)s %(message)s",
        )

    configure_file_logging(file_logging)
    try:
        from .crashinfo import install as _install_crashinfo

        _install_crashinfo()
    except Exception:
        pass

def _tray_available(*, autostarted: bool, wait_s: float = 60.0) -> bool:
    """At sign-in the session may start this before its tray host
    (StatusNotifierWatcher) is up: an autostarted launch waits for it.
    Called before the asyncio loop exists, so blocking here is safe."""
    import time

    deadline = time.monotonic() + (wait_s if autostarted else 0.0)
    while True:
        if QSystemTrayIcon.isSystemTrayAvailable():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


def _claim_instance(service: UserService | None) -> InstanceLock:
    """The lock this tray holds: the server's when it runs the server itself,
    its own when it controls the unit, whose server holds the server's."""
    if service is None:
        return acquire_instance_lock()
    if service.state().active in ("inactive", "failed"):
        # A relay-server started by hand would keep the unit failing.
        acquire_instance_lock().release()
    return acquire_instance_lock(name=TRAY_LOCK_NAME)


def main() -> None:
    # Frozen-build smoke hook: reaching here means the entry script imported
    # relay_server.tray (and its deps) successfully, so exit 0 without any UI.
    # A --windowed exe has no stdout, so signal via the exit code only — do not
    # print. This is what CI runs to prove the binary isn't missing modules.
    if "--check" in sys.argv[1:]:
        return

    service = find_user_service()
    settings = (
        ServerSettings() if service is None
        else ServiceSettings(service.environment_file())
    )
    setup_diagnostics(settings.file_logging)

    from qasync import QEventLoop

    app = QApplication(sys.argv)
    app.setApplicationName(_APP_NAME)
    app.setWindowIcon(make_icon())
    # A tray-only app: closing the Configure window must not exit the process.
    app.setQuitOnLastWindowClosed(False)
    apply_theme(app)  # fixed OLED palette: no re-theme on a light/dark switch

    # Before the runtime check and the tray: a second instance must not run
    # the installer or contend for the GPU. Not in coroutine context yet, so
    # a modal box is safe here.
    try:
        instance_lock = _claim_instance(service)
    except (AlreadyRunningError, ServiceError) as error:
        message = str(error)
        if isinstance(error, AlreadyRunningError) and error.path.name == TRAY_LOCK_NAME:
            message = f"{_APP_NAME} is already in the system tray."
        QMessageBox.critical(None, _APP_NAME, message)
        sys.exit(1)

    if not _tray_available(autostarted=autostart.AUTOSTART_ARG in sys.argv[1:]):
        QMessageBox.critical(
            None, _APP_NAME,
            "No system tray is available on this desktop.\n"
            "Run the headless 'relay-server' command instead.",
        )
        sys.exit(1)

    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)

    with loop:
        if service is None:
            if not loop.run_until_complete(_prepare_own_server(settings.requested_ep)):
                return

        tray = TrayApp(settings, service)
        # start() never blocks (it awaits the listeners binding, then returns);
        # run the initial startup, then hand control to the tray event loop.
        loop.run_until_complete(tray.start())
        loop.run_forever()
    instance_lock.release()


if __name__ == "__main__":
    main()
