"""Offscreen coverage for the Windows server tray GUI."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import threading

import pytest

from ports import free_port_pair

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")  # server tray GUI is an optional extra
pytest.importorskip("qasync")

from PySide6.QtWidgets import QApplication

from relay_client_core import RelayClient, ServerError
from relay_server import autostart
from relay_server.gui_settings import EP_CHOICES, ServerSettings, available_ep_choices
from relay_server.pairing import Pairing
from relay_server.tray import (
    RuntimeSetupDialog,
    ServerController,
    ServerTab,
    TrayApp,
    ensure_runtime_gui,
    make_icon,
)

_TEST_RUN_KEY = r"Software\upscale-relay-tests\Run"
_REAL_PLATFORM = sys.platform


@pytest.fixture(autouse=True)
def isolated_autostart(monkeypatch, tmp_path):
    """Point every test at a private Run key and autostart folder.

    ServerTab.save() writes the autostart registration, so without
    this the Server tab tests would edit the user's real
    HKCU\\...\\CurrentVersion\\Run entry or ~/.config/autostart.
    """
    monkeypatch.setattr(autostart, "_RUN_KEY", _TEST_RUN_KEY)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    yield
    if sys.platform == "win32":
        import winreg

        for key in (_TEST_RUN_KEY, r"Software\upscale-relay-tests"):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
            except OSError:
                pass


@pytest.fixture(autouse=True)
def isolated_state_dir(monkeypatch, tmp_path):
    """Keep server starts from creating the user's real server-id file, and a
    file-logging change from opening the real Documents log."""
    monkeypatch.setenv("UPSCALE_RELAY_LOCK_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("RELAY_GUI_LOG_DIR", str(tmp_path / "logs"))


@pytest.fixture()
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def settings():
    s = ServerSettings(scope="test-server-tray")
    # Start every test from a known state regardless of prior runs.
    s.ep = "auto"
    s.port = 8590
    s.library_dirs = []
    s.models_dir = "models"
    s.mdns = True
    s.require_pairing = False
    s.reuse_held_frames = False
    s.file_logging = True
    return s


def test_settings_roundtrip(settings):
    provider = next((choice for choice in EP_CHOICES if choice != "auto"), "auto")
    settings.ep = provider
    settings.port = 9001
    settings.library_dirs = ["D:/media", "E:/shows"]
    settings.models_dir = "D:/models"
    settings.mdns = False
    settings.file_logging = False

    fresh = ServerSettings(scope="test-server-tray")
    assert fresh.ep == provider
    assert fresh.port == 9001
    assert fresh.library_dirs == ["D:/media", "E:/shows"]
    assert fresh.library_dir == "D:/media"
    assert fresh.models_dir == "D:/models"
    assert fresh.mdns is False
    assert fresh.file_logging is False


def test_settings_migrates_legacy_single_library_value():
    settings = ServerSettings(scope="test-server-tray-legacy-library")
    settings._qs.remove("server/library_dirs")
    settings._qs.setValue("server/library_dir", "D:/legacy-media")

    fresh = ServerSettings(scope="test-server-tray-legacy-library")
    assert fresh.library_dirs == ["D:/legacy-media"]

    fresh.library_dirs = ["D:/movies", "E:/shows"]
    assert fresh._qs.value("server/library_dir", None) is None
    assert ServerSettings(scope="test-server-tray-legacy-library").library_dirs == [
        "D:/movies", "E:/shows",
    ]


def test_settings_reject_unknown_ep(settings):
    settings._qs.setValue("server/ep", "bogus")
    assert ServerSettings(scope="test-server-tray").ep == "auto"


def test_make_icon_is_non_null(app):
    assert not make_icon().isNull()


# Bugs caught: 0, False positives: 0
def test_logo_renders_flat_oled_palette_at_tray_and_app_sizes(app):
    from PySide6.QtGui import QImage
    from desktop_client.logo import (
        ARROW_COLOR,
        BG_COLOR,
        FRAME_COLOR,
        TILE_COLOR,
        paint_logo,
    )

    for size in (16, 24, 64, 256):
        image = paint_logo(size).toImage().convertToFormat(QImage.Format_ARGB32)
        assert image.width() == size and image.height() == size
        # Outer corners stay transparent around the squircle.
        assert image.pixelColor(0, 0).alpha() == 0
        # Interior center contains opaque OLED-black, white frame, violet tile, and cyan arrow.
        colors = {
            image.pixelColor(x, y).name()
            for y in range(size)
            for x in range(size)
            if image.pixelColor(x, y).alpha() == 255
        }
        assert BG_COLOR in colors
        assert FRAME_COLOR in colors
        assert TILE_COLOR in colors
        if size >= 24:
            assert ARROW_COLOR in colors


# Bugs caught: 0, False positives: 0
def test_checked_in_icon_assets_match_logo_module(app):
    from pathlib import Path
    import struct
    from desktop_client.logo import ICON_SIZES, logo_svg

    root = Path(__file__).resolve().parents[1]
    svg_path = root / "packaging" / "arch" / "upscale-relay.svg"
    assert svg_path.read_text(encoding="utf-8") == logo_svg()

    ico_bytes = (root / "packaging" / "icon.ico").read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", ico_bytes, 0)
    assert (reserved, kind) == (0, 1)
    assert count == len(ICON_SIZES)
    sizes = []
    for i in range(count):
        w, h, _, _, _, _, length, offset = struct.unpack_from("<BBBBHHII", ico_bytes, 6 + 16 * i)
        assert w == h
        sizes.append(256 if w == 0 else w)
        assert ico_bytes[offset : offset + 8] == b"\x89PNG\r\n\x1a\n"
        assert offset + length <= len(ico_bytes)
    assert tuple(sizes) == ICON_SIZES


# Bugs caught: 0, False positives: 0
def test_sidebar_logo_widget_paints_cleanly(app):
    from PySide6.QtGui import QImage
    from desktop_client.logo import BG_COLOR, FRAME_COLOR, TILE_COLOR
    from desktop_client.widgets import Logo

    widget = Logo()
    try:
        image = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
        assert image.width() >= 28 and image.height() >= 28
        colors = {
            image.pixelColor(x, y).name()
            for y in range(image.height())
            for x in range(image.width())
            if image.pixelColor(x, y).alpha() == 255
        }
        assert {BG_COLOR, FRAME_COLOR, TILE_COLOR} <= colors
    finally:
        widget.close()
        widget.deleteLater()


def test_autostart_launch_command_is_quoted():
    command = autostart.launch_command()
    assert command.startswith('"')


@pytest.mark.skipif(sys.platform != "win32", reason="Windows registry only")
def test_autostart_registry_roundtrip():
    import winreg

    assert autostart.is_enabled() is False
    autostart.set_enabled(True)
    assert autostart.is_enabled() is True
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, autostart._RUN_KEY) as key:
        value, kind = winreg.QueryValueEx(key, autostart._VALUE_NAME)
    assert value == autostart.launch_command()
    assert kind == winreg.REG_SZ
    autostart.set_enabled(False)
    assert autostart.is_enabled() is False
    autostart.set_enabled(False)  # disabling twice must not raise


@pytest.mark.skipif(not autostart.is_supported(), reason="Windows and Linux only")
def test_config_dialog_autostart_checkbox(app, settings):
    autostart.set_enabled(True)
    tab = ServerTab(settings)
    try:
        assert tab.autostart_check.isChecked()
        tab.autostart_check.setChecked(False)
        assert tab.has_changes()
        tab.save()
        assert autostart.is_enabled() is False

        tab.autostart_check.setChecked(True)
        tab.save()
        assert autostart.is_enabled() is True
        assert not tab.has_changes()
    finally:
        tab.deleteLater()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="XDG autostart")
# Bugs caught: 0, False positives: 0
def test_linux_autostart_entry_roundtrip(tmp_path):
    entry = tmp_path / "config" / "autostart" / "upscale-relay-server.desktop"
    assert autostart.is_enabled() is False
    autostart.set_enabled(True)
    assert autostart.is_enabled() is True
    text = entry.read_text(encoding="utf-8")
    assert "[Desktop Entry]" in text and "\nExec=" in text
    autostart.set_enabled(False)
    assert not entry.exists()
    autostart.set_enabled(False)  # disabling twice must not raise


# Bugs caught: 0, False positives: 0
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="XDG autostart")
def test_linux_autostart_entry_quotes_exec_and_marks_sign_in(tmp_path, monkeypatch):
    # The desktop Exec grammar is not a shell's: double quotes, and % is a
    # field code. Sign-in launches carry --autostart so they wait for the tray.
    monkeypatch.setattr(autostart.shutil, "which", lambda _name: "/opt/my apps/100%/relay-server-gui")
    autostart.set_enabled(True)
    entry = (tmp_path / "config" / "autostart" / "upscale-relay-server.desktop").read_text()
    assert 'Exec="/opt/my apps/100%%/relay-server-gui" --autostart\n' in entry
    assert "Icon=upscale-relay\n" in entry


# Bugs caught: 0, False positives: 0
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="XDG autostart")
def test_linux_autostart_respects_an_entry_the_desktop_disabled(tmp_path):
    # Applying unrelated settings rewrote, and so re-enabled, an entry a
    # startup-apps manager had disabled.
    autostart.set_enabled(True)
    entry = tmp_path / "config" / "autostart" / "upscale-relay-server.desktop"
    disabled = entry.read_text() + "Hidden=true\n"
    entry.write_text(disabled)
    assert autostart.is_enabled() is False
    autostart.set_enabled(False)
    assert entry.read_text() == disabled  # left for the desktop to manage
    entry.write_text(entry.read_text().replace("Hidden=true\n", "").replace(
        "X-GNOME-Autostart-enabled=true", "X-GNOME-Autostart-enabled=false"))
    assert autostart.is_enabled() is False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="XDG autostart")
def test_relative_xdg_config_home_is_ignored(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative")
    assert autostart._desktop_entry() == tmp_path / "home/.config/autostart/upscale-relay-server.desktop"


def test_autostart_launch_command_marks_sign_in():
    assert autostart.launch_command().endswith(autostart.AUTOSTART_ARG)


# Bugs caught: 0, False positives: 0
def test_autostarted_tray_waits_for_the_tray_host(monkeypatch):
    # At sign-in the tray host can start after us; a manual launch still
    # reports a missing tray at once.
    from relay_server import tray

    calls = []
    monkeypatch.setattr(tray.QSystemTrayIcon, "isSystemTrayAvailable",
                        staticmethod(lambda: calls.append(1) or len(calls) >= 3))
    monkeypatch.setattr("time.sleep", lambda _s: None)
    assert tray._tray_available(autostarted=True)
    calls.clear()
    assert not tray._tray_available(autostarted=False)
    assert len(calls) == 1


# Bugs caught: 0, False positives: 0
def test_saved_provider_is_read_without_onnxruntime(settings, monkeypatch):
    from relay_server import gui_settings

    monkeypatch.setattr(gui_settings, "available_ep_choices",
                        lambda: pytest.fail("asked onnxruntime"))
    settings.ep = "tensorrt"
    assert settings.requested_ep == "tensorrt"
    settings.ep = "bogus"
    assert settings.requested_ep == "auto"


# Bugs caught: 0, False positives: 0
def test_linux_sign_in_without_runtime_starts_passthrough_unasked(app, monkeypatch):
    # An unattended sign-in waited on the download question, so passthrough
    # stayed offline until someone answered it.
    from relay_server import runtime_bootstrap, tray

    monkeypatch.setattr(tray, "_setup_is_explicit", lambda: True)
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setattr(sys, "argv", ["relay-server-gui", autostart.AUTOSTART_ARG])
    monkeypatch.setattr(runtime_bootstrap, "activate_runtime", lambda: False)
    monkeypatch.setattr(runtime_bootstrap, "source_runtime_ready", lambda ep: False)
    created = _record_setup_dialogs(monkeypatch)
    assert asyncio.run(ensure_runtime_gui()) == (True, None)
    assert created == []


# Bugs caught: 0, False positives: 0
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="XDG autostart")
def test_apply_keeps_an_entry_disabled_while_the_pane_was_open(app, settings, tmp_path):
    autostart.set_enabled(True)
    tab = ServerTab(settings)
    try:
        assert tab.autostart_check.isChecked()
        entry = tmp_path / "config" / "autostart" / "upscale-relay-server.desktop"
        entry.write_text(entry.read_text() + "Hidden=true\n")  # a startup-apps manager
        tab.port_spin.setValue(tab.port_spin.value() + 1)  # an unrelated change
        tab.save()
        assert autostart.is_enabled() is False
        assert "Hidden=true" in entry.read_text()
    finally:
        tab.deleteLater()


# Bugs caught: 0, False positives: 0
def test_unchanged_autostart_is_rewritten_only_on_windows(app, settings, monkeypatch):
    # Windows: a save from a moved or upgraded copy must re-register its own
    # path. Linux: an unchanged switch must leave the desktop's entry alone.
    writes = []
    monkeypatch.setattr(autostart, "is_supported", lambda: True)
    monkeypatch.setattr(autostart, "is_enabled", lambda: True)
    monkeypatch.setattr(autostart, "set_enabled", writes.append)
    for platform, expected in (("win32", [True]), ("linux", [])):
        writes.clear()
        tab = ServerTab(settings)
        try:
            monkeypatch.setattr(sys, "platform", platform)
            tab.port_spin.setValue(tab.port_spin.value() + 1)  # the tab saves only edits
            tab.save()
        finally:
            monkeypatch.setattr(sys, "platform", _REAL_PLATFORM)
            tab.deleteLater()
        assert writes == expected, platform


def test_runtime_setup_close_cancels_installer(app):
    class FakeProcess:
        terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    dialog = RuntimeSetupDialog()
    process = FakeProcess()
    dialog.set_process(process)
    dialog.show()
    assert dialog.close()  # a refused close would also veto QApplication.quit()
    assert dialog.cancelled
    assert process.terminated
    assert not dialog.isVisible()


def test_runtime_setup_closes_before_the_installer_has_started(app):
    dialog = RuntimeSetupDialog()
    dialog.show()
    assert dialog.close()
    assert dialog.cancelled
    assert not dialog.isVisible()


def test_cancelling_setup_stops_the_installers_children(monkeypatch):
    # The installer's child inherits its stdout pipe; killing only the
    # installer left run_installer_process blocked on that pipe forever.
    import threading

    from relay_server import runtime_bootstrap

    child = "import time; time.sleep(60)"
    parent = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        "print('started', flush=True)\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(
        runtime_bootstrap, "installer_command", lambda: [sys.executable, "-c", parent],
    )
    started = threading.Event()
    processes = []
    runner = threading.Thread(
        target=runtime_bootstrap.run_installer_process,
        args=(lambda _line: started.set(), processes.append),
        daemon=True,
    )
    runner.start()
    assert started.wait(20)
    runtime_bootstrap.terminate_process_tree(processes[0])
    runner.join(10)
    assert not runner.is_alive()


def test_runtime_setup_failure_shows_detail_and_closes(app):
    dialog = RuntimeSetupDialog()
    closed = []
    dialog.closed.connect(lambda: closed.append(True))
    dialog.show_failure("Unable to locate finder for 'pip._vendor.distlib'")

    assert dialog.failed
    assert "pip._vendor.distlib" in dialog.label.text()
    assert "upscale-relay-server.log" in dialog.label.text()
    dialog.reject()
    assert closed == [True]
    assert not dialog.isVisible()


# Bugs caught: 0, False positives: 1
def test_runtime_setup_failure_coroutine_returns_after_close(app, monkeypatch):
    from relay_server import runtime_bootstrap, tray

    monkeypatch.setattr(tray, "_setup_is_explicit", lambda: False)
    created = _record_setup_dialogs(monkeypatch)

    monkeypatch.setattr(runtime_bootstrap, "activate_runtime", lambda: False)
    monkeypatch.setattr(runtime_bootstrap, "source_runtime_ready", lambda ep: False)

    def fail_installer(on_line, _on_process):
        on_line("Unable to locate finder for 'pip._vendor.distlib'")
        return 1

    monkeypatch.setattr(runtime_bootstrap, "run_installer_process", fail_installer)

    async def scenario():
        setup = asyncio.create_task(ensure_runtime_gui())
        dialog = None
        for _ in range(100):
            await asyncio.sleep(0.01)
            dialog = next((widget for widget in created if widget.failed), None)
            if dialog is not None:
                break
        assert dialog is not None
        assert "pip._vendor.distlib" in dialog.label.text()
        dialog.close_after_failure()
        ok, returned_dialog = await asyncio.wait_for(setup, timeout=1)
        assert ok is False
        assert returned_dialog is dialog

    asyncio.run(scenario())


def test_usable_source_runtime_skips_managed_installation(app, monkeypatch):
    from relay_server import runtime_bootstrap, tray

    monkeypatch.setattr(tray, "_setup_is_explicit", lambda: False)
    monkeypatch.delattr(sys, "frozen", raising=False)
    checked = []
    monkeypatch.setattr(runtime_bootstrap, "source_runtime_ready", lambda ep: checked.append(ep) or True)
    monkeypatch.setattr(runtime_bootstrap, "activate_runtime", lambda: pytest.fail("must retain source runtime"))
    assert asyncio.run(ensure_runtime_gui("cuda")) == (True, None)
    assert checked == ["cuda"]


def test_frozen_gui_always_uses_managed_runtime(app, monkeypatch):
    from relay_server import runtime_bootstrap
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(runtime_bootstrap, "source_runtime_ready", lambda ep: pytest.fail("source check in frozen app"))
    monkeypatch.setattr(runtime_bootstrap, "activate_runtime", lambda: True)
    assert asyncio.run(ensure_runtime_gui("auto")) == (True, None)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("managed", [True, False], ids=["managed", "source"])
def test_a_tray_running_the_server_removes_old_runtimes_if_it_uses_the_new_one(
    app, monkeypatch, tmp_path, managed,
):
    # The runtime this tray's predecessor was using when the new one was
    # installed. An environment with its own CUDA stack leaves both alone.
    from relay_server import runtime_bootstrap, tray

    monkeypatch.setattr(tray, "_setup_is_explicit", lambda: managed)
    monkeypatch.setenv("UPSCALE_RELAY_RUNTIME_DIR", str(tmp_path / "runtimes"))
    monkeypatch.setattr(runtime_bootstrap, "_held_markers", {})
    current, old = runtime_bootstrap.runtime_dir(), tmp_path / "runtimes" / "ort1.28.0-old"
    for folder in (current, old):
        folder.mkdir(parents=True)
        (folder / ".runtime-ready.json").write_text(
            json.dumps({"stack_id": folder.name}), encoding="utf-8",
        )

    def activate():  # without changing this process's import path
        runtime_bootstrap._hold_runtime(current)
        return True

    monkeypatch.setattr(runtime_bootstrap, "activate_runtime", activate)
    monkeypatch.setattr(runtime_bootstrap, "source_runtime_ready", lambda ep: True)
    assert asyncio.run(tray._prepare_own_server("auto"))
    for thread in threading.enumerate():
        if thread.name == "old-runtimes":
            thread.join(timeout=30)
    assert current.is_dir()
    assert old.exists() is not managed


def _record_setup_dialogs(monkeypatch) -> list:
    """The dialogs ensure_runtime_gui creates, in order. Scanning
    QApplication.topLevelWidgets() instead found stale dialogs left by
    earlier tests whenever they had not been garbage-collected yet."""
    from relay_server import tray

    created = []

    class Recording(tray.RuntimeSetupDialog):
        def __init__(self):
            super().__init__()
            created.append(self)

    monkeypatch.setattr(tray, "RuntimeSetupDialog", Recording)
    return created


# Bugs caught: 0, False positives: 1
def test_linux_setup_asks_and_runs_passthrough_when_declined(app, monkeypatch):
    # Linux setup is explicit: nothing downloads until Install, and "Not now"
    # still starts the server, which runs passthrough without the runtime.
    from relay_server import runtime_bootstrap, tray

    monkeypatch.setattr(tray, "_setup_is_explicit", lambda: True)
    monkeypatch.delattr(sys, "frozen", raising=False)
    created = _record_setup_dialogs(monkeypatch)
    monkeypatch.setattr(runtime_bootstrap, "activate_runtime", lambda: False)
    monkeypatch.setattr(runtime_bootstrap, "source_runtime_ready", lambda ep: False)
    monkeypatch.setattr(
        runtime_bootstrap, "run_installer_process",
        lambda *_args: pytest.fail("installed without being asked"),
    )

    async def scenario():
        setup = asyncio.create_task(ensure_runtime_gui())
        dialog = None
        for _ in range(100):
            await asyncio.sleep(0.01)
            dialog = created[0] if created else None
            if dialog is not None and dialog.install_button.isVisible():
                break
        assert dialog is not None and dialog.install_button.isVisible()
        assert "4 GB" in dialog.label.text()
        assert dialog.close()  # the title-bar close means "Not now"
        assert await asyncio.wait_for(setup, timeout=1) == (True, None)
        assert not dialog.isVisible()

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 1
def test_linux_setup_installs_after_install_is_chosen(app, monkeypatch):
    from relay_server import runtime_bootstrap, tray

    monkeypatch.setattr(tray, "_setup_is_explicit", lambda: True)
    monkeypatch.delattr(sys, "frozen", raising=False)
    created = _record_setup_dialogs(monkeypatch)
    installed = []
    monkeypatch.setattr(runtime_bootstrap, "activate_runtime", lambda: bool(installed))
    monkeypatch.setattr(runtime_bootstrap, "source_runtime_ready", lambda ep: False)

    def installer(on_line, _on_process):
        installed.append(True)
        on_line("NVIDIA runtime is ready")
        return 0

    monkeypatch.setattr(runtime_bootstrap, "run_installer_process", installer)

    async def scenario():
        setup = asyncio.create_task(ensure_runtime_gui())
        dialog = None
        for _ in range(100):
            await asyncio.sleep(0.01)
            dialog = created[0] if created else None
            if dialog is not None and dialog.install_button.isVisible():
                break
        assert dialog is not None
        assert installed == []
        dialog.install_button.click()
        assert await asyncio.wait_for(setup, timeout=2) == (True, None)
        assert installed == [True]

    asyncio.run(scenario())


def test_config_dialog_load_and_apply_persists(app, settings):
    provider = next((choice for choice in EP_CHOICES if choice != "auto"), "auto")
    settings.ep = provider
    settings.port = 8600
    settings.library_dirs = ["C:/lib", "D:/shows"]

    tab = ServerTab(settings)
    try:
        assert tab.ep_combo.currentText() == provider
        assert tab.port_spin.value() == 8600
        assert [
            tab.library_list.item(index).text()
            for index in range(tab.library_list.count())
        ] == ["C:/lib", "D:/shows"]
        assert tab.logging_check.isChecked()
        assert not tab.has_changes()

        applied_provider = next(
            (choice for choice in available_ep_choices() if choice != provider),
            provider,
        )
        tab.ep_combo.setCurrentText(applied_provider)
        tab.port_spin.setValue(8700)
        tab.library_list.clear()
        tab.library_list.addItems(["C:/other", "E:/movies"])
        tab.models_edit.setText("C:/models")
        tab.logging_check.setChecked(False)
        assert tab.models_dir_pending() == "C:/models"
        # Nothing is written before the save.
        assert ServerSettings(scope="test-server-tray").port == 8600
        assert tab.save().saved == ["Saved server settings"]
        assert not tab.has_changes() and tab.models_dir_pending() is None

        fresh = ServerSettings(scope="test-server-tray")
        assert fresh.ep == applied_provider
        assert fresh.port == 8700
        assert fresh.library_dirs == ["C:/other", "E:/movies"]
        assert fresh.models_dir == "C:/models"
        assert fresh.file_logging is False
    finally:
        tab.deleteLater()


def test_config_dialog_adds_and_removes_library_folders(app, settings, monkeypatch):
    tab = ServerTab(settings)
    try:
        choices = iter(["C:/movies", "D:/shows", "C:/movies"])
        monkeypatch.setattr(
            "relay_server.tray.QFileDialog.getExistingDirectory",
            lambda *_args: next(choices),
        )
        tab._add_library_folder()
        tab._add_library_folder()
        tab._add_library_folder()  # duplicate is ignored
        assert [
            tab.library_list.item(index).text()
            for index in range(tab.library_list.count())
        ] == ["C:/movies", "D:/shows"]
        assert tab.has_changes()

        tab.library_list.item(0).setSelected(True)
        tab._remove_library_folders()
        assert tab.library_list.count() == 1
        assert tab.library_list.item(0).text() == "D:/shows"
    finally:
        tab.deleteLater()


def test_controller_start_stop_binds_and_releases_port(app, settings, tmp_path):
    settings.models_dir = str(tmp_path)  # empty models dir is fine
    settings.port = free_port_pair()
    settings.mdns = False  # Keep this listener/config test independent of LAN name collisions.
    first_library = tmp_path / "movies"
    second_library = tmp_path / "shows"
    first_library.mkdir()
    second_library.mkdir()
    settings.library_dirs = [str(first_library), str(second_library)]
    controller = ServerController(settings)
    events = []
    callback = events.append
    controller.event_callback = callback

    async def scenario():
        await controller.start()
        assert controller.running
        assert controller.server.stats_interval == 2.0
        assert controller.server.library.roots == (
            first_library.resolve(), second_library.resolve(),
        )
        # Connection/playback events must reach the tray callback on every
        # (re)started instance.
        assert controller.server.event_callback is callback
        # Applying a new port rebinds; the old listeners must be released so
        # the new instance can bind without EADDRINUSE.
        settings.port = free_port_pair()
        settings.file_logging = False
        await controller.start()
        assert controller.running
        assert controller.server.stats_interval is None
        await controller.stop()
        assert not controller.running

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("required", [False, True])
def test_the_trays_own_server_requires_pairing_only_when_set(app, settings, tmp_path, required):
    settings.models_dir = str(tmp_path)
    settings.port = free_port_pair()
    settings.mdns = False
    settings.require_pairing = required
    controller = ServerController(settings)

    async def scenario():
        await controller.start()
        client = RelayClient("127.0.0.1", settings.port)
        try:
            if required:
                with pytest.raises(ServerError, match="pairing_required"):
                    await client.connect()
            else:
                await client.connect()
        finally:
            await client.teardown()
            await controller.stop()

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_the_held_frames_switch_reaches_the_trays_own_server(app, settings, tmp_path):
    settings.models_dir = str(tmp_path)
    settings.port = free_port_pair()
    settings.mdns = False
    controller = ServerController(settings)

    async def reuses() -> bool:
        await controller.start()
        try:
            return controller.server.reuse_held_frames
        finally:
            await controller.stop()

    settings._qs.remove("server/reuse_held_frames")  # never saved: off
    tab = ServerTab(settings)
    try:
        assert not tab.held_frames_check.isChecked()
        assert asyncio.run(reuses()) is False
        tab.held_frames_check.setChecked(True)
        assert tab.save().saved == ["Saved server settings"]
        assert ServerSettings(scope="test-server-tray").reuse_held_frames is True
        assert asyncio.run(reuses()) is True
    finally:
        tab.deleteLater()


# Bugs caught: 0, False positives: 0
def test_the_server_tab_shows_a_code_and_revokes_devices(app, settings):
    tab = ServerTab(settings)
    box = tab.pairing_box
    try:
        assert box.isHidden()
        tab.pairing_check.setChecked(True)
        assert box.isHidden()  # the running server does not take codes yet
        tab.save()
        assert not box.isHidden()
        box.code_button.click()
        code = "".join(filter(str.isdigit, box.code_label.text().partition("·")[0]))
        assert not box.code_label.isHidden() and len(code) == 6
        # The server of the unit is another process with the same files.
        device, credential = Pairing().pair(code, "Tablet")
        box.refresh()
        assert box.code_label.isHidden()  # used up
        assert box.device_list.count() == 1
        assert "Tablet" in box.device_list.item(0).text() and device.id in box.device_list.item(0).text()
        box.code_button.click()
        assert not box.code_label.isHidden()
        Pairing().open_code()  # relay-server --pair
        box.refresh()
        assert box.code_label.isHidden()  # replaced
        assert not box.revoke_button.isEnabled()
        box.device_list.item(0).setSelected(True)
        box.revoke_button.click()
        assert box.device_list.count() == 0 and not Pairing().allows(credential)
        tab.pairing_check.setChecked(False)
        assert box.isHidden()
    finally:
        tab.deleteLater()


# Bugs caught: 0, False positives: 0
def test_the_server_tab_notices_devices_paired_or_revoked_elsewhere(app, settings):
    settings.require_pairing = True
    tab = ServerTab(settings)
    box = tab.pairing_box
    box._timer.setInterval(20)

    def wait_for(count: int) -> None:
        deadline = time.monotonic() + 5
        while box.device_list.count() != count:
            assert time.monotonic() < deadline
            app.processEvents()
            time.sleep(0.01)
    try:
        tab.show()
        device, _credential = Pairing().pair(Pairing().open_code(), "Tablet")
        wait_for(1)
        Pairing().revoke(device.id)
        wait_for(0)
        tab.hide()
        assert not box._timer.isActive()
    finally:
        tab.deleteLater()


# Bugs caught: 0, False positives: 0
def test_the_server_tab_says_when_a_code_or_a_revoking_failed(app, settings, monkeypatch):
    settings.require_pairing = True
    Pairing().pair(Pairing().open_code(), "Tablet")
    tab = ServerTab(settings)
    box = tab.pairing_box

    def fail(*_args):
        raise PermissionError("read-only")
    try:
        with monkeypatch.context() as patched:
            patched.setattr(Pairing, "open_code", fail)
            patched.setattr(Pairing, "revoke", fail)
            box.code_button.click()
            assert box.code_label.isHidden() and "could not be saved" in box.error_label.text()
            box.device_list.item(0).setSelected(True)
            box.revoke_button.click()
            assert "still has access" in box.error_label.text() and box.device_list.count() == 1
            box.refresh()
            assert not box.error_label.isHidden()
        box.revoke_button.click()
        assert box.error_label.isHidden() and box.device_list.count() == 0
    finally:
        tab.deleteLater()


def test_controller_start_raises_on_bad_library(app, settings, tmp_path):
    settings.models_dir = str(tmp_path)
    settings.port = free_port_pair()
    settings.library_dir = str(tmp_path / "does-not-exist")
    controller = ServerController(settings)

    async def scenario():
        with pytest.raises(ValueError):
            await controller.start()
        assert not controller.running

    asyncio.run(scenario())


def test_controller_serializes_overlapping_restarts(settings, monkeypatch):
    instances = []

    async def scenario():
        started, finish_start = asyncio.Event(), asyncio.Event()

        class Server:
            def __init__(self, models, port, **kwargs):
                self.port, self.running = port, False
                instances.append(self)

            async def start(self):
                started.set()
                await finish_start.wait()
                self.running = True

            async def stop(self):
                self.running = False

        monkeypatch.setattr("relay_server.tray.RelayServer", Server)
        controller = ServerController(settings)
        first = asyncio.create_task(controller.start())
        await started.wait()
        settings.port = 8690
        second = asyncio.create_task(controller.start())
        await asyncio.sleep(0)
        assert len(instances) == 1
        finish_start.set()
        await asyncio.gather(first, second)
        assert [server.port for server in instances if server.running] == [8690]
        await controller.stop()
        assert not any(server.running for server in instances)

    asyncio.run(scenario())


def test_controller_probes_for_display_mapping_until_one_is_found(settings, monkeypatch):
    # Autostart can run before the GPU driver is up: a miss is probed again
    # on the next (re)start, a find is kept for the run.
    from relay_server.display_mapping import DisplayMapper

    found, given = object(), []
    answers = iter([None, found])
    monkeypatch.setattr(DisplayMapper, "detect", classmethod(lambda cls, ffmpeg=None: next(answers)))

    class Server:
        def __init__(self, models, port, **kwargs):
            given.append(kwargs["display_mapper"])
            self.running = False

        async def start(self):
            self.running = True

        async def stop(self):
            self.running = False

    monkeypatch.setattr("relay_server.tray.RelayServer", Server)
    controller = ServerController(settings)

    async def scenario():
        for _ in range(3):
            await controller.start()
        await controller.stop()

    asyncio.run(scenario())
    assert given == [None, found, found]


def test_tray_gui_needs_only_qt_essentials_and_no_mpv():
    # The server GUI borrows the desktop client's theme and widgets; that must
    # not drag in the client's player stack or a Qt module outside Essentials.
    import subprocess

    code = (
        "import sys, relay_server.tray\n"
        "qt = {n.split('.')[1] for n in sys.modules if n.startswith('PySide6.Qt')}\n"
        "extra = qt - {'QtCore', 'QtGui', 'QtWidgets', 'QtSvg'}\n"
        "assert not extra, extra\n"
        "assert 'mpv' not in sys.modules and 'desktop_client.main_window' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_config_status_drives_dot_and_spinner(app, settings):
    tab = ServerTab(settings)
    try:
        tab.show()
        tab.set_server_status("Restarting server…", "", True)
        assert tab.busy_spinner.isVisible()
        assert tab.status_dot._color == "warn"
        tab.set_server_status("Running", "", False)
        assert not tab.busy_spinner.isVisible()
        assert tab.status_dot._color == "good"
        tab.set_server_status("Could not start: port unavailable", "", False)
        assert tab.status_dot._color == "bad"
    finally:
        tab.close()
        tab.deleteLater()


# Bugs caught: 0, False positives: 0
def test_server_gui_uses_the_oled_palette_whatever_the_system_scheme(app, settings):
    # Migrated from the scheme-switch test: the server GUI no longer follows
    # the system light/dark setting; it always installs the OLED palette.
    from PySide6.QtGui import QColor, QImage, QPalette
    from desktop_client import theme
    from relay_server.config_window import ConfigWindow
    from relay_server.tray import apply_theme

    previous_accent, system_dark = theme.accent_source(), theme.system_dark
    theme.system_dark = lambda _app: False  # a light desktop
    window = None
    try:
        applied = apply_theme(app)
        palette = app.palette()
        assert palette.color(QPalette.Window) == QColor("#000000")
        assert palette.color(QPalette.Highlight) == QColor("#e9a2a1")
        assert palette.color(QPalette.HighlightedText) == QColor("#000000")
        assert palette.color(QPalette.WindowText) == QColor("#e8e8e8")
        assert palette.color(QPalette.Text) == QColor("#e8e8e8")
        # Custom-painted widgets (status dot, switches) read the same palette.
        assert theme.current() is applied
        assert (applied.good, applied.warn, applied.bad) == ("#7bd88f", "#f0b072", "#f07178")
        sheet = app.styleSheet()
        assert "#7a3639" in sheet  # focus rings use border_focus
        assert "rgba(233, 162, 161, 14%)" in sheet  # hover: accent at alpha 0.14

        # Rendered: true black behind the window, salmon Save with black text.
        window = ConfigWindow(settings, ServerTab(settings))
        window.reload()
        window.show()
        app.processEvents()  # synchronous test, outside coroutine context
        image = window.grab().toImage().convertToFormat(QImage.Format_ARGB32)
        assert image.pixelColor(2, 2).name() == "#000000"
        button = window.save_button
        corner = button.mapTo(window, button.rect().topLeft())
        assert image.pixelColor(corner.x() + 6, corner.y() + button.height() // 2).name() == "#e9a2a1"
    finally:
        if window is not None:
            window.release()
            window.close()
            window.deleteLater()
        theme.system_dark = system_dark
        theme.apply_theme(app, "auto", previous_accent)  # what other tests expect


def test_config_port_reserves_media_port_and_explains_restart(app, settings):
    from relay_server.config_window import RESTART_NOTE, ConfigWindow

    window = ConfigWindow(settings, ServerTab(settings))
    try:
        window.reload()
        tab = window.server_tab
        tab.port_spin.setValue(65535)
        assert tab.port_spin.value() == 65534
        assert window.save_button.text() == "Save and restart"
        assert RESTART_NOTE == "Saving restarts the server and disconnects active playback."
        window.set_server_status("Restarting server…", "Control localhost:8590 · Media localhost:8591", True)
        assert not window.save_button.isEnabled()
        assert "8591" in tab.address_label.text()
    finally:
        window.release()
        window.deleteLater()


def test_tray_persists_failure_and_disables_restart_while_busy(app, settings, monkeypatch):
    tray = TrayApp(settings)
    tray.open_config()
    window = tray.config_window

    async def scenario():
        entered, finish = asyncio.Event(), asyncio.Event()
        attempts = []

        async def fail_start():
            attempts.append(True)
            entered.set()
            await finish.wait()
            raise OSError("port unavailable")

        monkeypatch.setattr(tray.controller, "start", fail_start)
        task = asyncio.create_task(tray.restart())
        await entered.wait()
        assert "Restarting" in window.server_tab.status_label.text()
        assert not window.save_button.isEnabled()
        assert not tray._restart_action.isEnabled()
        await tray.restart()
        assert len(attempts) == 1
        finish.set()
        await task
        assert "port unavailable" in window.server_tab.status_label.text()
        assert "port unavailable" in tray.tray.toolTip()
        assert window.save_button.isEnabled()
        assert tray._restart_action.isEnabled()

    try:
        asyncio.run(scenario())
    finally:
        window.close()
        tray.tray.hide()


def test_quit_exits_even_when_busy_and_the_server_will_not_stop(app, settings, monkeypatch):
    from relay_server import tray as tray_module

    tray = TrayApp(settings)
    armed, quits = [], []
    monkeypatch.setattr(tray_module, "_arm_exit_watchdog", lambda: armed.append(True))
    monkeypatch.setattr(tray_module, "_QUIT_STOP_TIMEOUT_S", 0.05)
    monkeypatch.setattr(tray_module.QApplication, "quit", lambda: quits.append(True))

    async def never_stops():
        await asyncio.Event().wait()

    monkeypatch.setattr(tray.controller, "stop", never_stops)
    tray._set_status("Restarting server…", busy=True)  # a start that never finished
    assert tray._quit_action.isEnabled()
    try:
        asyncio.run(tray.quit())
        assert armed == [True]
        assert quits == [True]
        asyncio.run(tray.quit())  # a second Quit is a no-op
        assert quits == [True]
    finally:
        tray.tray.hide()


@pytest.mark.parametrize("cancel", [False, True])
def test_controller_cleans_up_unpublished_startup(settings, monkeypatch, cancel):
    instances = []

    async def scenario():
        started = asyncio.Event()

        class Server:
            def __init__(self, *args, **kwargs):
                self.running = False
                instances.append(self)

            async def start(self):
                self.running = True
                started.set()
                if cancel:
                    await asyncio.Event().wait()
                raise OSError("control port unavailable")

            async def stop(self):
                self.running = False

        monkeypatch.setattr("relay_server.tray.RelayServer", Server)
        controller = ServerController(settings)
        task = asyncio.create_task(controller.start())
        await started.wait()
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else OSError):
            await task
        assert not controller.running
        assert not any(server.running for server in instances)

    asyncio.run(scenario())


def test_tray_app_start_failure_opens_config(app, settings, tmp_path, monkeypatch):
    settings.models_dir = str(tmp_path)
    settings.port = free_port_pair()
    settings.library_dir = str(tmp_path / "missing")
    tray = TrayApp(settings)
    assert tray.controller.event_callback == tray._server_event
    opened = []
    monkeypatch.setattr(tray, "open_config", lambda: opened.append(True))

    async def scenario():
        await tray.start()

    asyncio.run(scenario())
    assert opened == [True]
    tray.tray.hide()


def test_setup_diagnostics_writes_documents_log_without_stderr(tmp_path, monkeypatch):
    # A --windowed frozen build has sys.stderr is None; a bare
    # faulthandler.enable() would raise "sys.stderr is None" and the exe would
    # never start. setup_diagnostics() must fall back to a log file instead.
    import faulthandler

    from relay_server import tray

    real_stderr = sys.stderr  # captured before we blank it, for cleanup
    was_enabled = faulthandler.is_enabled()
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setenv("RELAY_GUI_LOG_DIR", str(tmp_path))
    tray._diagnostics_log = None
    tray._diagnostics_handler = None
    try:
        tray.setup_diagnostics(True)  # must not raise
        logging.getLogger("relay.test").info("documents log probe")
        tray._diagnostics_handler.flush()
        log_file = tmp_path / "upscale-relay-server.log"
        assert log_file.exists()
        assert "documents log probe" in log_file.read_text(encoding="utf-8")
        assert tray._diagnostics_log is not None
    finally:
        tray.configure_file_logging(False)
        # Restore faulthandler against the real stderr (still blanked here —
        # monkeypatch only undoes at teardown, after this finally runs).
        faulthandler.disable()
        if was_enabled and real_stderr is not None:
            faulthandler.enable(file=real_stderr)


def test_diagnostic_rotation_bounds_backups_and_preserves_native_writer_fd(tmp_path, monkeypatch):
    import faulthandler
    from relay_server import tray

    real_stderr = sys.stderr
    was_enabled = faulthandler.is_enabled()
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setenv("RELAY_GUI_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(tray, "_LOG_MAX_BYTES", 512)
    try:
        tray.setup_diagnostics(True)
        stream = tray._diagnostics_log
        descriptor = stream.fileno()
        logger = logging.getLogger("relay.rotation-test")
        for index in range(20):
            logger.info("sample %d %s", index, "x" * 256)
        backups = list(tmp_path.glob("upscale-relay-server.log.*"))
        assert len(backups) == 3
        assert all(path.stat().st_size <= 512 for path in backups)
        assert stream.fileno() == descriptor
        assert sys.stderr is stream
        assert faulthandler.is_enabled()
        os.write(descriptor, b"native crash writer after rotation\n")
        faulthandler.dump_traceback(file=stream)
        contents = tray.diagnostics_log_path().read_text()
        assert "native crash writer after rotation" in contents
        assert "test_diagnostic_rotation" in contents
    finally:
        tray.configure_file_logging(False)
        faulthandler.disable()
        if was_enabled and real_stderr is not None:
            faulthandler.enable(file=real_stderr)
