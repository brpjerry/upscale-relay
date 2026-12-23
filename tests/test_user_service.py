"""The tray GUI's control of the systemd user unit (no real systemd needed)."""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import replace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("qasync")

from PySide6.QtWidgets import QApplication

from relay_server import autostart, tray as tray_module, user_service
from relay_server.instance_lock import TRAY_LOCK_NAME, acquire_instance_lock
from relay_server.config_window import ConfigWindow
from relay_server.tray import ServerTab, TrayApp
from relay_server.user_service import (
    ServiceError,
    ServiceSettings,
    ServiceState,
    find_user_service,
    parse_args_value,
    replace_args_value,
)

RUNNING = ServiceState("loaded", "active", "running")
STOPPED = ServiceState("loaded", "inactive", "dead")
RETRYING = ServiceState("loaded", "activating", "auto-restart")


class FakeService:
    unit = "test.service"

    def __init__(self, state, error=None):
        self.current = state
        self.error = error
        self.calls = []

    def state(self):
        return self.current

    def _act(self, name, state):
        self.calls.append(name)
        if self.error:
            raise ServiceError(self.error)
        self.current = state

    def start(self):
        self._act("start", RUNNING)

    def restart(self):
        self._act("restart", RUNNING)

    def stop(self):
        self._act("stop", STOPPED)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("UPSCALE_RELAY_LOCK_DIR", str(tmp_path / "state"))
    # ServerTab.save re-registers autostart on Windows: keep off the real Run key.
    monkeypatch.setattr(autostart, "is_supported", lambda: False)


@pytest.fixture()
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def env_file(tmp_path):
    path = tmp_path / "upscale-relay" / "server.env"
    path.parent.mkdir()
    return path


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("text, expected", [
    # Each form was checked against systemd 262's own parsing.
    ("", []),
    ("# RELAY_SERVER_ARGS=--no-mdns\n", []),
    ("RELAY_SERVER_ARGS=\n", []),
    ('RELAY_SERVER_ARGS=--library "/mnt/nas/My Films"\n', ["--library", "/mnt/nas/My Films"]),
    ('RELAY_SERVER_ARGS="--library /srv/video --ep tensorrt"\n',
     ["--library", "/srv/video", "--ep", "tensorrt"]),
    ("RELAY_SERVER_ARGS='--library \"/mnt/My Films\" --ep cuda'\n",
     ["--library", "/mnt/My Films", "--ep", "cuda"]),
    ("RELAY_SERVER_ARGS=--library /srv \\\n  --ep cuda\nOTHER=1\n",
     ["--library", "/srv", "--ep", "cuda"]),
    ('RELAY_SERVER_ARGS=--library "/q\\\\"uote/b\\\\\\\\ack"\n', ["--library", '/q"uote/b\\ack']),
])
def test_server_env_arguments_read_as_systemd_reads_them(text, expected):
    assert parse_args_value(text) == expected


# Bugs caught: 0, False positives: 0
def test_replacing_arguments_keeps_the_rest_of_the_file():
    text = "# mine\nCUDA_VISIBLE_DEVICES=0\nRELAY_SERVER_ARGS=--ep cuda \\\n --no-mdns\nLAST=1"
    args = ["--library", "/mnt/My Films", "--library", "/a\\b \"c\" 'd'"]
    updated = replace_args_value(text, args)
    assert parse_args_value(updated) == args
    assert updated.startswith("# mine\nCUDA_VISIBLE_DEVICES=0\nRELAY_SERVER_ARGS=")
    assert updated.endswith("\nLAST=1")
    assert replace_args_value("A=1", ["-v"]) == "A=1\nRELAY_SERVER_ARGS=-v\n"


# Bugs caught: 1, False positives: 0
def test_a_quoted_first_argument_is_not_taken_for_a_quoted_value():
    # systemd 262 reads a value that starts with a quote as quoted whole, and
    # split this path; an escaped leading quote keeps the words apart.
    args = ["--ffmpeg=/opt/my ffmpeg/ffmpeg", "-v"]
    text = replace_args_value("", args)
    assert text.startswith('RELAY_SERVER_ARGS=\\"')
    assert parse_args_value(text) == args


# Bugs caught: 1, False positives: 0
@pytest.mark.parametrize("value", ['"--library" "/mnt/My Films"', "'--ep' 'cuda'", '"--ep'])
def test_values_systemd_would_run_together_are_refused(value):
    with pytest.raises(ValueError):
        parse_args_value(f"RELAY_SERVER_ARGS={value}\n")


# Bugs caught: 0, False positives: 0
def test_pane_edits_server_env_and_keeps_options_it_does_not_show(app, env_file):
    env_file.write_text(
        "RELAY_SERVER_ARGS=--library /srv/a --ep tensorrt --seek-discard-max-s 2 -v\n")
    tab = ServerTab(ServiceSettings(env_file))
    try:
        # The provider list must not depend on an onnxruntime in this process.
        assert tab.ep_combo.currentText() == "tensorrt"
        assert not tab.models_edit.isEnabled()
        assert not tab.has_changes() and tab.models_dir_pending() is None
        tab.port_spin.setValue(9000)
        tab.mdns_check.setChecked(False)
        tab.library_list.addItem("/srv/My Shows")
        assert tab.has_changes()
        assert tab.save().saved == ["Saved server settings"]
        assert not tab.has_changes()
    finally:
        tab.deleteLater()
    assert parse_args_value(env_file.read_text()) == [
        "--library", "/srv/a", "--library", "/srv/My Shows", "--ep", "tensorrt",
        "--port", "9000", "--no-mdns", "--seek-discard-max-s", "2", "-v",
    ]


# Bugs caught: 0, False positives: 0
def test_unreadable_server_env_is_never_overwritten(app, env_file):
    broken = 'RELAY_SERVER_ARGS=--library "/srv/unbalanced\n'
    env_file.write_text(broken)
    settings = ServiceSettings(env_file)
    window = ConfigWindow(settings, ServerTab(settings))
    try:
        window.reload()
        window.set_server_status("Running", "")
        assert not window.save_button.isEnabled()
        assert str(env_file) in window.error_label.text()
        # Even a save that got through is refused by the tab itself.
        window.server_tab.port_spin.setValue(9000)
        report = window.server_tab.save()
        assert not report.saved and str(env_file) in report.skipped[0]
    finally:
        window.release()
        window.deleteLater()
    assert env_file.read_text() == broken


def _tray(service, env_file, monkeypatch):
    tray = TrayApp(ServiceSettings(env_file), service)
    monkeypatch.setattr(tray, "open_config", lambda: None)
    notes = []
    monkeypatch.setattr(tray, "_notify", lambda text, error=False: notes.append((text, error)))
    return tray, notes


async def _start(tray):
    await tray.start()
    tray._watch_task.cancel()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("state, calls", [(RUNNING, []), (STOPPED, ["start"])])
def test_tray_attaches_to_a_running_unit_and_starts_a_stopped_one(
    app, env_file, monkeypatch, state, calls,
):
    service = FakeService(state)
    tray, _notes = _tray(service, env_file, monkeypatch)
    quits = []
    monkeypatch.setattr(tray_module, "_arm_exit_watchdog", lambda: None)
    monkeypatch.setattr(tray_module.QApplication, "quit", lambda: quits.append(True))

    async def scenario():
        await _start(tray)
        assert service.calls == calls
        assert tray._status == "Running" and not tray._busy
        await tray.quit()

    try:
        asyncio.run(scenario())
    finally:
        tray.tray.hide()
    assert quits == [True]
    assert service.calls == calls  # Quit leaves the service running


# Bugs caught: 0, False positives: 0
def test_stop_and_restart_act_on_the_unit(app, env_file, monkeypatch):
    service = FakeService(RUNNING)
    tray, _notes = _tray(service, env_file, monkeypatch)

    async def scenario():
        await _start(tray)
        await tray.stop_service()
        assert tray._status == "Stopped"
        assert tray._restart_action.text() == "Start server"
        assert not tray._stop_action.isEnabled()
        await tray.restart()
        assert tray._status == "Running"
        assert tray._stop_action.isEnabled()

    try:
        asyncio.run(scenario())
    finally:
        tray.tray.hide()
    assert service.calls == ["stop", "restart"]


# Bugs caught: 0, False positives: 0
def test_failed_unit_start_stays_visible(app, env_file, monkeypatch):
    service = FakeService(STOPPED, error="unit is broken")
    tray, notes = _tray(service, env_file, monkeypatch)
    try:
        asyncio.run(_start(tray))
        tray._show_service_state(STOPPED)  # the next poll
        assert "unit is broken" in tray._status
        assert notes[-1][1]
    finally:
        tray.tray.hide()


# Bugs caught: 1, False positives: 0
def test_a_failed_start_is_forgotten_once_the_unit_runs(app, env_file, monkeypatch):
    tray, _notes = _tray(FakeService(STOPPED, error="unit is broken"), env_file, monkeypatch)
    try:
        asyncio.run(_start(tray))
        tray._show_service_state(RUNNING)  # started elsewhere
        tray._show_service_state(STOPPED)  # and stopped there
        assert tray._status == "Stopped"
    finally:
        tray.tray.hide()


# Bugs caught: 1, False positives: 0
def test_restart_announces_the_port_now_in_server_env(app, env_file, monkeypatch):
    tray, notes = _tray(FakeService(RUNNING), env_file, monkeypatch)

    async def scenario():
        await _start(tray)
        env_file.write_text("RELAY_SERVER_ARGS=--port 9100\n")  # edited by hand
        await tray.restart()

    try:
        asyncio.run(scenario())
        assert "9100" in notes[-1][0]
        assert "9100" in tray._address_action.text()
    finally:
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("listen,shown", [
    ("--listen [2001:DB8:0::7]", "[2001:db8::7]"),
    ("--listen 0:0:0:0:0:0:0:0", "[::1]"),
    ("--listen :: --listen 0.0.0.0", "192.0.2.10"),
    ("", "192.0.2.10"),
])
def test_the_address_shown_is_one_that_works(app, env_file, monkeypatch, listen, shown):
    monkeypatch.setattr("relay_server.mdns.primary_ipv4", lambda: "192.0.2.10")
    env_file.write_text(f"RELAY_SERVER_ARGS={listen}\n")
    tray, _notes = _tray(FakeService(RUNNING), env_file, monkeypatch)
    try:
        assert tray._connection_address() == f"Control {shown}:8590 · Media {shown}:8591"
    finally:
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_an_open_window_shows_what_the_restarted_unit_requires(app, env_file, monkeypatch):
    tray, _notes = _tray(FakeService(RUNNING), env_file, monkeypatch)

    async def scenario():
        await _start(tray)
        TrayApp.open_config(tray)
        tab = tray.config_window.server_tab
        for line, required in (("--require-pairing --reuse-held-frames", True), ("", False)):
            env_file.write_text(f"RELAY_SERVER_ARGS={line}\n")  # edited by hand
            await tray.restart()
            assert tab.pairing_check.isChecked() is required
            assert tab.held_frames_check.isChecked() is required
            assert tab.pairing_box.isHidden() is not required and not tab.has_changes()
        # An edit that is not saved yet neither prevents that nor gets lost.
        port = tab.port_spin.value()
        tab.port_spin.setValue(9200)
        env_file.write_text("RELAY_SERVER_ARGS=--require-pairing\n")
        await tray.restart()
        assert tab.pairing_check.isChecked() and not tab.pairing_box.isHidden()
        assert tab.port_spin.value() == 9200 and tab.has_changes()
        tab.port_spin.setValue(port)
        assert not tab.has_changes()

    try:
        asyncio.run(scenario())
    finally:
        tray.config_window.release()
        tray.config_window.close()
        tray.config_window.deleteLater()
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_a_restart_outside_the_tray_is_noticed_between_two_looks(app, env_file, monkeypatch):
    env_file.write_text("RELAY_SERVER_ARGS=--require-pairing\n")
    tray, _notes = _tray(FakeService(RUNNING), env_file, monkeypatch)
    try:
        asyncio.run(_start(tray))
        TrayApp.open_config(tray)
        tab = tray.config_window.server_tab
        tray._show_service_state(replace(RUNNING, invocation="1"))
        tab.mdns_check.setChecked(not tab.mdns_check.isChecked())
        env_file.write_text("RELAY_SERVER_ARGS=--port 9100\n")
        tray._show_service_state(replace(RUNNING, invocation="1"))
        assert tab.pairing_check.isChecked()  # the running server still requires it
        # The file was being written when the tray looked.
        text = env_file.read_text()
        env_file.write_text("RELAY_SERVER_ARGS='--port\n")
        tray._show_service_state(replace(RUNNING, invocation="2"))
        env_file.write_text(text)
        tray._show_service_state(replace(RUNNING, invocation="2"))
        assert not tab.pairing_check.isChecked() and tab.pairing_box.isHidden()
        assert "9100" in tray._address_action.text()
        assert tab.has_changes()  # the edit that is not saved yet
    finally:
        tray.config_window.release()
        tray.config_window.close()
        tray.config_window.deleteLater()
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_requiring_pairing_is_an_option_of_the_unit(app, env_file):
    env_file.write_text("RELAY_SERVER_ARGS=--require-pairing\n")
    tab = ServerTab(ServiceSettings(env_file))
    try:
        assert tab.pairing_check.isChecked()
        tab.pairing_check.setChecked(False)
        tab.save()
        assert parse_args_value(env_file.read_text()) == []
        # Added by hand while the window is open: another change must not drop it.
        env_file.write_text("RELAY_SERVER_ARGS=--require-pairing\n")
        tab.port_spin.setValue(9000)
        tab.save()
        assert parse_args_value(env_file.read_text()) == ["--port", "9000", "--require-pairing"]
        assert tab.pairing_check.isChecked() and not tab.pairing_box.isHidden()
        assert not tab.has_changes()
        tab.pairing_check.setChecked(False)
        tab.save()
        tab.pairing_check.setChecked(True)
        tab.save()
        assert parse_args_value(env_file.read_text()) == ["--port", "9000", "--require-pairing"]
    finally:
        tab.deleteLater()


# Bugs caught: 0, False positives: 0
def test_reusing_held_frames_is_an_option_of_the_unit(app, env_file):
    env_file.write_text("RELAY_SERVER_ARGS=--reuse-held-frames --seek-discard-max-s 2\n")
    tab = ServerTab(ServiceSettings(env_file))
    try:
        assert tab.held_frames_check.isChecked()
        tab.port_spin.setValue(9000)
        tab.save()
        others = ["--seek-discard-max-s", "2"]
        assert parse_args_value(env_file.read_text()) == ["--port", "9000", "--reuse-held-frames", *others]
        for on, flag in ((False, []), (True, ["--reuse-held-frames"])):
            tab.held_frames_check.setChecked(on)
            assert tab.has_changes()
            tab.save()
            assert parse_args_value(env_file.read_text()) == ["--port", "9000", *flag, *others]
        # Removed by hand while the window is open: another change must not bring it back.
        env_file.write_text("RELAY_SERVER_ARGS=--port 9000\n")
        tab.port_spin.setValue(9100)
        tab.save()
        assert parse_args_value(env_file.read_text()) == ["--port", "9100"]
        assert not tab.held_frames_check.isChecked() and not tab.has_changes()
    finally:
        tab.deleteLater()


# Bugs caught: 0, False positives: 0
def test_a_listening_address_is_shown_and_survives_a_save(app, env_file, monkeypatch):
    env_file.write_text("RELAY_SERVER_ARGS=--listen 192.0.2.7 --listen 127.0.0.1\n")
    tray, _notes = _tray(FakeService(RUNNING), env_file, monkeypatch)
    tab = ServerTab(ServiceSettings(env_file))
    try:
        asyncio.run(_start(tray))
        assert "192.0.2.7:8590" in tray._address_action.text()
        tab.port_spin.setValue(9000)
        tab.save()
        assert parse_args_value(env_file.read_text()) == [
            "--port", "9000", "--listen", "192.0.2.7", "--listen", "127.0.0.1"]
    finally:
        tab.deleteLater()
        tray.tray.hide()


# Bugs caught: 1, False positives: 0
@pytest.mark.parametrize("after", [RETRYING, ServiceState("loaded", "activating", "start-pre")])
def test_a_start_still_settling_leaves_the_menu_usable(app, env_file, monkeypatch, after):
    service = FakeService(STOPPED)
    service.start = lambda: setattr(service, "current", after)
    tray, notes = _tray(service, env_file, monkeypatch)
    try:
        asyncio.run(_start(tray))
        assert tray._restart_action.isEnabled()
        if after.failing:  # no "Started" beside the failure
            assert [error for _text, error in notes] == [True]
    finally:
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_a_server_that_keeps_failing_is_announced_once(app, env_file, monkeypatch):
    # Restart=on-failure retries every 5 s and never reaches "failed".
    tray, notes = _tray(FakeService(RUNNING), env_file, monkeypatch)
    try:
        for state in (RETRYING, RUNNING, RETRYING, RUNNING, RETRYING):
            tray._show_service_state(state)
        assert tray._status.startswith("Could not")
        assert "journalctl" in tray._status
        assert len(notes) == 1
        for _ in range(tray_module._SERVICE_STEADY_POLLS):
            tray._show_service_state(RUNNING)
        assert tray._status == "Running"
        tray._show_service_state(RETRYING)  # a crash after a healthy run
        assert len(notes) == 2
    finally:
        tray.tray.hide()


# Bugs caught: 0, False positives: 0
def test_instance_claims():
    server_lock = acquire_instance_lock()
    # Someone's own relay-server: starting the unit would only fail in a loop.
    # (This process holds the lock, so a fresh one stands in for the tray.)
    import subprocess

    code = (
        "from relay_server import tray, user_service\n"
        "from relay_server.instance_lock import AlreadyRunningError\n"
        "class S:\n"
        "    def __init__(s, a): s.a = a\n"
        "    def state(s): return user_service.ServiceState('loaded', s.a, '')\n"
        "try:\n"
        "    tray._claim_instance(S('inactive'))\n"
        "    raise SystemExit('started over a running server')\n"
        "except AlreadyRunningError: pass\n"
        "lock = tray._claim_instance(S('active'))\n"
        f"assert lock.path.name == {TRAY_LOCK_NAME!r}\n"
    )
    try:
        subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
    finally:
        server_lock.release()


# Bugs caught: 0, False positives: 0
def test_only_a_startable_unit_is_used(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(user_service.shutil, "which", lambda _name: "/usr/bin/systemctl")
    for load, used in (("loaded", True), ("not-found", False), ("masked", False)):
        monkeypatch.setattr(
            user_service.UserService, "state", lambda self, load=load: ServiceState(load, "", ""))
        assert (find_user_service() is not None) is used, load

    def no_bus(self):
        raise ServiceError("Failed to connect to bus")

    monkeypatch.setattr(user_service.UserService, "state", no_bus)
    assert find_user_service() is None
