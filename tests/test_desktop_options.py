import pytest

pytest.importorskip("PySide6")  # desktop client is an optional extra

"""Desktop command-line option parsing."""

from pathlib import Path

from desktop_client.app import parse_args
from desktop_client.options import DesktopOptions


def test_relay_flags_are_consumed_and_qt_flags_are_preserved():
    options, qt_args = parse_args([
        "--debug", "--trace", "--mpv-osc", "--no-hwdec",
        "--mpv-scripts", "--headless", "--settings-scope", "smoke",
        "--input-conf", "/tmp/keys.conf", "-platform", "offscreen",
    ])
    assert options.debug
    assert options.trace
    assert options.mpv_osc
    assert options.no_hwdec
    assert options.mpv_scripts
    assert options.headless
    assert options.settings_scope == "smoke"
    assert options.input_conf_path == Path("/tmp/keys.conf")
    assert qt_args == ["-platform", "offscreen"]


# Bugs caught: 0, False positives: 0
def test_only_a_settings_scope_has_a_downloads_lock_of_its_own():
    """Without one the list of downloads is the user's, also when headless."""
    assert DesktopOptions(headless=True).lock_root is None
    assert DesktopOptions(settings_scope="test-options").lock_root is not None
