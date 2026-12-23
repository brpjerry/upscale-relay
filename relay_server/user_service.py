"""The packaged systemd user unit, as the tray GUI drives it (Linux).

When ``upscale-relay-server.service`` is installed the tray controls it
through ``systemctl --user`` instead of running a server of its own, and its
configuration pane edits the unit's ``server.env`` (``RELAY_SERVER_ARGS``).
No widgets here; ``systemctl`` calls block, so the running GUI makes them from
worker threads.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .gui_settings import default_models_dir
from .server import listen_address

UNIT = "upscale-relay-server.service"
_VARIABLE = "RELAY_SERVER_ARGS"
_QUERY_TIMEOUT_S = 5.0
# A stop waits for the server's session teardown; systemd itself gives up
# after 90 s (DefaultTimeoutStopSec).
_ACTION_TIMEOUT_S = 120.0


class ServiceError(RuntimeError):
    """systemctl could not do what was asked."""


@dataclass(frozen=True)
class ServiceState:
    load: str
    active: str
    sub: str
    invocation: str = ""  # another one after every start

    @property
    def available(self) -> bool:
        """Installed and startable: neither missing, masked nor malformed."""
        return self.load == "loaded"

    @property
    def started(self) -> bool:
        """Running, or on its way (including systemd's restart delay)."""
        return self.active in ("active", "activating", "reloading")

    @property
    def failing(self) -> bool:
        # The unit has Restart=on-failure with a 5 s delay, so a server that
        # cannot start sits in auto-restart and never reaches "failed".
        return self.active == "failed" or self.sub.startswith("auto-restart")


class UserService:
    def __init__(self, unit: str = UNIT):
        self.unit = unit

    def _run(self, *args: str, timeout: float) -> str:
        try:
            result = subprocess.run(
                ["systemctl", "--user", *args],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as err:
            raise ServiceError(f"systemctl {args[0]}: {err}") from err
        if result.returncode:
            detail = result.stderr.strip() or f"exit status {result.returncode}"
            raise ServiceError(f"systemctl {args[0]}: {detail}")
        return result.stdout

    def _show(self, *properties: str) -> dict[str, str]:
        output = self._run(
            "show", self.unit, *(f"--property={name}" for name in properties),
            timeout=_QUERY_TIMEOUT_S,
        )
        return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)

    def state(self) -> ServiceState:
        values = self._show("LoadState", "ActiveState", "SubState", "InvocationID")
        return ServiceState(
            values.get("LoadState", ""), values.get("ActiveState", ""),
            values.get("SubState", ""), values.get("InvocationID", ""),
        )

    def start(self) -> None:
        self._run("start", self.unit, timeout=_ACTION_TIMEOUT_S)

    def restart(self) -> None:
        self._run("restart", self.unit, timeout=_ACTION_TIMEOUT_S)

    def stop(self) -> None:
        self._run("stop", self.unit, timeout=_ACTION_TIMEOUT_S)

    def environment_file(self) -> Path:
        """Where the unit reads ``server.env``, as systemd resolved it."""
        try:
            value = self._show("EnvironmentFiles").get("EnvironmentFiles", "")
        except ServiceError:
            value = ""
        path = re.sub(r" \(ignore_errors=(yes|no)\)$", "", value)
        if path.endswith("/server.env"):
            return Path(path)
        config = Path(os.environ.get("XDG_CONFIG_HOME") or "")
        if not config.is_absolute():
            config = Path.home() / ".config"
        return config / "upscale-relay" / "server.env"


def find_user_service() -> UserService | None:
    """The unit when this user's systemd can run it, else None: the tray then
    runs the server itself (Windows, no systemd, not installed, masked)."""
    if not sys.platform.startswith("linux") or shutil.which("systemctl") is None:
        return None
    service = UserService()
    try:
        return service if service.state().available else None
    except ServiceError:
        return None


# One assignment, with backslash-continued lines and a value that may be
# quoted as a whole. Comments (# or ;) never match.
_ASSIGNMENT = re.compile(
    rf"^[ \t]*{_VARIABLE}[ \t]*=(?P<value>(?:\\\n|\\.|[^\\\n])*)$", re.MULTILINE,
)


def _unquote_value(raw: str) -> str:
    """systemd's environment-file value: one level of quoting or escaping."""
    value = raw.replace("\\\n", "").strip()
    if value[:1] in ("'", '"'):
        quote = value[0]
        # One quoted literal only: systemd joins several into one value.
        literal = r"'[^']*'" if quote == "'" else r'"(?:\\.|[^"\\])*"'
        if not re.fullmatch(literal, value):
            raise ValueError(f"{_VARIABLE} has an unbalanced or unsupported quote")
        inner = value[1:-1]
        return inner if quote == "'" else re.sub(r'\\(["\\$`])', r"\1", inner)
    return re.sub(r"\\(.)", r"\1", value)


def parse_args_value(text: str) -> list[str]:
    """The arguments ``RELAY_SERVER_ARGS`` passes; the last assignment wins."""
    matches = list(_ASSIGNMENT.finditer(text))
    return shlex.split(_unquote_value(matches[-1]["value"])) if matches else []


def _quote_argument(argument: str) -> str:
    if argument and not re.search(r"[\s\"'\\]", argument):
        return argument
    return '"' + re.sub(r'(["\\])', r"\\\1", argument) + '"'


def replace_args_value(text: str, args: list[str]) -> str:
    """``text`` with ``RELAY_SERVER_ARGS`` set to ``args``, the rest untouched.

    Two levels: systemd splits the variable into words (quotes, backslashes)
    after the file's own parser has removed one level of backslashes.
    """
    value = " ".join(_quote_argument(arg) for arg in args).replace("\\", "\\\\")
    if value.startswith('"'):
        # Unescaped, the file's parser would take it as quoting the whole value.
        value = "\\" + value
    line = f"{_VARIABLE}={value}"
    matches = list(_ASSIGNMENT.finditer(text))
    if matches:
        return text[:matches[-1].start()] + line + text[matches[-1].end():]
    if text and not text.endswith("\n"):
        text += "\n"
    return text + line + "\n"


def _option_parser() -> argparse.ArgumentParser:
    """The relay-server options the configuration pane edits."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--models-dir")
    parser.add_argument("--port", type=int, default=8590)
    parser.add_argument("--listen", action="append", type=listen_address)
    parser.add_argument("--ep", default="auto")
    parser.add_argument("--library", action="append")
    parser.add_argument("--no-mdns", action="store_true")
    parser.add_argument("--require-pairing", action="store_true")
    parser.add_argument("--reuse-held-frames", action="store_true")
    return parser


class ServiceSettings:
    """``server.env`` with the attributes of ``ServerSettings`` the pane uses.

    ``save`` keeps every option the pane does not show. The models folder is
    the unit's own and is only displayed.
    """

    # The unit logs to the journal; the tray keeps no log file of its own.
    file_logging = False

    def __init__(self, path: Path):
        self.path = path
        self.error: str | None = None
        self.port = 8590
        self.listen: list[str] = []  # kept, and shown as the server's address
        self.ep = "auto"
        self.library_dirs: list[str] = []
        self.mdns = True
        self.require_pairing = False
        self.reuse_held_frames = False
        self.models_dir = default_models_dir()
        self._models_arg: str | None = None
        self._other: list[str] = []
        self.load()

    def _read(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def load(self) -> None:
        """Read the file; what cannot be understood goes to ``error`` and
        must not be written over."""
        self.error = None
        try:
            options, other = _option_parser().parse_known_args(parse_args_value(self._read()))
        except (OSError, ValueError, argparse.ArgumentError) as err:
            self.error = f"Could not read {self.path}: {err}"
            return
        self.port = options.port
        self.listen = options.listen or []
        self.ep = options.ep
        self.library_dirs = options.library or []
        self.mdns = not options.no_mdns
        self.require_pairing = options.require_pairing
        self.reuse_held_frames = options.reuse_held_frames
        self._models_arg = options.models_dir
        self.models_dir = options.models_dir or default_models_dir()
        self._other = other

    def _arguments(self) -> list[str]:
        args = [part for folder in self.library_dirs for part in ("--library", folder)]
        if self.ep != "auto":
            args += ["--ep", self.ep]
        if self.port != 8590:
            args += ["--port", str(self.port)]
        args += [part for address in self.listen for part in ("--listen", address)]
        if not self.mdns:
            args.append("--no-mdns")
        if self.require_pairing:
            args.append("--require-pairing")
        if self.reuse_held_frames:
            args.append("--reuse-held-frames")
        if self._models_arg is not None:
            args += ["--models-dir", self._models_arg]
        return args + self._other

    def save(self) -> None:
        """Write the current values. Raises OSError."""
        text = self._read()
        updated = replace_args_value(text, self._arguments())
        if updated == text:
            return
        # Through a symlink (dotfile managers), and never half written.
        target = self.path.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".new")
        temporary.write_text(updated, encoding="utf-8")
        if target.exists():
            shutil.copymode(target, temporary)
        temporary.replace(target)
