"""Pairing: the devices a server that asks for it lets in (docs/PROTOCOL.md §7).

Everything is a small file in the per-user state directory, readable by its
owner only. ``relay-server --pair`` and ``--revoke`` therefore work on a running
server, which looks at the files whenever it has to decide:

- ``pairing-code.json``: the code that is open now. It pairs one device.
- ``paired-devices/<id>.json``: one per device, so that pairing one and
  revoking another never write the same file.

Neither holds a code or a credential, only salted hashes of them. The hash is
a fast one: a credential is 32 random bytes, which nobody finds by trying. A
code is six digits, and what protects it is its lifetime and that a few wrong
answers withdraw it, not its hash.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .instance_lock import lock_dir

log = logging.getLogger("relay.pairing")

CODE_DIGITS = 6
CODE_LIFETIME_S = 600
CODE_ATTEMPTS = 5
_DEVICE_ID = re.compile(r"[0-9a-f]{8}")


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    paired_at: float


class Pairing:
    def __init__(self, directory: Path | None = None):
        directory = directory if directory is not None else lock_dir()
        self._code_path = directory / "pairing-code.json"
        self._devices_dir = directory / "paired-devices"
        self._wrong: tuple[str, int] = ("", 0)  # the open code's salt, wrong answers to it
        self._shown_salt = ""  # of the last code from open_code() here

    # -- the code ---------------------------------------------------------------

    def open_code(self) -> str:
        """A new code, which replaces one still open."""
        code = f"{secrets.randbelow(10 ** CODE_DIGITS):0{CODE_DIGITS}d}"
        record = _hashed(code)
        _write_private(self._code_path, {**record, "expires_at": time.time() + CODE_LIFETIME_S})
        self._shown_salt = record["salt"]
        return code

    def code_is_open(self) -> bool:
        """Whether the last code from here still pairs a device, and was not
        replaced by one from another process."""
        opened = _read(self._code_path)
        return (opened is not None and opened["salt"] == self._shown_salt
                and time.time() < opened["expires_at"])

    def pair(self, code: str, name: str) -> tuple[Device, str] | None:
        """The new device and its credential; None for a wrong or expired code."""
        opened = _read(self._code_path)
        if opened is None:
            return None
        if not time.time() < opened["expires_at"]:
            self._code_path.unlink(missing_ok=True)
            return None
        if not _matches(opened, "".join(filter(str.isdigit, code))):
            salt, wrong = self._wrong
            wrong = wrong + 1 if salt == opened["salt"] else 1
            self._wrong = (opened["salt"], wrong)
            if wrong >= CODE_ATTEMPTS:
                log.warning("pairing code withdrawn after %d wrong answers", wrong)
                self._code_path.unlink(missing_ok=True)
            return None
        # First, so that a failure below cannot leave a code that works twice.
        self._code_path.unlink(missing_ok=True)
        device_id = secrets.token_hex(4)
        while self._device_path(device_id).exists():
            device_id = secrets.token_hex(4)
        # The name comes from the device and is printed in a terminal.
        name = "".join(filter(str.isprintable, name)).strip()[:64] or "Unnamed device"
        device = Device(device_id, name, time.time())
        secret = secrets.token_urlsafe(32)
        _write_private(self._device_path(device_id), {
            **_hashed(secret), "name": device.name, "paired_at": device.paired_at})
        return device, f"{device_id}.{secret}"

    # -- the devices ------------------------------------------------------------

    def allows(self, credential: str) -> bool:
        device_id, _, secret = credential.partition(".")
        if not _DEVICE_ID.fullmatch(device_id):
            return False
        record = _read(self._device_path(device_id))
        return record is not None and _matches(record, secret)

    def devices(self) -> list[Device]:
        """The paired devices, the oldest first."""
        found = []
        for path in self._devices_dir.glob("*.json"):
            record = _read(path) if _DEVICE_ID.fullmatch(path.stem) else None
            if record is not None:
                found.append(Device(path.stem, str(record.get("name", "")),
                                    record["paired_at"]))
        return sorted(found, key=lambda device: device.paired_at)

    def revoke(self, device_id: str) -> bool:
        """Whether there was such a device; it is locked out from now on."""
        if not _DEVICE_ID.fullmatch(device_id):
            return False
        try:
            self._device_path(device_id).unlink()
        except FileNotFoundError:
            return False
        return True

    def _device_path(self, device_id: str) -> Path:
        return self._devices_dir / f"{device_id}.json"


def _hash(salt: str, secret: str) -> str:
    # A request header can hold bytes that are not text.
    return hashlib.sha256(
        bytes.fromhex(salt) + secret.encode("utf-8", "surrogateescape")).hexdigest()


def _hashed(secret: str) -> dict:
    salt = secrets.token_hex(16)
    return {"salt": salt, "hash": _hash(salt, secret)}


def _matches(record: dict, secret: str) -> bool:
    return hmac.compare_digest(record["hash"], _hash(record["salt"], secret))


def _write_private(path: Path, record: dict) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # mkstemp creates the file for its owner only.
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pairing-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(record, file)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _read(path: Path) -> dict | None:
    """The record, or None if there is none that can be used: nobody gets in
    on a file that is damaged or cannot be read."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        bytes.fromhex(record["salt"])
        record["hash"].encode("ascii")
        for time_field in ("expires_at", "paired_at"):
            record[time_field] = float(record.get(time_field, 0))
        return record
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        log.warning("ignoring %s: %s", path, type(error).__name__)
        return None
