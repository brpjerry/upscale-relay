"""The client's side of pairing (docs/PROTOCOL.md §7.1): trading a code for a
credential, and keeping the credentials of the servers paired with."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

import aiohttp

log = logging.getLogger("relay.client")

# What a request header can carry: a credential is visible ASCII.
_CREDENTIAL = re.compile(r"[\x21-\x7e]{1,512}")


class PairingError(RuntimeError):
    """The server did not pair this device; the message is for the user."""


async def pair(base_url: str, code: str, device_name: str) -> str:
    """The credential the server at ``base_url`` gives for ``code``. Raises
    PairingError when it refuses, ConnectionError when it cannot be asked."""
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as http:
            async with http.post(
                f"{base_url}/pair", json={"code": code, "device_name": device_name},
                allow_redirects=False,  # the code is for this server only
            ) as response:
                status = response.status
                try:
                    answer = await response.json(content_type=None)
                except ValueError:
                    answer = None
    except (aiohttp.ClientError, TimeoutError, OSError) as error:
        raise ConnectionError(
            f"could not reach the server: {str(error) or type(error).__name__}") from None
    answer = answer if isinstance(answer, dict) else {}
    if status == 404:
        raise PairingError("This server does not use pairing.")
    if status != 200:
        raise PairingError(str(answer.get("message") or f"The server refused (HTTP {status})."))
    credential = answer.get("credential")
    if not isinstance(credential, str) or not _CREDENTIAL.fullmatch(credential):
        raise PairingError("The server's answer has no usable credential.")
    return credential


def default_store_path() -> Path:
    """Among the state files, not the settings, which people copy and publish."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    else:
        root = Path(os.environ.get("XDG_STATE_HOME") or "")
        if not root.is_absolute():  # XDG: a relative value is ignored
            root = Path.home() / ".local" / "state"
    return root / "upscale-relay" / "server-credentials.json"


class CredentialStore:
    """One credential per server address, in a file only its user can read.

    By address and not by ``server_id``: a credential must reach only the host
    it was made at, and any host can claim any id.
    """

    def __init__(self, path: Path | None = None):
        self.path = path if path is not None else default_store_path()
        self._unsaved: dict[str, str] = {}  # what could not be saved works for this run

    def get(self, host: str, port: int) -> str | None:
        try:
            saved = self._read()
        except OSError as error:
            log.warning("cannot read %s: %s", self.path, type(error).__name__)
            saved = {}
        credential = {**saved, **self._unsaved}.get(_key(host, port))
        if isinstance(credential, str) and _CREDENTIAL.fullmatch(credential):
            return credential
        return None

    def set(self, host: str, port: int, credential: str) -> None:
        """Raises OSError if it cannot be saved."""
        key = _key(host, port)
        self._unsaved[key] = credential
        # Read again: relay-client and the player write the same file.
        saved = {**self._read(), key: credential}
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # mkstemp creates the file for its owner only.
        descriptor, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".credentials-")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                json.dump(saved, file)
            os.replace(temporary, self.path)
        except BaseException:
            os.unlink(temporary)
            raise
        del self._unsaved[key]

    def _read(self) -> dict:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError:
            log.warning("%s is damaged", self.path)
            return {}
        return saved if isinstance(saved, dict) else {}


def _key(host: str, port: int) -> str:
    return f"{host.strip('[]').lower()}:{port}"
