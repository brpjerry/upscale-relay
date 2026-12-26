"""Reusable client-side building blocks: demux/uplink, control channel,
downlink receive. The mock CLI (phase 2) and the desktop GUI (phase 3) are
thin shells over this package."""

from .client import (  # noqa: F401
    DisplayTarget,
    RelayClient,
    ServerError,
    SessionConfig,
    TeardownNotConfirmedError,
    settings_fields,
)
from .demux import VideoTrack  # noqa: F401
from .pairing import CredentialStore, PairingError, pair  # noqa: F401
