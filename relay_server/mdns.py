"""Optional mDNS/DNS-SD advertisement of the relay control endpoint.

Android (NSD) and any zeroconf browser can find the server as
``_upscalerelay._tcp`` without typing an IP. Advertisement is best-effort:
a missing ``zeroconf`` package or an unroutable host disables it with a log
line instead of failing server startup.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
from collections.abc import Collection, Iterable

log = logging.getLogger("relay.mdns")

from relay_protocol.discovery import SERVICE_TYPE


def txt_properties(protocol_version: int, media_port: int, server_name: str) -> dict[str, str]:
    """TXT record payload advertised alongside the control port."""
    return {
        "protocol": str(protocol_version),
        "media_port": str(media_port),
        "server": server_name,
    }


def primary_ipv4() -> str | None:
    """Best-effort local IPv4 used to reach the LAN (no packets are sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # TEST-NET-1: routing lookup only
            address = probe.getsockname()[0]
        return None if address.startswith("127.") else address
    except OSError:
        return None


def _on_every_interface(listen: Collection[str]) -> bool:
    """For IPv4: a server at "::" takes IPv6 connections only."""
    return not listen or "0.0.0.0" in listen


def advertised_ipv4(listen: Collection[str]) -> list[str]:
    """The IPv4 addresses to announce for a server that listens at ``listen``
    (nothing: every interface); empty when no other computer can use one."""
    if _on_every_interface(listen):
        primary = primary_ipv4()
        return [primary] if primary is not None else []
    addresses = [ipaddress.ip_address(address) for address in listen]
    return [str(a) for a in addresses if a.version == 4 and not a.is_loopback]


class MdnsAdvertiser:
    """Registers/unregisters the service; safe to start when zeroconf is absent."""

    def __init__(self, port: int, media_port: int, server_name: str, protocol_version: int,
                 listen: Iterable[str] = ()):
        self.listen = tuple(listen)
        self.port = port
        self.media_port = media_port
        self.server_name = server_name
        self.protocol_version = protocol_version
        self._zeroconf = None
        self._info = None

    async def start(self) -> None:
        try:
            from zeroconf import InterfaceChoice, IPVersion
            from zeroconf.asyncio import AsyncServiceInfo, AsyncZeroconf
        except ImportError:
            log.info("mDNS advertisement disabled: the 'zeroconf' package is not installed")
            return
        addresses = advertised_ipv4(self.listen)
        if not addresses:
            log.info("mDNS advertisement disabled: no routable IPv4 address found")
            return
        hostname = socket.gethostname().split(".")[0] or "relay"
        info = AsyncServiceInfo(
            SERVICE_TYPE,
            f"{self.server_name} on {hostname}.{SERVICE_TYPE}",
            addresses=[socket.inet_aton(address) for address in addresses],
            port=self.port,
            properties=txt_properties(self.protocol_version, self.media_port, self.server_name),
            server=f"{hostname}.local.",
        )
        try:
            # Networks the server does not listen on do not hear of it either.
            zc = AsyncZeroconf(
                interfaces=(InterfaceChoice.All if _on_every_interface(self.listen)
                            else addresses),
                ip_version=IPVersion.V4Only)
        except OSError as error:
            log.warning("mDNS advertisement disabled: %s", error)
            return
        # Own the instance before registering: its sockets and threads exist
        # now, and a failed or cancelled registration must still close them.
        self._zeroconf = zc
        try:
            await zc.async_register_service(info)
        except OSError as error:
            log.warning("mDNS advertisement disabled: %s", error)
            await self.stop()
            return
        except BaseException:
            await self.stop()
            raise
        self._info = info
        log.info("mDNS: advertising %s at %s, port %d", SERVICE_TYPE, ", ".join(addresses), self.port)

    async def stop(self) -> None:
        zc, info = self._zeroconf, self._info
        self._zeroconf = self._info = None
        if zc is None:
            return
        try:
            if info is not None:
                await zc.async_unregister_service(info)
        except OSError:
            pass
        finally:
            try:
                await zc.async_close()
            except OSError:
                pass
