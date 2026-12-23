"""relay-server --listen: the addresses both ports are opened on."""
import asyncio
import sys

import pytest

from ports import free_port_pair
from relay_server.server import RelayServer, build_arg_parser


async def _reachable(address: str, port: int) -> bool:
    try:
        _reader, writer = await asyncio.open_connection(address, port)
    except OSError:
        return False
    writer.close()
    return True


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("listen,reachable", [
    ((), {"127.0.0.1", "127.0.0.2", "127.0.0.3"}),
    (("127.0.0.2",), {"127.0.0.2"}),
    (("127.0.0.1", "127.0.0.3", "127.0.0.1"), {"127.0.0.1", "127.0.0.3"}),
], ids=["default", "one", "several-and-one-twice"])
def test_both_ports_answer_only_where_the_server_listens(listen, reachable, tmp_path):
    async def scenario():
        server = RelayServer(str(tmp_path), free_port_pair(), listen=listen)
        await server.start()
        try:
            for port in (server.port, server.media_port):
                found = {address for address in ("127.0.0.1", "127.0.0.2", "127.0.0.3")
                         if await _reachable(address, port)}
                assert found == reachable, port
        finally:
            await server.stop()

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("listen", [
    pytest.param(("0.0.0.0", "127.0.0.1"), id="overlapping", marks=pytest.mark.skipif(
        sys.platform == "win32", reason="Windows allows both")),
    pytest.param(("127.0.0.1", "127.0.0.2"), id="missing-media-socket"),
])
def test_a_server_that_cannot_listen_everywhere_listens_nowhere(listen, tmp_path, monkeypatch):
    start_server = asyncio.start_server
    if "127.0.0.2" in listen:  # as if that address came up just after this
        monkeypatch.setattr(asyncio, "start_server", lambda *args, host, **kwargs: (
            start_server(*args, host="127.0.0.1", **kwargs)))

    async def scenario():
        server = RelayServer(str(tmp_path), free_port_pair(), listen=listen)
        with pytest.raises(OSError):
            await server.start()
        for port in (server.port, server.media_port):
            assert not await _reachable("127.0.0.1", port), port

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_listen_takes_addresses_only():
    parser = build_arg_parser()
    assert parser.parse_args([]).listen is None
    assert parser.parse_args(["--listen", "127.0.0.1", "--listen", "[::1]"]).listen == ["127.0.0.1", "::1"]
    # Not a mistake that opens every interface: asyncio takes "" for that.
    for value in ("", " ", "127.0.0", "my-server", "[::", "0.0.0.0]"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--listen", value])
