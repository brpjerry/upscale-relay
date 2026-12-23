"""A TCP relay in front of a server's media port, to lose its connections."""
import asyncio

from relay_protocol import (
    DIR_UPLINK, HANDSHAKE_LEN, encode_packet, parse_handshake, read_packet,
)


class MediaProxy:
    """Pass media connections on to ``port`` until told otherwise."""

    def __init__(self, port: int):
        self._target = port
        self._pairs: list[tuple[str, asyncio.StreamWriter, asyncio.StreamWriter]] = []
        self._flowing = asyncio.Event()  # of the connections made from now on
        self._flowing.set()
        self._listener: asyncio.Server | None = None
        self.port = 0
        self.accepted = 0
        # How many of the next ones are accepted and then reset.
        self.lost = {"uplink": 0, "downlink": 0}
        # Whether a downlink that is lost or frozen from the start still brings
        # its first packet.
        self.first_packet = False
        self.downlink_delay_s = 0.0
        self.bytes_per_s: float | None = None  # of all data still to be passed on

    async def start(self) -> None:
        self._listener = await asyncio.start_server(self._connected, "127.0.0.1", self.port)
        self.port = self._listener.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        self.cut()

    def cut(self, *directions: str) -> None:
        """Reset the "uplink", the "downlink", or (none named) every
        connection, and refuse new ones until start() is called again."""
        if self._listener is not None:
            self._listener.close()
            self._listener = None
        for direction, client, server in self._pairs[:]:
            if not directions or direction in directions:
                client.transport.abort()
                server.transport.abort()

    def freeze(self, *, later: bool = False) -> None:
        """Pass nothing on any more without closing anything, for the
        connections there are and (``later``) for new ones."""
        self._flowing.clear()
        if not later:
            self._flowing = asyncio.Event()
            self._flowing.set()

    async def _connected(self, reader, writer) -> None:
        self.accepted += 1
        handshake = await reader.readexactly(HANDSHAKE_LEN)
        direction, _token = parse_handshake(handshake)
        server_reader, server = await asyncio.open_connection("127.0.0.1", self._target)
        server.write(handshake)
        pair = ("uplink" if direction == DIR_UPLINK else "downlink", writer, server)
        self._pairs.append(pair)
        try:
            if self.lost[pair[0]]:
                self.lost[pair[0]] -= 1
                await self._begin(server_reader, writer, direction)
                await asyncio.sleep(0.1)
                raise ConnectionResetError
            if direction != DIR_UPLINK:
                await asyncio.sleep(self.downlink_delay_s)
            flowing = self._flowing if self._flowing.is_set() else None
            if flowing is None:
                await self._begin(server_reader, writer, direction)
                flowing = self._flowing
            await asyncio.gather(self._pass(reader, server, flowing),
                                 self._pass(server_reader, writer, flowing))
        except (ConnectionError, RuntimeError):
            pass
        finally:
            self._pairs.remove(pair)
            for end in (writer, server):
                end.transport.abort()

    async def _begin(self, server_reader, writer, direction) -> None:
        """Pass on the handshake's answer, and the first packet if asked to."""
        writer.write(await server_reader.readexactly(1))
        if self.first_packet and direction != DIR_UPLINK:
            writer.write(encode_packet(await read_packet(server_reader)))
        await writer.drain()

    async def _pass(self, reader, writer, flowing) -> None:
        while data := await reader.read(65536):
            await flowing.wait()
            while data:
                rate = self.bytes_per_s
                size = len(data) if rate is None else max(1, int(rate / 20))
                part, data = data[:size], data[size:]
                writer.write(part)
                await writer.drain()
                if rate is not None:
                    await asyncio.sleep(len(part) / rate)
        raise ConnectionResetError
