"""A TCP relay in front of a server's media port, to lose its connections."""
import asyncio

from relay_protocol import DIR_UPLINK, HANDSHAKE_LEN, parse_handshake


class MediaProxy:
    """Pass media connections on to ``port`` until told otherwise."""

    def __init__(self, port: int):
        self._target = port
        self._pairs: list[tuple[str, asyncio.StreamWriter, asyncio.StreamWriter]] = []
        self._listener: asyncio.Server | None = None
        self.port = 0
        self.accepted = 0
        self.lost_uplinks = 0  # of the next ones, accepted and then reset
        self.downlink_delay_s = 0.0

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

    async def _connected(self, reader, writer) -> None:
        self.accepted += 1
        handshake = await reader.readexactly(HANDSHAKE_LEN)
        direction, _token = parse_handshake(handshake)
        server_reader, server = await asyncio.open_connection("127.0.0.1", self._target)
        server.write(handshake)
        pair = ("uplink" if direction == DIR_UPLINK else "downlink", writer, server)
        self._pairs.append(pair)
        try:
            if self.lost_uplinks and direction == DIR_UPLINK:
                self.lost_uplinks -= 1
                writer.write(await server_reader.readexactly(1))
                await writer.drain()
                await asyncio.sleep(0.1)
                raise ConnectionResetError
            if direction != DIR_UPLINK:
                await asyncio.sleep(self.downlink_delay_s)
            await asyncio.gather(self._pass(reader, server), self._pass(server_reader, writer))
        except (ConnectionError, RuntimeError):
            pass
        finally:
            self._pairs.remove(pair)
            for end in (writer, server):
                end.transport.abort()

    @staticmethod
    async def _pass(reader, writer) -> None:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        raise ConnectionResetError
