"""A session's media connections are replaced after they were lost.

docs/PROTOCOL.md §1.3: a session opened for a resume takes new media
connections for the ones that died, and goes on in a new epoch that the
client's next seek starts.
"""
import asyncio

import pytest

import relay_server.session as session_module
from ports import free_port_pair
from relay_client_core import RelayClient, SessionConfig
from relay_protocol import DIR_DOWNLINK, DIR_UPLINK, build_handshake, read_packet
from relay_server.server import RelayServer
from test_streaming import demux_downlink_pts
from upscale_cli.sample import make_sample


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "a.mkv"
    make_sample(str(path), frames=1200, width=64, height=64, fps=10)
    return path


def _run(scenario, limit: float = 40):
    async def bounded():
        async with asyncio.timeout(limit):
            await scenario()
    asyncio.run(bounded())


async def _until(predicate, interval: float = 0.02):
    while not predicate():
        await asyncio.sleep(interval)


class Playing:
    """A server that plays ``source`` to a client: uploaded, or from its library."""

    def __init__(self, source, kind: str, **config):
        self.source, self.kind, self.config = source, kind, config
        self.writers = []  # a StreamWriter nobody holds closes its socket

    async def __aenter__(self):
        self.server = RelayServer("models", free_port_pair(), library_root=str(self.source.parent))
        await self.server.start()
        self.client = RelayClient("127.0.0.1", self.server.port)
        await self.client.connect()
        library = self.kind == "server_file"
        self.info = await self.client.open_session(SessionConfig(
            path=self.source.name if library else str(self.source), source=self.kind,
            model="passthrough", quality_tier="lossless-ffv1", display_w=64, display_h=64,
            **self.config))
        self.session = self.server.sessions[self.info.session_id]
        await self.client.attach_media()
        await self.client.start_uplink()
        await self.client.play()
        assert await self.client.downlink_queue().get() is not None
        return self

    async def __aexit__(self, *_exc):
        try:
            await self.client.close()
        finally:
            for writer in self.writers:
                writer.close()
            await self.server.stop()
            await asyncio.gather(
                *(writer.wait_closed() for writer in self.writers), return_exceptions=True)

    def lose_downlink(self):
        self.session.down_q._maxsize = 1  # no room: the next chunk already waits
        self.session._media_connections[DIR_DOWNLINK][0].transport.abort()

    async def attach(self, direction):
        """A media connection of this test's own: (reader, writer, reply)."""
        reader, writer = await asyncio.open_connection("127.0.0.1", self.info.media_port)
        writer.write(build_handshake(
            direction, self.info.uplink_token if direction == DIR_UPLINK else self.info.downlink_token))
        await writer.drain()
        self.writers.append(writer)
        return reader, writer, await asyncio.wait_for(reader.readexactly(1), 5)

    async def attach_all(self):
        """Replace every connection the session uses; returns the downlink's reader."""
        if self.info.uplink_token is not None:
            _reader, writer, reply = await self.attach(DIR_UPLINK)
            assert reply == b"\x00"
            self.writers.append(self.client._uplink_writer)
            self.client._uplink_writer = writer
        reader, _writer, reply = await self.attach(DIR_DOWNLINK)
        assert reply == b"\x00"
        return reader


async def _epoch_pts(reader, seconds: float) -> tuple[list, list[int]]:
    """Packets from the start of an epoch, and the PTS in the first ``seconds`` of it."""
    packets = []
    while not packets or packets[-1].pts < packets[0].pts + seconds * 1000:
        packets.append(await read_packet(reader))
    return packets, demux_downlink_pts(packets)


# Bugs caught: 1, False positives: 1
@pytest.mark.parametrize("kind", ["uplink", "server_file"])
@pytest.mark.parametrize("noticed", [True, False], ids=["noticed", "half-open"])
def test_replaced_connections_go_on_at_the_position_of_the_next_seek(source, kind, noticed):
    async def scenario():
        async with Playing(source, kind) as playing:
            client, session = playing.client, playing.session
            assert client.capabilities["media_reattach"] is True
            if noticed:
                for writer, _task in list(session._media_connections.values()):
                    writer.transport.abort()
                # An uplink that waits for room in the pipeline, full now that
                # nothing leaves it, cannot notice.
                await _until(lambda: DIR_DOWNLINK not in session._media_connections)
            old = [task for _writer, task in session._media_connections.values()]
            reader = await playing.attach_all()
            # Nothing arrives of the interrupted epoch, whose stream this
            # connection cannot continue.
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(read_packet(reader), 0.5)
            await client.seek(target_pts=60_000)
            packets, pts = await _epoch_pts(reader, 2)
            assert packets[0].discontinuity and {packet.epoch for packet in packets} == {1}
            assert pts[:10] == list(range(60_000, 61_000, 100)) and len(pts) == len(set(pts))
            assert playing.server.sessions[playing.info.session_id] is session
            assert session.downlink_attached and len(session._media_connections) == (
                2 if kind == "uplink" else 1)
            await _until(lambda: all(task.done() for task in old))  # the replaced ones are gone
            await client.teardown()  # acknowledged: raises nothing
            assert not playing.server.sessions

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_seek_sent_before_the_replacement_does_not_start_its_stream(source):
    # The client moved the position while its downlink was gone: that epoch
    # may have begun on the dead connection.
    async def scenario():
        async with Playing(source, "server_file") as playing:
            await playing.client.seek(target_pts=30_000)
            given_up = await playing.attach_all()  # replaced in turn
            reader = await playing.attach_all()
            assert await given_up.read() == b""
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(read_packet(reader), 0.5)
            await playing.client.seek(target_pts=40_000)
            packets, pts = await _epoch_pts(reader, 1)
            assert packets[0].discontinuity and packets[0].epoch == 2 and pts[0] == 40_000

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_replacement_uplink_brings_nothing_of_the_interrupted_epoch(source, monkeypatch):
    # Beside the old connection's last packet, still on its way into the
    # pipeline, it would arrive out of order and end the session.
    async def scenario():
        async with Playing(source, "uplink") as playing:
            fed = []
            monkeypatch.setattr(playing.session.pipeline, "feed", lambda pkt: fed.append(pkt.epoch))
            await playing.attach_all()
            fed.clear()
            await playing.client.start_uplink(from_pts=0)  # epoch 0 once more
            await playing.client._uplink_task
            assert playing.client.source_error is None and fed == []
            await playing.client.seek(target_pts=30_000)
            await _until(lambda: fed)
            assert set(fed) == {1}

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_only_a_session_opened_for_a_resume_replaces_a_live_connection(source):
    async def scenario():
        async with Playing(source, "server_file", resume=False) as playing:
            reader, _writer, reply = await playing.attach(DIR_DOWNLINK)
            assert reply == b"\x01" and await reader.read(1) == b""
            assert await playing.client.downlink_queue().get() is not None  # undisturbed

    _run(scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("resume", [True, False], ids=["resumable", "not-resumable"])
def test_a_session_waits_for_its_replacement_only_when_one_can_come(source, monkeypatch, resume):
    monkeypatch.setattr(session_module, "DOWNLINK_STALL_S", 0.5)
    monkeypatch.setattr(session_module, "REATTACH_WINDOW_S", 2.5)

    async def scenario():
        async with Playing(source, "server_file", resume=resume) as playing:
            session, client = playing.session, playing.client
            playing.lose_downlink()
            now = asyncio.get_running_loop().time
            if resume:
                # As long as the player has video left, the session is not at
                # risk. (The client reports buffered_ms twice a second.)
                started = now()
                while now() - started < 4:
                    client.buffered_ms = 2000
                    await asyncio.sleep(0.1)
                assert not session.closing.is_set()
            client.buffered_ms = 0
            started = now()
            await asyncio.wait_for(session.closing.wait(), 10)
            waited = now() - started
            assert (waited > 2.0) is resume

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_taken_over_session_waits_the_whole_time_again(source, monkeypatch):
    monkeypatch.setattr(session_module, "REATTACH_WINDOW_S", 2.5)

    async def scenario():
        async with Playing(source, "server_file") as playing:
            session, playing.client.buffered_ms = playing.session, 0
            playing.lose_downlink()
            await asyncio.sleep(2)
            session.attach(session.ws)  # before the server noticed that the old one is dead
            started = asyncio.get_running_loop().time()
            await asyncio.wait_for(session.closing.wait(), 10)
            assert asyncio.get_running_loop().time() - started > 2.0

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_paused_player_keeps_its_session_only_while_it_reports(source, monkeypatch):
    monkeypatch.setattr(session_module, "REATTACH_WINDOW_S", 1.0)
    monkeypatch.setattr(session_module, "_DETACH_WAIT_S", 1.0)

    async def scenario():
        async with Playing(source, "server_file") as playing:
            client, session = playing.client, playing.session
            client.buffered_ms = 2000
            await client.pause()
            playing.lose_downlink()
            await asyncio.sleep(4)
            assert not session.closing.is_set()
            client._report_task.cancel()  # its control connection stays alive
            await asyncio.wait_for(session.closing.wait(), 10)

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_session_about_to_close_accepts_no_replacement(source):
    async def scenario():
        async with Playing(source, "server_file") as playing:
            playing.session.mark_closing()
            _reader, _writer, reply = await playing.attach(DIR_DOWNLINK)
            assert reply == b"\x01"

    _run(scenario)
