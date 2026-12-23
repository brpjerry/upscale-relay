"""A session's media connections are replaced after they were lost.

docs/PROTOCOL.md §1.3: a session opened for a resume takes new media
connections for the ones that died, and goes on in a new epoch that the
client's next seek starts.
"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import relay_client_core.client as client_module
import relay_server.session as session_module
from media_proxy import MediaProxy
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
        self.events = []  # what the client told its consumer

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
        self.proxy = MediaProxy(self.info.media_port)
        await self.proxy.start()
        self.info.media_port = self.proxy.port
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
            await self.proxy.stop()
            await self.server.stop()
            await asyncio.gather(
                *(writer.wait_closed() for writer in self.writers), return_exceptions=True)

    def lose_downlink(self):
        self.session.down_q._maxsize = 1  # no room: the next chunk already waits
        self.session._media_connections[DIR_DOWNLINK][0].transport.abort()

    def recover_at(self, target_pts: int) -> None:
        """Go on at ``target_pts`` once lost connections are replaced, as a
        player goes on at its position."""
        def seek():
            self.events.append("reattached")
            self.seek = asyncio.ensure_future(self.client.seek(target_pts))
        self.client.on_media_lost = lambda: self.events.append("lost")
        self.client.on_media_reattached = seek

    async def received_epoch(self, epoch: int, seconds: float) -> list[int]:
        """The PTS of the first ``seconds`` of ``epoch``, from the client's queue."""
        packets = []
        while not packets or packets[-1].pts < packets[0].pts + seconds * 1000:
            packet = await self.client.downlink_queue().get()
            assert packet is not None, self.client.source_error
            if packet.epoch == epoch:
                packets.append(packet)
        assert packets[0].discontinuity
        return demux_downlink_pts(packets)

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


# -- the client ---------------------------------------------------------------

@pytest.fixture
def quick_retries(monkeypatch):
    monkeypatch.setattr(client_module, "RESUME_RETRY_DELAYS_S", (0.1, 0.2))
    monkeypatch.setattr(client_module, "RESUME_RETRY_MAX_S", 0.3)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("kind,lost", [
    ("uplink", ["uplink"]), ("uplink", ["downlink"]), ("uplink", []), ("server_file", []),
], ids=["upload", "download", "both", "library-download"])
def test_a_client_goes_on_after_its_media_was_cut_for_a_while(source, quick_retries, kind, lost):
    async def scenario():
        async with Playing(source, kind) as playing:
            client = playing.client
            playing.recover_at(70_000)
            playing.proxy.cut(*lost)
            await _until(lambda: client.reattaching)
            await asyncio.sleep(1.5)
            assert client.reattaching and playing.events == ["lost"]
            await playing.proxy.start()
            pts = await playing.received_epoch(1, 2)
            assert pts[0] == 70_000 and pts == sorted(set(pts))
            assert playing.events == ["lost", "reattached"] and not client.reattaching
            assert client.connected and client.source_error is None
            # As usable as before: the next seek is an ordinary one.
            await client.seek(target_pts=20_000)
            assert (await playing.received_epoch(2, 1))[0] == 20_000
            await client.teardown()
            assert not playing.server.sessions

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_client_replaces_its_media_after_resuming_a_lost_control_connection(source, quick_retries):
    async def scenario():
        async with Playing(source, "uplink") as playing:
            client = playing.client
            playing.recover_at(70_000)
            resumed = asyncio.Event()
            client.on_reconnected = resumed.set
            playing.proxy.cut()
            client._ws._conn.transport.abort()
            await resumed.wait()
            await playing.proxy.start()
            assert (await playing.received_epoch(1, 1))[0] == 70_000
            assert client.connected and playing.events == ["lost", "reattached"]

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_client_gives_up_when_the_media_stays_away(source, quick_retries, monkeypatch):
    monkeypatch.setattr(client_module, "MEDIA_REATTACH_S", 1.0)

    async def scenario():
        async with Playing(source, "server_file") as playing:
            client = playing.client
            playing.recover_at(0)
            playing.proxy.cut()
            while await client.downlink_queue().get() is not None:
                pass
            assert "could not be restored" in client.source_error
            assert playing.events == ["lost"] and not client.reattaching
            await client.teardown()  # the control connection still answers

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_the_time_for_replacements_starts_again_with_a_resumed_control_connection(
        source, quick_retries, monkeypatch):
    monkeypatch.setattr(client_module, "MEDIA_REATTACH_S", 2.0)

    async def scenario():
        async with Playing(source, "server_file") as playing:
            client, resumed = playing.client, asyncio.Event()
            playing.recover_at(70_000)
            client.on_reconnected = resumed.set
            playing.proxy.cut()
            await _until(lambda: client.reattaching)
            await asyncio.sleep(1.5)
            client._ws._conn.transport.abort()
            await resumed.wait()
            await asyncio.sleep(1)
            await playing.proxy.start()
            assert (await playing.received_epoch(1, 1))[0] == 70_000
            assert playing.events == ["lost", "reattached"]

    _run(scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("first_packet", [False, True], ids=["nothing", "first-packet"])
def test_replacements_lost_before_they_bring_video_are_not_made_for_ever(
        source, quick_retries, monkeypatch, first_packet):
    monkeypatch.setattr(client_module, "MEDIA_REATTACH_S", 2.0)

    async def scenario():
        async with Playing(source, "server_file") as playing:
            client, proxy = playing.client, playing.proxy
            playing.recover_at(0)
            proxy.bytes_per_s = 10_000  # the whole video must not arrive meanwhile
            proxy.first_packet = first_packet
            # Two of them: the third brings video.
            proxy.cut()
            proxy.lost["downlink"] = 2
            await proxy.start()
            assert (await playing.received_epoch(3, 1))[0] == 0
            assert playing.events == ["lost", "reattached"] * 3
            # All of them. Two seconds from here, not from the first loss.
            await asyncio.sleep(1)
            proxy.cut()
            proxy.accepted, proxy.lost["downlink"] = 0, 1000
            started = asyncio.get_running_loop().time()
            await proxy.start()
            await _drain(client.downlink_queue(), [])  # returns: the stream was ended
            assert 1.5 < asyncio.get_running_loop().time() - started < 6
            assert "could not be restored" in client.source_error
            assert proxy.accepted < 12
            await client.teardown()

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_replacement_that_lasted_is_not_held_against_the_next_one(source, quick_retries, monkeypatch):
    # The server may have nothing to send for as long as the viewer pauses.
    monkeypatch.setattr(client_module, "MEDIA_REATTACH_S", 1.0)
    monkeypatch.setattr(client_module, "MEDIA_SILENCE_S", 1.5)

    async def scenario():
        async with Playing(source, "server_file") as playing:
            proxy = playing.proxy
            playing.recover_at(70_000)
            proxy.cut()
            proxy.freeze(later=True)
            await proxy.start()
            await _until(lambda: "reattached" in playing.events)
            await asyncio.sleep(2)
            proxy.cut()
            proxy.freeze()  # not the ones from now on
            await proxy.start()
            assert (await playing.received_epoch(2, 1))[0] == 70_000

    _run(scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("reason", ["old-server", "session-over"])
def test_a_client_ends_playback_when_nothing_can_be_replaced(source, quick_retries, reason):
    async def scenario():
        async with Playing(source, "server_file") as playing:
            client = playing.client
            playing.recover_at(0)
            started = asyncio.get_running_loop().time()
            if reason == "old-server":
                client.capabilities.pop("media_reattach")
                playing.proxy.cut()
            else:
                await playing.session.close()
            while await client.downlink_queue().get() is not None:
                pass
            assert asyncio.get_running_loop().time() - started < 5
            assert "reattached" not in playing.events
            if reason == "old-server":
                assert playing.events == [] and client.source_error is None  # as before

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_an_upload_lost_while_the_download_is_replaced_is_tried_again(source, quick_retries):
    async def scenario():
        async with Playing(source, "uplink") as playing:
            playing.recover_at(70_000)
            playing.proxy.cut()
            playing.proxy.lost["uplink"], playing.proxy.downlink_delay_s = 1, 0.4
            await playing.proxy.start()
            assert (await playing.received_epoch(1, 1))[0] == 70_000
            assert playing.events == ["lost", "reattached"]

    _run(scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("late", ["fails", "connects"])
def test_an_attempt_given_up_on_leaves_the_next_one_alone(source, quick_retries, monkeypatch, late):
    monkeypatch.setattr(client_module, "RESUME_ATTEMPT_TIMEOUT_S", 1.0)
    connect, attempts = client_module.socket.create_connection, []
    second, recovered, over = threading.Event(), threading.Event(), threading.Event()

    def create_connection(*args, **kwargs):
        attempts.append(args)
        if len(attempts) == 1:
            (second if late == "fails" else recovered).wait(20)
            over.set()
            if late == "fails":
                raise ConnectionRefusedError
        elif late == "fails":
            second.set()
            over.wait(20)
            time.sleep(0.2)  # until the event loop has heard of it
        return connect(*args, **kwargs)

    async def scenario():
        async with Playing(source, "server_file") as playing:
            client = playing.client
            playing.recover_at(70_000)
            monkeypatch.setattr(client_module.socket, "create_connection", create_connection)
            playing.proxy.cut()
            await playing.proxy.start()
            assert (await playing.received_epoch(1, 1))[0] == 70_000
            recovered.set()
            await _until(over.is_set)
            await asyncio.sleep(0.3)
            assert len(attempts) == 2 and playing.events == ["lost", "reattached"]
            assert client._downlink_socket is not None  # close() can still end the newer one

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_seek_back_during_an_unnoticed_loss_says_that_it_waits(tmp_path, quick_retries):
    path = tmp_path / "short.mkv"
    make_sample(str(path), frames=80, width=64, height=64, fps=10)

    async def scenario():
        async with Playing(path, "server_file") as playing:
            client = playing.client
            playing.recover_at(3_000)
            while not (await client.downlink_queue().get()).eos:
                pass
            playing.proxy.cut()
            await _until(lambda: client.reattaching)
            assert playing.events == []
            await client.seek(target_pts=1_000)
            await client.seek(target_pts=2_000)
            assert playing.events == ["lost"]
            await playing.proxy.start()
            assert (await playing.received_epoch(3, 1))[0] == 3_000
            assert playing.events == ["lost", "reattached"]

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_media_lost_after_the_last_packet_leaves_playback_alone(tmp_path, quick_retries, monkeypatch):
    # The player still has the end of the video to show.
    monkeypatch.setattr(client_module, "MEDIA_REATTACH_S", 0.5)
    path = tmp_path / "short.mkv"
    make_sample(str(path), frames=80, width=64, height=64, fps=10)

    async def scenario():
        async with Playing(path, "server_file") as playing:
            client, queue = playing.client, playing.client.downlink_queue()
            playing.recover_at(3_000)
            while not (await queue.get()).eos:
                pass
            playing.proxy.cut()
            await _until(lambda: client._media_gone)
            assert playing.events == [] and client.source_error is None and queue.qsize() == 0
            # Going back needs the connection again.
            await playing.proxy.start()
            await client.seek(target_pts=1_000)
            assert (await playing.received_epoch(2, 1))[0] == 3_000
            assert playing.events == ["lost", "reattached"]

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_session_can_be_torn_down_while_its_media_is_away(source, quick_retries):
    async def scenario():
        async with Playing(source, "uplink") as playing:
            playing.recover_at(0)
            playing.proxy.cut()
            await _until(lambda: playing.client.reattaching)
            await playing.client.teardown()  # acknowledged: raises nothing
            assert not playing.server.sessions and playing.events == ["lost"]

    _run(scenario)


# -- a connection that stays open and brings nothing ----------------------------

@pytest.fixture
def short_silence(monkeypatch):
    monkeypatch.setattr(client_module, "MEDIA_SILENCE_S", 1.5)


async def _drain(queue, played: list):
    """Play what was received, and wait for more."""
    while (packet := await queue.get()) is not None:
        played.append(packet)


# Bugs caught: 0, False positives: 1
@pytest.mark.parametrize("kind", ["uplink", "server_file"])
def test_a_silent_connection_is_replaced_once_the_player_runs_dry(source, short_silence, kind):
    async def scenario():
        async with Playing(source, kind) as playing:
            client = playing.client
            playing.recover_at(70_000)
            playing.proxy.freeze()
            played = []
            drain = asyncio.create_task(_drain(client.downlink_queue(), played))
            # Still playing from the buffer, or paused by the viewer.
            await asyncio.sleep(3)
            assert playing.events == []
            client.starved = True
            # The server says that it is working on it.
            for _ in range(10):
                await playing.session.send("seek_progress", epoch=0, elapsed_s=1.0)
                await asyncio.sleep(0.3)
            assert playing.events == []
            await _until(lambda: played and played[-1].epoch == 1)
            drain.cancel()
            assert playing.events == ["lost", "reattached"]
            first = next(packet for packet in played if packet.epoch == 1)
            assert first.discontinuity and first.pts == 70_000

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_packet_that_takes_long_to_arrive_is_not_silence(source, short_silence):
    async def scenario():
        async with Playing(source, "server_file") as playing:
            client = playing.client
            playing.recover_at(70_000)

            async def next_packet():
                before, started = client._downlink_packets_total, asyncio.get_running_loop().time()
                await _until(lambda: playing.events or client._downlink_packets_total > before)
                assert playing.events == []
                return asyncio.get_running_loop().time() - started
            size = len((await client.downlink_queue().get()).payload)
            playing.proxy.bytes_per_s = size / 4  # about four seconds for each
            client.starved = True
            while await next_packet() < client_module.MEDIA_SILENCE_S + 1:
                pass  # some were on their way already

    _run(scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("first_packet", [False, True], ids=["nothing", "first-packet"])
def test_silence_on_new_connections_too_ends_playback(source, short_silence, first_packet):
    async def scenario():
        async with Playing(source, "server_file") as playing:
            client = playing.client
            playing.recover_at(70_000)
            playing.proxy.freeze(later=True)
            # Small packets can get through where large ones do not.
            playing.proxy.first_packet = first_packet
            client.starved = True
            await _drain(client.downlink_queue(), [])  # returns: the stream was ended
            assert client.source_error == "The server stopped sending video"
            assert playing.events == ["lost", "reattached"]
            await client.teardown()

    _run(scenario)


# Bugs caught: 0, False positives: 0
def test_a_slow_local_file_is_not_taken_for_a_silent_server(source, short_silence, monkeypatch):
    # Without the server's own word that it is waiting for the seek's packets.
    monkeypatch.setattr(session_module, "SEEK_PROGRESS_INITIAL_DELAY_S", 60.0)

    async def scenario():
        async with Playing(source, "uplink") as playing:
            client = playing.client
            playing.recover_at(0)
            packets = client.track.packets

            def slow(from_pts):
                iterator = packets(from_pts)

                def read():
                    time.sleep(3.5)  # a sleeping disk, a share that hangs
                    yield from iterator
                return read()
            monkeypatch.setattr(client.track, "packets", slow)
            client.starved = True
            await client.seek(target_pts=30_000)
            assert (await playing.received_epoch(1, 1))[0] == 30_000
            assert playing.events == []

    _run(scenario)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("received,complete,asleep_at,replaced_after", [
    (1000, False, None, 15.0),
    (0, False, None, 60.0),  # a session's first video
    (1000, True, None, None),  # the end of the stream arrived: nothing is missing
    (1000, False, 10.0, 25.0),  # the computer slept: the server gets its time after it
])
def test_how_long_a_connection_may_be_silent(monkeypatch, received, complete, asleep_at, replaced_after):
    async def scenario():
        client, now, replaced = RelayClient("127.0.0.1", 1), 0.0, []
        monkeypatch.setattr(client_module, "time", SimpleNamespace(monotonic=lambda: now))
        client._silence_since = client._silence_checked = 0.0
        monkeypatch.setattr(client, "_can_reattach", lambda: True)
        monkeypatch.setattr(client, "_start_reattach", lambda: replaced.append(checked))
        client.starved, client._downlink_bytes_total = True, received
        client._downlink_eos_epoch = 0 if complete else -1
        client._check_silence()
        checked = 0.0  # without the time asleep
        while checked < 90 and not replaced:
            checked += 0.5
            now += 0.5 + (3600 if checked == asleep_at else 0)
            client._check_silence()
        monkeypatch.undo()
        await client.close()
        assert replaced == ([] if replaced_after is None else [replaced_after])

    _run(scenario)
