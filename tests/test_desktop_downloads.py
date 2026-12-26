"""Upscaled downloads without a window: the list, the transfer and the files."""
import asyncio
import errno
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web

import desktop_client.downloads as downloads
from desktop_client.downloads import DownloadManager
from downloads_server import DownloadsServer


class Settings(dict):
    """What the manager uses of a QSettings."""
    def value(self, key, default=None):
        return self.get(key, default)
    def setValue(self, key, value):
        self[key] = value
    def sync(self):
        pass


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A player's settings and folder, whose managers poll without waiting."""
    monkeypatch.setattr(downloads, "POLL_S", 0.01)
    monkeypatch.setattr(downloads, "QUEUED_POLL_S", 0.01)
    monkeypatch.setattr(downloads, "RETRY_DELAYS_S", (0.02,))
    settings, folder = Settings(), tmp_path / "Videos"

    def manager(credential=lambda host, port: None):
        return DownloadManager(settings, credential)

    def add(manager, server, path="Show/01.mkv", **changes):
        return manager.add(**{
            "host": server.host, "port": server.port, "server_id": "box", "path": path,
            "settings": {"model": "Auto", "display": {"w": 3840, "h": 2160}}, "folder": str(folder), **changes})[0]

    return SimpleNamespace(settings=settings, folder=folder, manager=manager, add=add)


async def until(true):
    async with asyncio.timeout(10):
        while not true():
            await asyncio.sleep(0.005)


def files(folder):
    return sorted(path.name for path in folder.iterdir()) if folder.is_dir() else []


# Bugs caught: 0, False positives: 0
def test_a_file_is_fetched_while_it_grows_and_its_beginning_again_at_the_end(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            assert server.posts == [{"model": "Auto", "display": {"w": 3840, "h": 2160},
                                     "path": "Show/01.mkv", "request_id": item.request_id}]
            job = server.job
            job.render(1000)
            await until(lambda: item.have == 1000)
            assert item.part.read_bytes() == job.file()
            assert 0 < item.progress < 1 and item.seconds_left == 60
            job.render(50_000)
            await until(lambda: item.have == 50_000)
            job.finish()
            await until(lambda: job.id in server.deleted)
            assert Path(item.file) == box.folder / "01.mkv"
            assert Path(item.file).read_bytes() == job.content
            assert files(box.folder) == ["01.mkv"]
            # Each byte once, then the rewritten ones.
            assert [(start, end) for _, start, end in server.ranges] == [
                (0, 999), (1000, 49_999), (50_000, len(job.content) - 1), (0, job.head - 1)]
            assert item.state == "done" and item.progress == 1
            await manager.close()
            assert [saved.file for saved in box.manager().items] == [item.file]
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("ended", ["while it rendered", "after the last byte", "after the rename"])
def test_a_download_goes_on_after_the_player_was_closed(box, ended):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            job = server.job
            job.render(20_000 if ended == "while it rendered" else len(job.content))
            await until(lambda: item.have == job.available)
            await manager.close()
            asked = len(server.ranges)
            if ended == "after the rename":
                (box.folder / "01.mkv").write_bytes(job.content)
                item.part.unlink()
                item.file, item.size = str(box.folder / "01.mkv"), len(job.content)
                manager._save()
            job.finish()

            manager = box.manager()
            manager.start()
            await until(lambda: job.id in server.deleted)
            [item] = manager.items
            assert item.state == "done" and Path(item.file).read_bytes() == job.content
            assert files(box.folder) == ["01.mkv"]
            assert len(server.posts) == 1
            again = [(start, end) for _, start, end in server.ranges[asked:]]
            assert again == {
                "while it rendered": [(20_000, len(job.content) - 1), (0, job.head - 1)],
                "after the last byte": [(0, job.head - 1)],
                "after the rename": [],
            }[ended]
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_job_lost_to_a_server_restart_is_asked_for_again_from_the_start(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            first = server.job
            first.render(5000)
            await until(lambda: item.have == 5000)
            server.restart()
            await until(lambda: server.jobs)
            second = server.job
            assert second.content != first.content
            assert first.body["request_id"] != second.body["request_id"]
            second.finish()
            await until(lambda: item.state == "done")
            assert Path(item.file).read_bytes() == second.content
            assert files(box.folder) == ["01.mkv"]
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_render_that_takes_the_server_down_is_not_asked_for_for_ever(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            while item.state == "active":
                server.restart()
                await asyncio.sleep(0.001)
            assert item.state == "failed" and len(server.posts) == downloads.MAX_POSTS
            manager.retry(item)
            await until(lambda: server.jobs)
            server.job.finish()
            await until(lambda: item.state == "done")
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_post_without_an_answer_does_not_start_a_second_render(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            server.lose_answers = 2
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: item.job_id)
            assert len(server.posts) == 3 and len(server.jobs) == 1
            # Asking for the same video again is not another download either.
            assert box.add(manager, server) is item
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_cancelling_ends_the_render_and_leaves_no_file(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            server.job.render(5000)
            await until(lambda: item.have == 5000)
            await manager.remove(item)
            assert manager.items == []
            await until(lambda: not server.jobs)
            assert files(box.folder) == []
            # Nor does one whose job the server never got to tell.
            server.lose_answers = 1
            item = box.add(manager, server, "Show/02.mkv")
            await until(lambda: server.jobs)
            await manager.remove(item)
            await until(lambda: not manager._items)
            assert not server.jobs
            await manager.close()
            assert box.manager()._items == {}
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_partial_file_that_cannot_be_deleted_is_not_forgotten(box, monkeypatch):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            server.job.render(5000)
            await until(lambda: item.have == 5000)
            with monkeypatch.context() as patch:
                def refuse(path, missing_ok=False):
                    raise PermissionError(errno.EACCES, "Permission denied")
                patch.setattr(Path, "unlink", refuse)
                await manager.remove(item)
                await until(lambda: item.state == "failed")
            assert "Permission denied" in item.status and manager.items == [item]
            await manager.remove(item)
            await until(lambda: not manager._items)
            assert files(box.folder) == [] and not server.jobs
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_cancel_reaches_a_server_that_was_away(box):
    async def scenario():
        server = DownloadsServer()
        async with server.running():
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: item.job_id)
        await manager.remove(item)
        assert manager.items == []
        await asyncio.sleep(0.05)
        await manager.close()
        manager = box.manager()
        assert manager.items == []
        manager.start()
        async with server.running(server.port):
            await until(lambda: not server.jobs)
            await until(lambda: not manager._items)
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_deletion_the_server_has_not_heard_of_leaves_newer_files_alone(box):
    async def away(item):
        raise downloads._Unreachable("away")

    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            tell_server, manager._delete_job = manager._delete_job, away
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            content = server.job.content
            server.job.finish()
            await until(lambda: item.state == "done")
            file = Path(item.file)
            await manager.remove(item)
            assert not file.exists()
            file.write_bytes(content)  # another one of the same name and size
            await asyncio.sleep(0.1)
            manager._delete_job = tell_server
            await until(lambda: not manager._items)
            assert file.exists() and not server.jobs
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 2, False positives: 0
def test_a_finished_file_never_replaces_another_and_stays_in_its_folder(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            box.folder.mkdir()
            (box.folder / "01.mkv").write_bytes(b"mine")
            manager = box.manager()
            items = [box.add(manager, server, path) for path in ("Show A/01.mkv", "Show B/01.mkv")]
            await until(lambda: len(server.jobs) == 2)
            contents = {job.content for job in server.jobs.values()}
            for job in server.jobs.values():
                job.finish()
            await until(lambda: all(item.state == "done" for item in items))
            assert files(box.folder) == ["01 (2).mkv", "01 (3).mkv", "01.mkv"]
            assert (box.folder / "01.mkv").read_bytes() == b"mine"
            assert {Path(item.file).read_bytes() for item in items} == contents and len(contents) == 2
            # Nor does it take the place of one that is gone but still listed.
            Path(items[0].file).unlink()
            third = box.add(manager, server, "Show C/01.mkv")
            await until(lambda: server.jobs)
            server.job.finish()
            await until(lambda: third.state == "done")
            assert third.file not in (items[0].file, items[1].file)
            await manager.close()
        for name in ("../../evil.mkv", "..\\..\\evil.mkv", "/etc/evil.mkv", "evil.exe"):
            assert downloads.safe_stem(name) == "evil"
        assert downloads.safe_stem("..") == "video"
        assert len(downloads.safe_stem("é" * 300 + ".mkv").encode()) + len("." + "0" * 64 + ".part") <= 255
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_full_disk_fails_with_a_reason_and_retry_goes_on_with_the_same_job(box, monkeypatch):
    class Full:
        def __init__(self, file):
            self.file, self.left = file, 700
        def seek(self, position):
            self.file.seek(position)
        def write(self, data):
            self.file.write(data[:self.left])
            raise OSError(errno.ENOSPC, "No space left on device")
        def close(self):
            self.file.close()

    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            with monkeypatch.context() as patch:
                patch.setattr(downloads, "open", lambda *args: Full(open(*args)), raising=False)
                item = box.add(manager, server)
                await until(lambda: server.jobs)
                server.job.finish()
                await until(lambda: item.state == "failed")
            assert "Disk full" in item.status and str(box.folder) in item.status
            assert server.jobs and item.part.stat().st_size == 700
            manager.retry(item)
            await until(lambda: item.state == "done")
            assert Path(item.file).stat().st_size == 320_000
            assert len(server.posts) == 1 and server.ranges[1][1] == 700
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_failed_render_says_why_and_retry_starts_a_new_one(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            server.job.render(5000)
            await until(lambda: item.have == 5000)
            server.lose_deletes = 1
            server.job.state, server.job.error = "failed", "the GPU is on fire"
            await until(lambda: item.state == "failed")
            assert item.status == "the GPU is on fire" and files(box.folder) == []
            assert len(server.posts) == 1  # also with the answer to its DELETE lost
            other = box.add(manager, server)
            manager.retry(item)  # which is being downloaded already
            assert item.state == "failed"
            await manager.remove(other)
            await until(lambda: not server.jobs and len(manager._items) == 1)
            posts = len(server.posts)
            manager.retry(item)
            await until(lambda: len(server.posts) == posts + 1)
            assert server.posts[0]["request_id"] != server.posts[-1]["request_id"]
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_what_the_server_can_get_over_is_waited_for_and_the_rest_fails(box):
    def refuse(status):
        return lambda: web.json_response({"error": "x", "message": f"answer {status}"}, status=status)

    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            server.answer = refuse(503)
            item = box.add(manager, server)
            await until(lambda: item.status == "answer 503")
            asked_as = item.request_id
            server.answer = refuse(429)
            await until(lambda: item.status == "answer 429")
            server.answer = refuse(401)
            await until(lambda: "pair" in item.status)
            assert item.state == "active"
            server.answer = None
            await until(lambda: item.job_id)
            assert [post["request_id"] for post in server.posts] == [asked_as]
            for status in (400, 404):
                server.answer = refuse(status)
                other = box.add(manager, server, f"Show/{status}.mkv")
                await until(lambda: other.state == "failed")
                assert other.status == f"answer {status}"
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_cut_transfer_goes_on_where_it_ended_without_a_word(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            job, notes = server.job, set()
            manager._changed = lambda: notes.add(item.live.note)
            server.cut_after = 3000
            job.render(50_000)
            await until(lambda: item.have == 50_000)
            assert [start for _, start, _ in server.ranges] == [0, 3000]
            # Also the second fetch of the beginning, the last step.
            await until(lambda: item.live.call is None)
            job.render(len(job.content))
            await until(lambda: item.have == len(job.content) and item.live.call is None)
            server.cut_after = 10
            job.finish()
            await until(lambda: item.state == "done")
            assert server.ranges[-2:] == [(job.id, 0, job.head - 1), (job.id, 10, job.head - 1)]
            assert Path(item.file).read_bytes() == job.content
            assert notes == {""} and item.posts == 1
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_large_beginning_shows_how_far_it_is_and_can_be_cancelled(box):
    """A film's fonts are in it: 74 MB, seen with a real one."""
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            job = server.job
            job.content, job.head = job.content * 20, 5_000_000
            job.render(len(job.content))
            await until(lambda: item.have == len(job.content) and item.live.call is None)
            server.hold_after = 3_000_000
            job.finish()
            await until(lambda: item.status == "Finishing · 2 of 5 MB")  # it counts whole MiB
            assert item.state == "active" and item.have == len(job.content)
            await manager.remove(item)
            await until(lambda: not server.jobs)
            assert files(box.folder) == []
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_the_servers_message_shows_in_every_state_and_stays_on_the_finished_one(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            job = server.job
            job.message = "building the engine"
            await until(lambda: item.status == "building the engine")
            job.message = "waiting for disk space"
            job.render(5000)
            await until(lambda: item.have == 5000 and "waiting for disk space" in item.status)
            job.message = "One subtitle track was left out"
            job.finish()
            await until(lambda: item.state == "done")
            await manager.close()
            [item] = box.manager().items
            assert "One subtitle track was left out" in item.status
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_an_answer_that_ends_in_the_middle_costs_nothing(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            server.job.render(50_000)
            await until(lambda: item.have == 50_000)
            server.garble = 2
            await until(lambda: not server.garble)
            server.job.finish()
            await until(lambda: item.state == "done")
            assert [start for _, start, _ in server.ranges] == [0, 50_000, 0]
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_server_may_send_less_than_it_was_asked_for(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            server.at_most = 0  # 416: nothing there yet
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            content = server.job.content
            server.job.render(100_000)
            await until(lambda: len(server.ranges) > 2)
            server.at_most = 60_000
            server.job.finish()
            await until(lambda: item.state == "done")
            assert Path(item.file).read_bytes() == content
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_the_transfer_shows_as_soon_as_the_server_is_back(box):
    async def scenario():
        async with DownloadsServer().running() as server:
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: server.jobs)
            server.answer = lambda: web.Response(status=503)
            await until(lambda: item.live.note)
            server.hold_after, server.answer = 1000, None
            server.job.render(50_000)
            await until(lambda: server.ranges)
            assert item.status.startswith("Upscaling")
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_the_credential_goes_only_to_the_server_it_is_for(box):
    async def scenario():
        async with DownloadsServer().running() as server, DownloadsServer().running() as other:
            def credential(host, port):
                return "secret" if (host, port) == (server.host, server.port) else None
            manager = box.manager(credential)
            item = box.add(manager, server)
            await until(lambda: item.job_id)
            assert set(server.authorization) == {"Bearer secret"}
            box.add(manager, other, "Show/02.mkv", server_id="other")
            await until(lambda: other.jobs)
            assert set(other.authorization) == {None}
            await manager.close()
            # Nor does it follow a redirect to another one.
            seen = other.requests
            server.answer = lambda: web.Response(
                status=307, headers={"Location": f"http://{other.host}:{other.port}/downloads"})
            manager = box.manager(credential)
            redirected = box.add(manager, server, "Show/03.mkv")
            await until(lambda: redirected.state == "failed")
            assert other.requests == seen
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_downloads_follow_a_server_to_its_new_address(box):
    async def scenario():
        server = DownloadsServer()
        async with server.running():
            manager = box.manager()
            item = box.add(manager, server)
            await until(lambda: item.job_id)
        async with server.running():  # another port
            manager.server_seen(server.host, server.port, "someone else")
            await asyncio.sleep(0.05)
            assert item.port != server.port
            manager.server_seen(server.host, server.port, "box")
            server.job.finish()
            await until(lambda: item.state == "done")
            await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_the_next_video_is_the_next_unwatched_one_of_the_same_folder(box):
    async def scenario():
        manager = box.manager()
        def done(path, server_id="box"):
            item, _ = manager.add(host="h", port=1, server_id=server_id, path=path, settings={}, folder=str(box.folder))
            item.state = "done"
            return item
        third, first, second, _other, _elsewhere = (
            done("Show/03.mkv"), done("Show/01.mkv"), done("Show/02.mkv"), done("Other/02.mkv"),
            done("Show/02.mkv", "box-2"))
        assert manager.next_after(first, lambda key: False) is second
        assert manager.next_after(first, lambda key: key == second.history_key) is third
        second.live.missing = True
        assert manager.next_after(first, lambda key: False) is third
        assert manager.next_after(third, lambda key: False) is None
        await manager.close()
    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_a_damaged_list_loses_only_what_is_damaged(box):
    async def scenario():
        manager = box.manager()
        item, _ = manager.add(host="h", port=1, server_id=None, path="a.mkv", settings={}, folder="/x")
        await manager.close()
        good = box.settings["downloads/v1"]
        box.settings["downloads/v1"] = good.replace('"items": [', '"items": [7, {"id": 3}, {"id": "x"}, ')
        assert [kept.id for kept in box.manager().items] == [item.id]
        for broken in ("", "{", "[]", '{"version": 2, "items": []}', '{"version": 1, "items": 3}'):
            box.settings["downloads/v1"] = broken
            assert box.manager().items == []
    asyncio.run(scenario())
