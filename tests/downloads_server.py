"""A server that only knows /downloads, whose renders go as the test says."""
import asyncio
import hashlib
import re
from contextlib import asynccontextmanager

from aiohttp import web


class Job:
    """``content`` is the finished file. Until it is ready its first ``head``
    bytes read as zeros, as a muxer leaves them until the end."""

    def __init__(self, id_, body, content, head):
        self.id, self.body, self.content, self.head = id_, body, content, head
        self.state, self.available, self.error, self.message = "queued", 0, None, None

    def render(self, available):
        self.state, self.available = "rendering", available

    def finish(self):
        self.state, self.available = "ready", len(self.content)

    def file(self):
        ready = self.state == "ready"
        return (self.content if ready else bytes(self.head) + self.content[self.head:])[:self.available]

    def wire(self):
        ready = self.state == "ready"
        return {
            "id": self.id, "path": self.body["path"], "state": self.state, "error": self.error,
            "file_name": self.body["path"].rpartition("/")[2].rpartition(".")[0] + ".mkv",
            "progress": self.available / len(self.content) if self.state == "rendering" else None,
            "eta_s": 60.0 if self.state == "rendering" else None, "message": self.message,
            "available": self.available, "size": len(self.content) if ready else None,
            "head_size": self.head if ready else None, "width": 3840, "height": 2160,
        }


class DownloadsServer:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.posts: list[dict] = []
        self.ranges: list[tuple[str, int, int]] = []
        self.deleted: list[str] = []
        self.authorization: list[str | None] = []
        self.requests = 0
        self.lose_answers = 0  # to this many POSTs
        self.answer = None  # instead of doing anything
        self.cut_after = None  # bytes of the next transfer, before the connection goes
        self.hold_after = None  # bytes of the next transfer, which then stands still
        self.at_most = None  # bytes in one answer, which is then a shorter range
        self.lose_deletes = 0  # answers to DELETE
        self.garble = 0  # answers about a job that end in the middle
        self.host, self.port = "127.0.0.1", 0

    @property
    def job(self) -> Job:
        """The newest."""
        return list(self.jobs.values())[-1]

    def restart(self):
        self.jobs.clear()

    async def _handle(self, request):
        self.requests += 1
        self.authorization.append(request.headers.get("Authorization"))
        if self.answer is not None:
            return self.answer()
        if request.method == "POST":
            body = await request.json()
            self.posts.append(body)
            job = next((job for job in self.jobs.values()
                        if job.body["request_id"] == body["request_id"]), None)
            status = 200
            if job is None:
                status, number = 201, len(self.posts)
                seed = hashlib.sha256(f"{number} {body['path']}".encode()).digest()
                job = Job(f"{number:032x}", body, seed * 10_000, head=100)
                self.jobs[job.id] = job
            if self.lose_answers:
                self.lose_answers -= 1
                request.transport.close()
            return web.json_response(job.wire(), status=status)
        id_ = request.match_info["id"]
        if request.method == "DELETE":
            self.deleted.append(id_)
            self.jobs.pop(id_, None)
            if self.lose_deletes:
                self.lose_deletes -= 1
                request.transport.close()
            return web.Response(status=204)
        job = self.jobs.get(id_)
        if job is None:
            return web.json_response({"error": "unknown_download", "message": "no such job"}, status=404)
        if not request.path.endswith("/file"):
            if self.garble:
                self.garble -= 1
                return web.Response(body=b'{"id": "', content_type="application/json")
            return web.json_response(job.wire())
        start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers["Range"]).groups())
        self.ranges.append((id_, start, end))
        data = job.file()[start:end + 1][:self.at_most]
        if not data:
            return web.Response(status=416)
        size = len(job.content) if job.state == "ready" else "*"
        if self.cut_after is not None or self.hold_after is not None:
            count, hold = (self.cut_after, False) if self.cut_after is not None else (self.hold_after, True)
            self.cut_after = self.hold_after = None
            response = web.StreamResponse(status=206, headers={
                "Content-Range": f"bytes {start}-{start + len(data) - 1}/{size}", "Content-Length": str(len(data))})
            await response.prepare(request)
            await response.write(data[:count])
            while hold and request.transport is not None and not request.transport.is_closing():
                await asyncio.sleep(0.01)
            if request.transport is not None:
                request.transport.close()
            return response
        return web.Response(status=206, body=data, headers={
            "Content-Range": f"bytes {start}-{start + len(data) - 1}/{size}"})

    @asynccontextmanager
    async def running(self, port=0):
        app = web.Application()
        app.router.add_route("*", "/downloads", self._handle)
        app.router.add_route("*", "/downloads/{id}", self._handle)
        app.router.add_route("*", "/downloads/{id}/file", self._handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, self.host, port)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        try:
            yield self
        finally:
            await runner.cleanup()
