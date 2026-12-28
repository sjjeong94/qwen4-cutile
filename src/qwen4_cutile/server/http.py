"""Minimal asyncio HTTP/1.1 server: keep-alive, JSON bodies, Server-Sent Events."""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

log = logging.getLogger("serve.http")

MAX_BODY = 64 * 2**20
REASONS = {200: "OK", 204: "No Content", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed",
           413: "Payload Too Large", 429: "Too Many Requests", 500: "Internal Server Error",
           503: "Service Unavailable"}


class HTTPError(Exception):
    def __init__(self, status: int, message: str, type_: str = "invalid_request_error", code=None):
        super().__init__(message)
        self.status, self.message, self.type, self.code = status, message, type_, code

    def body(self):
        return {"error": {"message": self.message, "type": self.type, "param": None, "code": self.code}}


@dataclass
class HTTPRequest:
    method: str
    path: str
    query: str
    headers: dict[str, str]
    body: bytes

    def json(self):
        if not self.body:
            raise HTTPError(400, "request body is empty")
        try:
            return json.loads(self.body)
        except json.JSONDecodeError as e:
            raise HTTPError(400, f"invalid JSON body: {e}") from None


@dataclass
class Response:
    status: int = 200
    body: bytes = b""
    content_type: str = "application/json"
    headers: dict = field(default_factory=dict)

    @classmethod
    def json(cls, obj, status=200):
        return cls(status, json.dumps(obj, ensure_ascii=False).encode())


class SSEStream:
    """Returned by a handler to stream `text/event-stream`; handler code calls send()."""

    def __init__(self, producer: Callable[["SSEStream"], Awaitable[None]], on_disconnect=None):
        self.producer = producer
        self.on_disconnect = on_disconnect
        self.writer: asyncio.StreamWriter | None = None

    async def send(self, data):
        payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
        self.writer.write(f"data: {payload}\n\n".encode())
        await self.writer.drain()


Handler = Callable[[HTTPRequest], Awaitable[Response | SSEStream]]

CORS = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS"}


class Reader(asyncio.StreamReader):
    """Knows at once when the client ends the connection, also while nobody reads. What the client has sent before stays."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ended = asyncio.Event()

    def feed_eof(self):
        super().feed_eof()
        self.ended.set()

    def set_exception(self, exc):
        super().set_exception(exc)
        self.ended.set()


class HTTPServer:
    def __init__(self, routes: dict[tuple[str, str], Handler]):
        self.routes = routes
        self.writers: set[asyncio.StreamWriter] = set()      # of the open connections

    async def serve(self, host: str, port: int):
        """Serve until cancelled (Ctrl+C), then cut off the open connections, also those with a request in progress.
        asyncio's own Server.serve_forever would wait for the clients to close them, and many keep idle ones."""
        loop = asyncio.get_running_loop()
        server = await loop.create_server(lambda: asyncio.StreamReaderProtocol(
            Reader(limit=MAX_BODY, loop=loop), self._conn, loop=loop), host, port)      # (as asyncio.start_server does)
        try:
            await loop.create_future()
        finally:
            server.close()
            for writer in self.writers:
                writer.transport.abort()     # (close would wait until the client has read everything)

    async def _conn(self, reader: Reader, writer: asyncio.StreamWriter):
        self.writers.add(writer)
        try:
            while True:
                req = await self._read_request(reader, writer)
                if req is None:
                    break
                keep = await self._dispatch(req, reader, writer)
                if not keep or req.headers.get("connection", "").lower() == "close":
                    break
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        except Exception:  # noqa: BLE001
            log.exception("connection error")
        finally:
            self.writers.discard(writer)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:  # noqa: BLE001
                pass

    async def _read_request(self, reader, writer) -> HTTPRequest | None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
        except asyncio.IncompleteReadError:
            return None
        except asyncio.LimitOverrunError:
            await self._write(writer, Response.json(HTTPError(413, "headers too large").body(), 413), False)
            return None
        lines = head.decode("latin-1").split("\r\n")
        try:
            method, target, _ = lines[0].split(" ", 2)
        except ValueError:
            return None
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        path, _, query = target.partition("?")
        body = b""
        if headers.get("transfer-encoding", "").lower() == "chunked":
            chunks = []
            while True:
                size = int((await reader.readline()).strip().split(b";")[0], 16)
                if size == 0:
                    await reader.readline()
                    break
                chunks.append(await reader.readexactly(size))
                await reader.readline()
            body = b"".join(chunks)
        elif "content-length" in headers:
            n = int(headers["content-length"])
            if n > MAX_BODY:
                await self._write(writer, Response.json(HTTPError(413, "body too large").body(), 413), False)
                return None
            body = await reader.readexactly(n)
        return HTTPRequest(method.upper(), path, query, headers, body)

    async def _dispatch(self, req: HTTPRequest, reader: Reader, writer) -> bool:
        t0 = time.monotonic()
        status, error = 500, None
        try:
            status, keep, error = await self._handle(req, reader, writer)
            return keep
        except asyncio.CancelledError:      # cut off by Ctrl+C
            status = 499
            raise
        finally:
            peer = writer.get_extra_info("peername")
            peer = f"{peer[0]}:{peer[1]}" if isinstance(peer, tuple) else "-"
            path = req.path.rstrip("/")      # a completion has its own line in the log when it ends
            quiet = req.method == "OPTIONS" or path == "/health" or (status == 200 and path.endswith("/completions"))
            log.log(logging.DEBUG if quiet else logging.INFO, '%s "%s %s" %d %.3fs%s',
                    peer, req.method, req.path, status, time.monotonic() - t0,
                    f" | {error}" if error else "")

    @staticmethod
    async def _while_connected(reader: Reader, coroutine):
        """Its result. If the client ends the connection first (a timeout, or Stop in a chat), it is cancelled, which is a
        ConnectionAbortedError here."""
        task, ended = asyncio.ensure_future(coroutine), asyncio.ensure_future(reader.ended.wait())
        try:
            await asyncio.wait({task, ended}, return_when=asyncio.FIRST_COMPLETED)
        finally:                    # (also if this is cancelled, by Ctrl+C)
            ended.cancel()
            if not task.done():
                task.cancel()
                await asyncio.wait({task})
        if task.cancelled():
            raise ConnectionAbortedError
        return task.result()

    async def _handle(self, req: HTTPRequest, reader: Reader, writer) -> tuple[int, bool, str | None]:
        if req.method == "OPTIONS":
            await self._write(writer, Response(204), True)
            return 204, True, None
        error = None
        handler = self.routes.get((req.method, req.path.rstrip("/") or "/"))
        try:
            if handler is None:
                if any(p == req.path.rstrip("/") for _, p in self.routes):
                    raise HTTPError(405, f"method {req.method} not allowed")
                raise HTTPError(404, f"no route for {req.method} {req.path}", code="not_found")
            resp = await self._while_connected(reader, handler(req))
        except ConnectionAbortedError:
            return 499, False, None
        except HTTPError as e:
            resp = Response.json(e.body(), e.status)
            error = e.message
        except Exception as e:  # noqa: BLE001
            log.exception("handler error")
            error = f"{type(e).__name__}: {e}"
            resp = Response.json(HTTPError(500, error, "server_error").body(), 500)

        if isinstance(resp, SSEStream):
            head = ("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                    "Connection: close\r\n" + "".join(f"{k}: {v}\r\n" for k, v in CORS.items()) + "\r\n")
            writer.write(head.encode())
            resp.writer = writer
            try:
                await writer.drain()
                await self._while_connected(reader, resp.producer(resp))
            except (ConnectionError, asyncio.CancelledError):
                if resp.on_disconnect:
                    resp.on_disconnect()
                return 499, False, None   # client closed the stream
            return 200, False, None
        await self._write(writer, resp, True)
        return resp.status, True, error

    @staticmethod
    async def _write(writer, resp: Response, keep_alive: bool):
        headers = {"Content-Type": resp.content_type, "Content-Length": str(len(resp.body)),
                   "Connection": "keep-alive" if keep_alive else "close", **CORS, **resp.headers}
        head = f"HTTP/1.1 {resp.status} {REASONS.get(resp.status, '')}\r\n"
        head += "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
        writer.write(head.encode() + resp.body)
        await writer.drain()
