"""Ctrl+C (SIGINT) ends the HTTP server at once, whatever its clients are doing, and a client that goes away ends its
request. Host only."""

import asyncio
import json
import logging
import re
import signal
import socket
import struct
import subprocess
import sys
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from qwen4_cutile.engine.request import Output
from qwen4_cutile.server import __main__ as M
from qwen4_cutile.server.http import HTTPError, HTTPRequest, HTTPServer
from qwen4_cutile.server.openai_api import OpenAIAPI

SERVER = """
import asyncio, logging, sys
from qwen4_cutile.server.http import HTTPServer, Response, SSEStream

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")

async def quick(req):
    return Response.json({})

async def slow(req):
    print("slow started", flush=True)
    try:
        await asyncio.sleep(60)
    finally:
        print("slow cancelled", flush=True)

async def short(req):
    print("short started", flush=True)
    await asyncio.sleep(0.2)
    return Response.json({"path": req.path, "body": req.body.decode()})

async def silent(req):
    async def produce(sse):
        print("silent started", flush=True)
        await asyncio.sleep(60)
    return SSEStream(produce, on_disconnect=lambda: print("silent cut off", flush=True))

async def stream(req):
    async def produce(sse):
        print("stream started", flush=True)
        while True:
            await sse.send("x" * 100_000)
    return SSEStream(produce, on_disconnect=lambda: print("stream cut off", flush=True))

try:
    asyncio.run(HTTPServer({("GET", "/" + f.__name__): f for f in (quick, slow, short, silent, stream)}).serve(
        "127.0.0.1", int(sys.argv[1])))
except KeyboardInterrupt:
    print("end", flush=True)
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.port = free_port()
        self.server = subprocess.Popen([sys.executable, "-c", SERVER, str(self.port)], stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
        self.addCleanup(self.server.stdout.close)
        self.addCleanup(self.server.wait)
        self.addCleanup(self.server.kill)

    def get(self, path):
        """Send a request on a connection that stays open. -> its socket"""
        for _ in range(200):
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
                break
            except ConnectionRefusedError:      # not up yet
                time.sleep(0.05)
        self.addCleanup(s.close)
        s.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
        return s

    def line(self) -> str:
        """The next line that the server prints, as in ctrl_c."""
        return re.sub(r'^\S+ "(.*)" (\d+) \S+$', r"\1 \2", self.server.stdout.readline().rstrip())


class CtrlCTest(ServerTest):
    def ctrl_c(self) -> list[str]:
        """-> the lines that the server has printed (requests: method, path, status) and were not read yet, sorted"""
        self.server.send_signal(signal.SIGINT)
        out, _ = self.server.communicate(timeout=5)
        self.assertEqual(self.server.returncode, 0)
        return sorted(re.sub(r'^\S+ "(.*)" (\d+) \S+$', r"\1 \2", line) for line in out.splitlines())

    def test_without_clients(self):
        s = self.get("/quick")
        self.assertIn(b"200 OK", s.recv(1000))
        s.close()
        self.assertEqual(self.ctrl_c(), ["GET /quick 200", "end"])

    def test_idle_connection(self):
        s = self.get("/quick")
        self.assertIn(b"200 OK", s.recv(1000))
        s.sendall(b"GET /quick HTTP/1.1\r\n\r\n")       # it is kept alive
        self.assertIn(b"200 OK", s.recv(1000))
        self.assertEqual(self.ctrl_c(), ["GET /quick 200"] * 2 + ["end"])
        self.assertEqual(s.recv(1000), b"")

    def test_requests_in_progress(self):
        slow = self.get("/slow")
        self.assertEqual(self.server.stdout.readline(), "slow started\n")
        reading, stalled = self.get("/stream"), self.get("/stream")
        for _ in range(2):
            self.assertEqual(self.server.stdout.readline(), "stream started\n")
        self.assertIn(b"200 OK", reading.recv(1000))
        time.sleep(0.3)          # the buffers of the client that does not read fill up
        self.assertEqual(self.ctrl_c(), ["GET /slow 499"] + ["GET /stream 499"] * 2 + ["end", "slow cancelled"] +
                         ["stream cut off"] * 2)
        self.assertEqual(slow.recv(1000), b"")


class DisconnectTest(ServerTest):
    def test_request_without_a_response_yet(self):
        for path, started, end in (("/slow", "slow started", "slow cancelled"), ("/silent", "silent started", "silent cut off")):
            s = self.get(path)
            self.assertEqual(self.line(), started)
            s.close()
            self.assertEqual([self.line(), self.line()], [end, f"GET {path} 499"])

    def test_reset_connection(self):
        s = self.get("/slow")
        self.assertEqual(self.line(), "slow started")
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))      # RST instead of FIN
        s.close()
        self.assertEqual([self.line(), self.line()], ["slow cancelled", "GET /slow 499"])

    def test_requests_sent_ahead(self):
        """The next request may come while one is in progress, also in pieces."""
        s = self.get("/short")
        self.assertEqual(self.line(), "short started")
        s.sendall(b"GET /short HTTP/1.1\r\nContent-Length: 5\r\n\r\nab")
        time.sleep(0.02)
        s.sendall(b"cdeGET /quick HTTP/1.1\r\nConnection: close\r\n\r\n")
        got = b""
        while part := s.recv(1000):
            got += part
        self.assertEqual([r.split(b"\r\n\r\n")[-1] for r in got.split(b"HTTP/1.1 200 OK")[1:]],
                         [b'{"path": "/short", "body": ""}', b'{"path": "/short", "body": "abcde"}', b"{}"])


class APITest(unittest.TestCase):
    """The API's part: a cancelled handler ends its requests in the engine."""

    def setUp(self):
        self.added, self.aborted = [], []
        self.engine = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda text, add_special_tokens: SimpleNamespace(ids=[1, 2, 3])),
            config=SimpleNamespace(max_model_len=1000), model_cfg=SimpleNamespace(image_token_id=None), running=[], waiting=[],
            add_request=self.added.append, abort=self.aborted.append)
        self.api = OpenAIAPI(self.engine, "x", SimpleNamespace(render=lambda messages, **kwargs: "x<think>"))

    def request(self, **body):
        return HTTPRequest("POST", "", "", {}, json.dumps(body).encode())

    def run_api(self, coroutine):
        with mock.patch.object(logging.getLogger("qwen4_cutile.api"), "disabled", True):
            return asyncio.run(coroutine)

    def test_cancelled(self):
        chat = self.request(messages=[{"role": "user", "content": "hi"}], n=2)
        for handler, req in ((self.api.chat, chat), (self.api.completions, self.request(prompt=[1, 2], n=2))):
            async def leave():
                task = asyncio.create_task(handler(req))
                while len(self.added) < 2:
                    await asyncio.sleep(0)
                self.assertEqual(self.aborted, [])
                task.cancel()
                await asyncio.wait({task})
                self.assertTrue(task.cancelled())
            self.run_api(leave())
            self.assertEqual(self.aborted, self.added)
            self.added.clear()
            self.aborted.clear()

    def test_error_of_one_ends_the_others(self):
        async def fail():
            task = asyncio.create_task(self.api.completions(self.request(prompt=[1, 2], n=2)))
            while len(self.added) < 2:
                await asyncio.sleep(0)
            self.added[1].callback(Output("", [], True, "error", error="too long"))
            with self.assertRaisesRegex(HTTPError, "too long"):
                await task
        self.run_api(fail())
        self.assertEqual(self.aborted, self.added)


class EngineTest(unittest.TestCase):
    def test_engine_stops_before_the_event_loop(self):
        """Until it has, it may deliver output to the loop."""
        stopped = []
        engine = SimpleNamespace(shutdown=lambda: stopped.append(asyncio.get_running_loop().is_running()))

        async def run():
            task = asyncio.create_task(M.serve(HTTPServer({}), engine, "127.0.0.1", free_port()))
            await asyncio.sleep(0.05)
            self.assertEqual(stopped, [])
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        asyncio.run(run())
        self.assertEqual(stopped, [True])


if __name__ == "__main__":
    unittest.main()
