"""
Regression test: Cancelling an async request after AsyncConnectionPool assigns
a newly created (not-yet-connected) connection to it, before
connection.handle_async_request() runs, must not leak the [CONNECTING]
connection in pool._connections and permanently deadlock the pool with
PoolTimeout.
"""
from __future__ import annotations

import asyncio

import httpcore
from httpcore._backends.base import AsyncNetworkBackend, AsyncNetworkStream


class _DummyStream(AsyncNetworkStream):
    def __init__(self, body: bytes = b"ok", close_header: bool = False) -> None:
        extra = "Connection: close\r\n" if close_header else ""
        self._data = bytearray(
            f"HTTP/1.1 200 OK\r\n{extra}Content-Length: {len(body)}\r\n\r\n".encode() + body
        )

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        await asyncio.sleep(0)
        out = bytes(self._data[:max_bytes])
        del self._data[:max_bytes]
        return out

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        await asyncio.sleep(0)

    async def aclose(self) -> None:
        await asyncio.sleep(0)

    async def start_tls(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return self

    def get_extra_info(self, info: str):  # type: ignore[no-untyped-def]
        return None


class _DummyBackend(AsyncNetworkBackend):
    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):  # type: ignore[no-untyped-def]
        await asyncio.sleep(0)
        return _DummyStream(close_header=True)

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(0)


def test_cancel_after_connection_assignment_does_not_deadlock_pool() -> None:
    async def run() -> None:
        pool = httpcore.AsyncConnectionPool(
            max_connections=1,
            max_keepalive_connections=1,
            network_backend=_DummyBackend(),
        )
        # Req 1 acquires the only slot and opens a response (keeps slot busy)
        req1 = httpcore.Request("GET", "http://example.com/1", headers=[(b"host", b"example.com")])
        resp1 = await pool.handle_async_request(req1)
        assert await resp1.aread() == b"ok"

        # Req 2 queues behind Req 1, waiting in pool_request.wait_for_connection()
        req2 = httpcore.Request("GET", "http://example.com/2", headers=[(b"host", b"example.com")])
        task2 = asyncio.create_task(pool.handle_async_request(req2))
        await asyncio.sleep(0)
        assert len(pool._requests) == 2

        # Closing resp1 closes conn1 (Connection: close), removes req1, and assigns
        # a brand-new [CONNECTING] connection to req2, scheduling task2 to wake up.
        # Cancelling task2 immediately before it resumes must clean up that orphaned
        # [CONNECTING] connection instead of permanently deadlocking the pool.
        await resp1.aclose()
        task2.cancel()
        try:
            await task2
        except asyncio.CancelledError:
            pass

        assert len(pool._requests) == 0
        req3 = httpcore.Request(
            "GET",
            "http://example.com/3",
            headers=[(b"host", b"example.com")],
            extensions={"timeout": {"pool": 0.2}},
        )
        resp3 = await pool.handle_async_request(req3)
        assert await resp3.aread() == b"ok"
        await resp3.aclose()
        await pool.aclose()

    asyncio.run(run())
