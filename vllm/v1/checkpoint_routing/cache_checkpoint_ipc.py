# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bounded JSON RPC over a caller-controlled local Unix-domain socket.

This CPU transport prototype provides no engine subscription, authentication
protocol, persistence, replay, or cache residency guarantee. The caller owns a
trusted handler and a directory owned by the current user without group/other
write access. Requests run serially against one handler in one server process.
Each call uses a fresh connection and is never retried: after a disconnect a
mutation may already have committed, so its outcome can be unknown.
One monotonic deadline bounds each call's socket I/O, and each accepted server
connection's read/write cycle. Handlers cannot be forcibly interrupted: a slow
handler can delay later connections and close(), but cannot renew its I/O budget.
"""

from __future__ import annotations

import json
import math
import os
import socket
import stat
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import cast


class CheckpointIPCError(RuntimeError):
    """Base class for RPC failures."""


class CheckpointIPCTransportError(CheckpointIPCError):
    """The request or response could not be delivered; outcome may be unknown."""


class CheckpointIPCProtocolError(CheckpointIPCError):
    """A message violated the bounded JSON-line protocol."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class CheckpointIPCRemoteError(CheckpointIPCError):
    """The server explicitly rejected a request."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _settings(
    socket_path: str | os.PathLike, max_message_bytes: int, timeout_s: float
) -> tuple[str, float]:
    path = os.fspath(socket_path)
    if not isinstance(path, str) or not path or "\0" in path:
        raise ValueError("socket_path must be a nonempty filesystem path")
    if type(max_message_bytes) is not int or max_message_bytes < 256:
        raise ValueError("max_message_bytes must be an integer >= 256")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError("timeout_s must be a positive finite number")
    return os.path.abspath(path), float(timeout_s)


def _encode(message: dict, limit: int) -> bytes:
    try:
        data = json.dumps(message, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise CheckpointIPCProtocolError(
            "invalid_json", "message is not finite JSON"
        ) from exc
    if len(data) > limit:
        raise CheckpointIPCProtocolError(
            "message_too_large", "JSON message exceeds byte limit"
        )
    return data + b"\n"


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _set_deadline(connection: socket.socket, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("RPC deadline expired")
    connection.settimeout(remaining)


def _read(connection: socket.socket, limit: int, deadline: float) -> dict:
    data = bytearray()
    while True:
        _set_deadline(connection, deadline)
        chunk = connection.recv(min(65536, limit + 1 - len(data)))
        if not chunk:
            raise CheckpointIPCProtocolError(
                "unexpected_eof", "connection ended before JSON newline"
            )
        data.extend(chunk)
        newline = data.find(b"\n")
        if newline >= 0:
            if newline != len(data) - 1:
                raise CheckpointIPCProtocolError(
                    "invalid_frame", "one JSON line is allowed per connection"
                )
            body = data[:newline]
            break
        if len(data) > limit:
            raise CheckpointIPCProtocolError(
                "message_too_large", "JSON message exceeds byte limit"
            )
    _set_deadline(connection, deadline)
    try:
        value = json.loads(body.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise CheckpointIPCProtocolError(
            "invalid_json", "message must be valid finite UTF-8 JSON"
        ) from exc
    if type(value) is not dict:
        raise CheckpointIPCProtocolError(
            "invalid_message", "message must be a JSON object"
        )
    return value


class CheckpointIPCClient:
    """A reusable configuration; ``call`` opens and closes its own socket."""

    def __init__(
        self,
        socket_path: str | os.PathLike,
        *,
        max_message_bytes: int = 1 << 20,
        timeout_s: float = 5.0,
    ):
        self.socket_path, self.timeout_s = _settings(
            socket_path, max_message_bytes, timeout_s
        )
        self.max_message_bytes = max_message_bytes

    def call(self, op: str, **fields) -> dict:
        if not isinstance(op, str) or not op:
            raise ValueError("op must be a nonempty string")
        deadline = time.monotonic() + self.timeout_s
        payload = _encode({"op": op, **fields}, self.max_message_bytes)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                _set_deadline(connection, deadline)
                connection.connect(self.socket_path)
                _set_deadline(connection, deadline)
                connection.sendall(payload)
                response = _read(connection, self.max_message_bytes, deadline)
        except OSError as exc:
            raise CheckpointIPCTransportError(
                f"local RPC failed ({type(exc).__name__}); "
                "request outcome may be unknown"
            ) from exc
        if response.get("ok") is True and type(response.get("result")) is dict:
            return response["result"]
        error = response.get("error")
        if (
            response.get("ok") is False
            and type(error) is dict
            and isinstance(error.get("code"), str)
            and isinstance(error.get("message"), str)
        ):
            raise CheckpointIPCRemoteError(error["code"], error["message"])
        raise CheckpointIPCProtocolError(
            "invalid_response", "invalid RPC response envelope"
        )


class CheckpointIPCServer:
    """Single-owner serial RPC server; no socket is bound until started.

    ``start()`` serves in a background thread and the context manager calls it
    automatically. ``serve_forever()`` serves in the calling thread, allowing a
    spawned process to construct and own its handler. ``close()`` is idempotent.
    A closed instance is final; create another instance to restart at the path.
    """

    def __init__(
        self,
        socket_path: str | os.PathLike,
        handler: Callable[[dict], dict],
        *,
        max_message_bytes: int = 1 << 20,
        timeout_s: float = 5.0,
    ):
        self.socket_path, self.timeout_s = _settings(
            socket_path, max_message_bytes, timeout_s
        )
        if not callable(handler):
            raise ValueError("handler must be callable")
        self.max_message_bytes = max_message_bytes
        self._handler = handler
        self._listener: socket.socket | None = None
        self._connection: socket.socket | None = None
        self._identity: tuple[int, int] | None = None
        self._owner_pid: int | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._serving = False

    def _bind(self) -> None:
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("server is closed")
            if self._listener is not None:
                return
            directory = Path(self.socket_path).parent.stat()
            if (
                not stat.S_ISDIR(directory.st_mode)
                or directory.st_uid != os.getuid()
                or directory.st_mode & 0o022
            ):
                raise ValueError(
                    "socket parent must be user-owned without group/other write access"
                )
            if os.path.lexists(self.socket_path):
                raise FileExistsError(
                    f"refusing to overwrite existing socket path: {self.socket_path}"
                )
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                listener.bind(self.socket_path)
                identity = os.lstat(self.socket_path)
                self._identity = (identity.st_dev, identity.st_ino)
                self._owner_pid = os.getpid()
                os.chmod(self.socket_path, 0o600)
                listener.listen(64)
                listener.settimeout(0.1)
            except BaseException:
                listener.close()
                self._unlink_owned()
                raise
            self._listener = listener

    def start(self) -> CheckpointIPCServer:
        """Bind synchronously, then serve in a background thread."""
        with self._lock:
            if self._serving or self._thread is not None:
                raise RuntimeError("server is already serving")
            self._bind()
            self._serving = True
            self._thread = threading.Thread(
                target=self._run,
                args=(self._listener,),
                name="checkpoint-json-rpc",
                daemon=True,
            )
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Run until closed; construction and this call may occur in a child process."""
        with self._lock:
            if self._serving:
                raise RuntimeError("server is already serving")
            self._bind()
            self._serving = True
            listener = self._listener
        self._run(cast(socket.socket, listener))

    def _run(self, listener: socket.socket) -> None:
        try:
            while not self._closed.is_set():
                try:
                    connection, _ = listener.accept()
                    deadline = time.monotonic() + self.timeout_s
                except TimeoutError:
                    continue
                except OSError:
                    if self._closed.is_set():
                        break
                    raise
                with connection:
                    with self._lock:
                        if self._closed.is_set():
                            break
                        self._connection = connection
                    try:
                        self._handle(connection, deadline)
                    finally:
                        with self._lock:
                            self._connection = None
        finally:
            with self._lock:
                self._serving = False
            self.close()

    def _handle(self, connection: socket.socket, deadline: float) -> None:
        try:
            request = _read(connection, self.max_message_bytes, deadline)
            if not isinstance(request.get("op"), str) or not request["op"]:
                raise CheckpointIPCProtocolError(
                    "invalid_request", "op must be a nonempty string"
                )
            try:
                result = self._handler(request)
            except Exception as exc:
                response = {
                    "ok": False,
                    "error": {
                        "code": "handler_error",
                        "message": f"{type(exc).__name__}: {exc}",
                    },
                }
            else:
                if type(result) is not dict:
                    raise CheckpointIPCProtocolError(
                        "invalid_result", "handler must return a JSON object"
                    )
                response = {"ok": True, "result": result}
            try:
                payload = _encode(response, self.max_message_bytes)
            except CheckpointIPCProtocolError as exc:
                raise CheckpointIPCProtocolError("invalid_result", str(exc)) from exc
        except CheckpointIPCProtocolError as exc:
            payload = _encode(
                {"ok": False, "error": {"code": exc.code, "message": str(exc)}},
                self.max_message_bytes,
            )
        except OSError:
            return
        try:
            _set_deadline(connection, deadline)
            connection.sendall(payload)
        except OSError:
            # A disconnected writer may already have committed; do not retry.
            pass

    def _unlink_owned(self) -> None:
        if self._identity is None or self._owner_pid != os.getpid():
            return
        try:
            current = os.lstat(self.socket_path)
            if (
                stat.S_ISSOCK(current.st_mode)
                and (current.st_dev, current.st_ino) == self._identity
            ):
                os.unlink(self.socket_path)
        except FileNotFoundError:
            pass

    def close(self) -> None:
        """Stop accepting, interrupt a pending read, and remove only our socket."""
        with self._lock:
            self._closed.set()
            for connection in (self._connection, self._listener):
                if connection is not None:
                    with suppress(OSError):
                        connection.shutdown(socket.SHUT_RDWR)
                    connection.close()
            self._unlink_owned()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def __enter__(self) -> CheckpointIPCServer:
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
