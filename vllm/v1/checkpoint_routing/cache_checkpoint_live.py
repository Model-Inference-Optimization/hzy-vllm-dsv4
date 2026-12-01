# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Synchronous checkpoint transport and routing adapters for finite diagnostics.

Socket round trips and trace writes are included in diagnostic costs. This
module implements shared final-token routing and engine terminal notices, not
cache pinning or asynchronous engine publication. Terminal RPC failures are
recorded without retry: missing facts remain unresolved at the authority.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import sys
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import cast

from .cache_checkpoint_frontend import (
    install_checkpoint_routing,
    install_checkpoint_shadow,
)
from .cache_checkpoint_ipc import CheckpointIPCClient, CheckpointIPCRemoteError
from .cache_checkpoint_shared_index import event_from_record

_ENV = "DSV4_CHECKPOINT_SHARED_CONFIG"
_CONFIG_FIELDS = {
    "namespace",
    "rank_count",
    "block_size",
    "socket_path",
    "trace_directory",
    "rpc_timeout_s",
}
_CONFIG_OPTIONAL = {"mode", "log_events"}
_API_LOCK = threading.Lock()
_API_STATE = None


def _directory(path: Path) -> None:
    if not path.is_absolute() or path.is_symlink():
        raise ValueError("diagnostic directory must be absolute and not a symlink")
    info = path.stat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o022
    ):
        raise ValueError(
            "diagnostic directory must be owned and not externally writable"
        )


def _config():
    configured = os.environ.get(_ENV)
    if not configured:
        return None
    path = Path(configured)
    if not path.is_absolute():
        raise ValueError("shared config path must be absolute")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o022
        ):
            raise ValueError("shared config must be owned and not externally writable")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read()
    finally:
        os.close(fd)
    config = json.loads(data)
    if (
        type(config) is not dict
        or not set(config) >= _CONFIG_FIELDS
        or set(config) - _CONFIG_FIELDS - _CONFIG_OPTIONAL
    ):
        raise ValueError("shared config fields differ from the diagnostic schema")
    if config.get("mode", "shadow") not in ("shadow", "route"):
        raise ValueError("shared config mode must be shadow or route")
    if type(config.get("log_events", True)) is not bool:
        raise ValueError("log_events must be boolean")
    for key in ("rank_count", "block_size"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"shared config {key} must be a positive integer")
    namespace = config["namespace"]
    if not isinstance(namespace, (str, dict)) or not namespace:
        raise ValueError("shared namespace must be a nonempty trusted identity")
    identity = json.dumps(
        namespace, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    timeout = config["rpc_timeout_s"]
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("shared RPC timeout must be positive and finite")
    for key in ("socket_path", "trace_directory"):
        if type(config[key]) is not str or not Path(config[key]).is_absolute():
            raise ValueError(f"shared config {key} must be an absolute path")
    _directory(Path(config["socket_path"]).parent)
    _directory(Path(config["trace_directory"]))
    return (
        config,
        hashlib.sha256(data).hexdigest(),
        hashlib.sha256(identity.encode()).hexdigest(),
    )


def _jsonable(value):
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


class _Trace:
    def __init__(self, path, config_sha, *, enabled=True):
        self.enabled = enabled
        self.fd = (
            os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            if enabled
            else None
        )
        self.config_sha = config_sha
        self.lock = threading.Lock()

    def write(self, row):
        if not self.enabled:
            return
        data = (
            json.dumps(
                {
                    **row,
                    "pid": os.getpid(),
                    "config_sha256": self.config_sha,
                    "recorded_monotonic_ns": time.monotonic_ns(),
                },
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode()
        with self.lock:
            view = memoryview(data)
            while view:
                count = os.write(cast(int, self.fd), view)
                if not count:
                    raise OSError("diagnostic trace write made no progress")
                view = view[count:]

    def close(self):
        with self.lock:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None


class _LiveSink:
    def __init__(self, publisher, config, config_sha, namespace_sha):
        self.publisher = publisher
        self.rank = publisher.rank
        if (
            type(self.rank) is not int
            or not 0 <= self.rank < config["rank_count"]
            or publisher.namespace_sha256 != namespace_sha
            or publisher.block_size != config["block_size"]
        ):
            raise ValueError("publisher differs from the trusted shared binding")
        self.client = CheckpointIPCClient(
            config["socket_path"], timeout_s=config["rpc_timeout_s"]
        )
        self.trace = _Trace(
            Path(config["trace_directory"])
            / f"engine-rank-{self.rank}-{os.getpid()}.jsonl",
            config_sha,
            enabled=config.get("log_events", True),
        )
        self.recovery_trace = _Trace(
            Path(config["trace_directory"])
            / f"engine-rank-{self.rank}-{os.getpid()}-recovery.jsonl",
            config_sha,
        )
        self.boot_id = publisher.boot_id
        self.watermark: int | None = None

    def _fresh_snapshot(self, reason, *, recovery=None):
        begun = time.monotonic_ns()
        receipt = self.client.call("begin_snapshot", rank=self.rank)
        nonce = receipt.get("nonce")
        if (
            type(receipt.get("rank")) is not int
            or receipt["rank"] != self.rank
            or type(nonce) is not str
            or len(nonce) != 64
            or any(c not in "0123456789abcdef" for c in nonce)
        ):
            raise ValueError("fresh snapshot transaction nonce is malformed")
        # The authority consumes its pending nonce on installation.
        # Only the publisher owner can perform this call. Never use trace input
        # as a snapshot, even if it happens to have the same watermark.
        snapshot = _jsonable(self.publisher.snapshot_and_resume())
        if (
            snapshot["rank"] != self.rank
            or snapshot["boot_id"] != self.boot_id
            or self.watermark is not None
            and snapshot["seq"] < self.watermark
        ):
            raise ValueError("fresh publisher snapshot identity or watermark differs")
        result = self.client.call(
            "install_snapshot", rank=self.rank, nonce=nonce, snapshot=snapshot
        )
        if (
            set(result) != {"installed", "rank"}
            or result["installed"] is not True
            or type(result["rank"]) is not int
            or result["rank"] != self.rank
        ):
            raise ValueError("snapshot installation was not confirmed")
        self.watermark = snapshot["seq"]
        self.trace.write(
            {
                "schema": "cache-checkpoint-live-publisher-v1",
                "action": "fresh_snapshot",
                "reason": reason,
                "rank": self.rank,
                "start_monotonic_ns": begun,
                "end_monotonic_ns": time.monotonic_ns(),
                "nonce": nonce,
                "snapshot": snapshot,
            }
        )
        self.recovery_trace.write(
            {
                "schema": "cache-checkpoint-live-recovery-v1",
                "action": "snapshot_installed",
                "reason": reason,
                "rank": self.rank,
                "boot_id": self.boot_id,
                "snapshot_seq": snapshot["seq"],
                "snapshot_epoch": snapshot["epoch"],
                "snapshot_bundles": len(snapshot["bundles"]),
                "start_monotonic_ns": begun,
                "end_monotonic_ns": time.monotonic_ns(),
                **({"recovery": recovery} if recovery is not None else {}),
            }
        )

    def publish(self, record_type, value):
        """Deliver one already committed notice; failures propagate to hooks."""
        self.publisher._check_owner()
        if self.publisher.boot_id != self.boot_id:
            raise ValueError(
                "publisher boot changed without controller lifecycle handoff"
            )
        if record_type == "snapshot":
            self._fresh_snapshot(
                "bootstrap" if self.watermark is None else "explicit_snapshot"
            )
            return
        if record_type != "event":
            raise ValueError("unsupported checkpoint trace record type")
        wire = _jsonable(value)
        event = event_from_record(wire)
        if (
            event.rank != self.rank
            or event.namespace_sha256 != self.publisher.namespace_sha256
            or event.boot_id != self.boot_id
        ):
            raise ValueError("event differs from the publisher binding")
        if self.watermark is None:
            self._fresh_snapshot("initial_event")
        if event.seq <= cast(int, self.watermark):
            self.trace.write(
                {
                    "schema": "cache-checkpoint-live-publisher-v1",
                    "action": "covered_by_fresh_snapshot",
                    "rank": self.rank,
                    "event_seq": event.seq,
                    "snapshot_watermark": self.watermark,
                }
            )
            return
        begun = time.monotonic_ns()
        try:
            result = self.client.call("event", rank=self.rank, event_record=wire)
        except CheckpointIPCRemoteError as exc:
            if exc.code != "handler_error":
                raise
            self.recovery_trace.write(
                {
                    "schema": "cache-checkpoint-live-recovery-v1",
                    "action": "event_rejected",
                    "rank": self.rank,
                    "boot_id": self.boot_id,
                    "event_seq": event.seq,
                    "error_code": exc.code,
                    "error": str(exc)[:1024],
                }
            )
            inspection = self.client.call("inspect_ranks")
            ranks = inspection.get("ranks")
            if (
                type(ranks) is not list
                or len(ranks) <= self.rank
                or type(ranks[self.rank]) is not dict
            ):
                raise ValueError("remote rank inspection is malformed") from exc
            state = ranks[self.rank]
            if (
                type(state.get("rank")) is not int
                or state["rank"] != self.rank
                or state.get("trusted") is not False
                or state.get("requires_handoff") is not False
                or state.get("boot_id") != self.boot_id
            ):
                raise
            publication = inspection.get("publication")
            self._fresh_snapshot(
                "remote_stream_untrusted",
                recovery={
                    "rejected_event_seq": event.seq,
                    "error_code": exc.code,
                    "error": str(exc)[:1024],
                    "rank_state": state,
                    "publication": (
                        publication[self.rank]
                        if type(publication) is list and len(publication) > self.rank
                        else None
                    ),
                },
            )
            if event.seq > cast(int, self.watermark):
                raise ValueError(
                    "fresh snapshot did not cover the rejected event"
                ) from exc
            self.trace.write(
                {
                    "schema": "cache-checkpoint-live-publisher-v1",
                    "action": "covered_by_fresh_snapshot",
                    "rank": self.rank,
                    "event_seq": event.seq,
                    "snapshot_watermark": self.watermark,
                }
            )
            return
        if set(result) != {"applied"} or type(result["applied"]) is not bool:
            raise ValueError("event delivery was not confirmed")
        self.trace.write(
            {
                "schema": "cache-checkpoint-live-publisher-v1",
                "action": "event",
                "rank": self.rank,
                "event": wire,
                "result": result,
                "start_monotonic_ns": begun,
                "end_monotonic_ns": time.monotonic_ns(),
            }
        )

    def close(self):
        self.trace.close()
        self.recovery_trace.close()


def create_live_sink(publisher):
    """Return no sink unless trusted engine configuration explicitly enables it."""
    configured = _config()
    if configured is None:
        return None
    return _LiveSink(publisher, *configured)


def _api_state(configured):
    """One per-process client/trace, shared by middleware and terminal notices."""
    config, config_sha, _ = configured
    global _API_STATE
    with _API_LOCK:
        if _API_STATE is not None and _API_STATE["pid"] == os.getpid():
            if _API_STATE["config_sha256"] != config_sha:
                raise ValueError("checkpoint configuration changed in one API process")
            return _API_STATE
        trace = _Trace(
            Path(config["trace_directory"]) / f"api-{os.getpid()}.jsonl",
            config_sha,
            enabled=config.get("log_events", True),
        )
        client = CheckpointIPCClient(
            config["socket_path"], timeout_s=config["rpc_timeout_s"]
        )

        def rpc(message):
            return client.call(**message)

        _API_STATE = {
            "pid": os.getpid(),
            "config_sha256": config_sha,
            "mode": config.get("mode", "shadow"),
            "config": config,
            "uninstall": None,
            "trace": trace,
            "rpc": rpc,
        }
        return _API_STATE


def _install_frontend(configured, mode):
    config, _, _ = configured
    if config.get("mode", "shadow") != mode:
        raise ValueError("checkpoint middleware differs from configured mode")
    state = _api_state(configured)
    with _API_LOCK:
        if state["uninstall"] is not None:
            return
        from vllm.v1.engine.async_llm import AsyncLLM

        def query(message):
            result = state["rpc"](message)
            if "received_monotonic_ns" in result:
                result["query_received_monotonic_ns"] = result.pop(
                    "received_monotonic_ns"
                )
            return result

        install = (
            install_checkpoint_routing if mode == "route" else install_checkpoint_shadow
        )
        try:
            state["uninstall"] = install(
                AsyncLLM,
                namespace=config["namespace"],
                rank_count=config["rank_count"],
                block_size=config["block_size"],
                **({"rpc": state["rpc"]} if mode == "route" else {"query": query}),
                record=state["trace"].write,
            )
        except BaseException:
            state["trace"].close()
            # Do not leave a closed, apparently usable process context.
            global _API_STATE
            if _API_STATE is state:
                _API_STATE = None
            raise


class CheckpointShadowMiddleware:
    """ASGI pass-through installing one read-only final-input query per process."""

    def __init__(self, app):
        self.app = app
        configured = _config()
        if configured is None:
            raise ValueError(
                "checkpoint shadow middleware requires shared configuration"
            )
        _install_frontend(configured, "shadow")

    async def __call__(self, scope, receive, send):
        return await self.app(scope, receive, send)


class CheckpointRoutingMiddleware:
    """Explicit opt-in final-input routing; leaves ASGI streaming unchanged."""

    def __init__(self, app):
        self.app = app
        configured = _config()
        if configured is None:
            raise ValueError(
                "checkpoint routing middleware requires shared configuration"
            )
        _install_frontend(configured, "route")

    async def __call__(self, scope, receive, send):
        return await self.app(scope, receive, send)


def _terminal_rpc(state, message, rank, *, evidence):
    row = {
        "schema": "cache-checkpoint-engine-terminal-v1",
        "action": message["op"],
        "rank": rank,
        "start_monotonic_ns": time.monotonic_ns(),
        "valid": False,
        **{
            key: message[key] for key in ("request_id", "request_ids") if key in message
        },
        "engine_observation": evidence,
    }
    try:
        result = state["rpc"](message)
        if type(result) is not dict:
            raise ValueError("terminal acknowledgment must be an object")
        if message["op"] == "engine_terminal":
            if (
                result.get("request_id") != message["request_id"]
                or type(result.get("rank")) is not int
                or result["rank"] != rank
                or result.get("terminal_outcome") != message["outcome"]
                or result.get("request_success")
                is not (message["outcome"] == "success")
            ):
                raise ValueError("engine terminal acknowledgment differs")
            row["request_success"] = message["outcome"] == "success"
            row["terminal_outcome"] = message["outcome"]
            for key in ("engine_finished", "history_registered"):
                if type(result.get(key)) is not bool:
                    raise ValueError("engine terminal lifecycle acknowledgment differs")
                row[key] = result[key]
        else:
            finished = result.get("finished_request_ids")
            duplicates = result.get("duplicate_request_ids")
            if (
                type(result.get("rank")) is not int
                or result["rank"] != rank
                or type(finished) is not list
                or type(duplicates) is not list
                or any(type(item) is not str for item in finished + duplicates)
                or len(set(finished + duplicates)) != len(finished + duplicates)
                or set(finished + duplicates) != set(message["request_ids"])
            ):
                raise ValueError("engine-finished acknowledgment differs")
            row["finished_request_ids"] = finished
            row["duplicate_request_ids"] = duplicates
        row["valid"] = True
    except Exception as exc:
        row["error_type"] = type(exc).__name__
        row["reason"] = "engine_terminal_notification_unconfirmed"
        raise
    finally:
        row["end_monotonic_ns"] = time.monotonic_ns()
        state["trace"].write(row)


def notify_engine_outputs(outputs):
    """Forward real engine terminal facts without breaking its output task.

    Called by an opt-in private ``core_client.py`` source hook, not a late class
    monkeypatch: vLLM caches that callback when its output-queue task is created.
    HTTP close/cancellation never calls this function. Shadow mode does nothing.
    """
    state = None
    try:
        cached = _API_STATE
        if cached is not None and cached["pid"] == os.getpid():
            if cached["mode"] != "route":
                return
            state = cached
        else:
            configured = _config()
            if configured is None or configured[0].get("mode", "shadow") != "route":
                return
            state = _api_state(configured)
        items = outputs.outputs
        finished = outputs.finished_requests
        from .workload import SNAPSHOT_ENV

        feedback = (
            [
                item
                for item in items
                if item.prefill_stats is not None
                and item.new_token_ids
                and not item.num_nans_in_logits
            ]
            if os.environ.get(SNAPSHOT_ENV)
            else []
        )
        if (
            not feedback
            and not finished
            and not any(item.finish_reason is not None for item in items)
        ):
            return
        from vllm.v1.engine import FinishReason

        rank = outputs.engine_index
        if type(rank) is not int or not 0 <= rank < state["config"]["rank_count"]:
            raise ValueError("engine output rank differs from the routing binding")
        if finished is not None and (
            type(finished) is not set
            or any(type(item) is not str or not item for item in finished)
        ):
            raise ValueError("engine finished IDs must be a set of request identities")
        classified, terminal, errors = [], [], []
        try:
            if type(items) is not list:
                raise ValueError("engine output items must be a list")
            for item in items:
                reason = item.finish_reason
                if reason is None:
                    continue
                if not isinstance(reason, FinishReason):
                    raise ValueError("engine terminal reason differs from FinishReason")
                request_id = item.request_id
                nans = item.num_nans_in_logits
                if (
                    type(request_id) is not str
                    or not request_id
                    or type(nans) is not int
                    or nans < 0
                ):
                    raise ValueError("engine terminal identity or NaN count is invalid")
                observation = {
                    "request_id": request_id,
                    "finish_reason": int(reason),
                    "num_nans_in_logits": nans,
                }
                terminal.append(observation)
                if reason in (FinishReason.STOP, FinishReason.LENGTH) and nans == 0:
                    classified.append((observation, "success"))
                elif reason in (
                    FinishReason.STOP,
                    FinishReason.LENGTH,
                    FinishReason.ABORT,
                    FinishReason.ERROR,
                    FinishReason.REPETITION,
                ):
                    classified.append((observation, "failure"))
            if len(terminal) != len({item["request_id"] for item in terminal}):
                raise ValueError("engine output repeats a terminal identity")
        except Exception as exc:
            # Malformed model-output metadata cannot establish an outcome, but
            # does not erase the independent engine-finished fact.
            classified, terminal = [], []
            errors.append(exc)
        for item in feedback:
            local_cached = item.prefill_stats.num_local_cached_tokens
            try:
                state["rpc"](
                    {
                        "op": "engine_first_token",
                        "request_id": item.request_id,
                        "rank": rank,
                        "local_cached_tokens": local_cached,
                    }
                )
            except Exception as exc:
                errors.append(exc)
        for observation, outcome in classified:
            try:
                _terminal_rpc(
                    state,
                    {
                        "op": "engine_terminal",
                        "request_id": observation["request_id"],
                        "rank": rank,
                        "outcome": outcome,
                    },
                    rank,
                    evidence={
                        "source": "EngineCoreOutputs.outputs",
                        "engine_index": rank,
                        **observation,
                    },
                )
            except Exception as exc:
                errors.append(exc)
        if finished:
            try:
                _terminal_rpc(
                    state,
                    {
                        "op": "engine_finished",
                        "rank": rank,
                        "request_ids": sorted(finished),
                    },
                    rank,
                    evidence={
                        "source": "EngineCoreOutputs.finished_requests",
                        "engine_index": rank,
                        "finished_requests": sorted(finished),
                        "terminal_outputs": terminal,
                    },
                )
            except Exception as exc:
                errors.append(exc)
        if errors:
            # Terminal outcomes and physical completion are independent facts.
            # A failed notice must not prevent other notices or load release.
            raise errors[0]
    except Exception as exc:
        # A failed notice must not transform successful model output into a
        # broken AsyncLLM output task. Its reservation remains unconfirmed.
        row = {
            "schema": "cache-checkpoint-engine-terminal-v1",
            "action": "notification_error",
            "valid": False,
            "error_type": type(exc).__name__,
            "reason": "engine_terminal_notification_unconfirmed",
            "recorded_monotonic_ns": time.monotonic_ns(),
        }
        if state is not None:
            try:
                state["trace"].write(row)
                return
            except Exception:
                pass
        print("DSV4_CHECKPOINT_TERMINAL_ERROR " + json.dumps(row), file=sys.stderr)
