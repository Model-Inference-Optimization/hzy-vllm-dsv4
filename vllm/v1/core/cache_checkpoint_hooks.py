# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in engine hooks for exact, verified Full/SWA checkpoint notices.

Copied into a private overlay by ``build_cache_checkpoint_events``. Trusted
engine bootstrap must call configure on the scheduler owner thread before
subscribing. Importing this module never enables publication or changes cache
policy. Trusted diagnostic configuration may enable synchronous local delivery;
no online routing is installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from . import kv_soft_checkpoint
from .cache_checkpoint_publisher import EngineCheckpointPublisher

# The deployed announcement lease is 30 seconds.
LIVE_HEARTBEAT_INTERVAL_S = 5.0


@dataclass(frozen=True)
class _RequestContext:
    block_hashes: object
    token_ids: object


def _state(coordinator):
    managers = coordinator.single_type_managers
    return (
        getattr(managers[0].block_pool, "_soft_checkpoint", None) if managers else None
    )


def configure(
    coordinator,
    rank: int,
    namespace: str | Mapping,
    *,
    block_size: int = 256,
    max_events: int = 4096,
    boot_id: str | None = None,
):
    """Bind trusted rank/identity explicitly; no rank is guessed from a request.

    This source hook currently supports local Full/SWA only. Existing bundles
    without a request-token bridge are not certified by configuring publication.
    The caller obtains snapshot_and_resume before consuming incremental events.
    """
    state = _state(coordinator)
    if state is None:
        raise ValueError("complete-checkpoint state must already be enabled")
    if getattr(state, "_cache_checkpoint_publisher", None) is not None:
        raise ValueError("checkpoint publication is already configured")
    if (
        getattr(coordinator, "enable_partial_hash_hits", False)
        or not coordinator.single_type_managers
        or any(
            type(manager).__name__
            not in ("FullAttentionManager", "SlidingWindowManager")
            or manager.block_pool is not state.pool
            or manager.dcp_world_size != 1
            or manager.pcp_world_size != 1
            for manager in coordinator.single_type_managers
        )
    ):
        raise ValueError("checkpoint notices require one local Full/SWA pool")
    publisher = EngineCheckpointPublisher(
        state,
        rank,
        namespace,
        block_size=block_size,
        max_events=max_events,
        boot_id=boot_id,
    )
    state._cache_checkpoint_publisher = publisher
    return publisher


def _fail(publisher, reason):
    # Notification faults cannot interrupt an allocator mutation half way.
    with suppress(Exception):
        publisher.fail(reason)
    state = publisher.state
    state._cache_checkpoint_trace_error = str(reason)
    trace = getattr(state, "_cache_checkpoint_trace", None)
    if trace is not None:
        with suppress(Exception):
            trace.failed(str(reason))


def _jsonable(value):
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


class _DiagnosticTrace:
    """Synchronous local diagnostic only; never a production event transport."""

    def __init__(
        self, directory, publisher, config_path, config_sha256, *, log_events=True
    ):
        root = Path(directory)
        if not root.is_absolute():
            raise ValueError("checkpoint trace directory must be absolute")
        root.mkdir(mode=0o700, exist_ok=True)
        if root.is_symlink() or root.stat().st_uid != os.geteuid():
            raise ValueError("checkpoint trace root must be owned by the engine user")
        self.directory = root / f"rank-{publisher.rank}"
        self.directory.mkdir(mode=0o700, exist_ok=False)
        self.stream = (
            (self.directory / "events.jsonl").open("x") if log_events else None
        )
        self.publisher = publisher
        self.config_path = str(config_path)
        self.config_sha256 = config_sha256
        self.error = None
        self.live_sink = None
        self.last_live_publication = 0.0
        if os.environ.get("DSV4_CHECKPOINT_SHARED_CONFIG"):
            try:
                from vllm.v1.checkpoint_routing.cache_checkpoint_live import (
                    create_live_sink,
                )

                self.live_sink = create_live_sink(publisher)
            except Exception:
                if self.stream is not None:
                    self.stream.close()
                raise

    def write(self, record_type, value):
        if self.error is not None:
            raise RuntimeError("checkpoint trace already failed")
        if self.stream is None:
            if self.live_sink is not None:
                self.live_sink.publish(record_type, value)
                self.last_live_publication = time.monotonic()
            return
        record = dict(
            schema="cache-checkpoint-diagnostic-trace-v1",
            record_type=record_type,
            wall_time_ns=time.time_ns(),
            monotonic_time_ns=time.monotonic_ns(),
            scope="offline diagnostic; synchronous I/O is included in its costs",
            config_path=self.config_path,
            config_sha256=self.config_sha256,
            **_jsonable(value),
        )
        self.stream.write(
            json.dumps(
                record, ensure_ascii=True, separators=(",", ":"), allow_nan=False
            )
            + "\n"
        )
        self.stream.flush()
        if self.live_sink is not None:
            # Opt-in synchronous local RPC, for the finite shared-state
            # diagnostic only. The same owner commits and forwards notices.
            self.live_sink.publish(record_type, value)
            self.last_live_publication = time.monotonic()

    def failed(self, reason):
        if self.error is not None:
            return
        self.error = reason
        record = dict(
            schema="cache-checkpoint-diagnostic-error-v1",
            wall_time_ns=time.time_ns(),
            monotonic_time_ns=time.monotonic_ns(),
            rank=self.publisher.rank,
            boot_id=self.publisher.boot_id,
            reason=reason,
            trusted=False,
            publisher=self.publisher.inspection(),
        )
        try:
            with (self.directory / "error.json").open("x") as stream:
                json.dump(record, stream, ensure_ascii=True, allow_nan=False)
                stream.write("\n")
        except Exception:
            pass
        with suppress(Exception):
            if self.stream is not None:
                self.stream.close()
        print("DSV4_CHECKPOINT_TRACE_ERROR " + json.dumps(record), file=sys.stderr)


def _flush_trace(state):
    trace = getattr(state, "_cache_checkpoint_trace", None)
    if trace is None or trace.error is not None:
        return
    publisher = state._cache_checkpoint_publisher
    try:
        status = publisher.inspection()
        if status["requires_snapshot"]:
            raise RuntimeError("publisher requires snapshot: " + status["reason"])
        events = publisher.drain()
        status = publisher.inspection()
        if status["requires_snapshot"]:
            raise RuntimeError("publisher requires snapshot: " + status["reason"])
        for event in events:
            trace.write("event", asdict(event))
    except Exception as exc:
        _fail(publisher, f"checkpoint diagnostic write failed: {exc}")


def bootstrap_trace(scheduler, vllm_config):
    """Opt into offline notices using a trusted inherited configuration path.

    The engine patch calls this after constructing its scheduler. Rank comes
    solely from ParallelConfig. Each rank creates a new private directory and
    exclusively writes one JSONL file. Optional shared-state diagnostics add
    synchronous local UDS delivery. The engine owner polls liveness during
    steps and bounded idle waits.
    """
    configured = os.environ.get("DSV4_CHECKPOINT_TRACE_CONFIG")
    if not configured:
        return None
    publisher = None
    try:
        path = Path(configured)
        if not path.is_absolute() or path.is_symlink():
            raise ValueError("checkpoint trace config must be an absolute regular file")
        info = path.stat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o022
        ):
            raise ValueError(
                "checkpoint trace config must be owned and not externally writable"
            )
        data = path.read_bytes()
        record = json.loads(data)
        if (
            not isinstance(record, dict)
            or not {"namespace", "directory", "max_events", "block_size"} <= set(record)
            or set(record)
            - {"namespace", "directory", "max_events", "block_size", "log_events"}
            or type(record.get("log_events", True)) is not bool
            or not isinstance(record["directory"], str)
        ):
            raise ValueError("checkpoint trace config schema differs")
        rank = vllm_config.parallel_config.data_parallel_rank
        coordinator = scheduler.kv_cache_manager.coordinator
        publisher = configure(
            coordinator,
            rank,
            record["namespace"],
            block_size=record["block_size"],
            max_events=record["max_events"],
        )
        trace = _DiagnosticTrace(
            record["directory"],
            publisher,
            path,
            hashlib.sha256(data).hexdigest(),
            log_events=record.get("log_events", True),
        )
        publisher.state._cache_checkpoint_trace = trace
        trace.write("snapshot", asdict(publisher.snapshot_and_resume()))
        return publisher
    except Exception as exc:
        reason = f"checkpoint diagnostic bootstrap failed: {exc}"
        scheduler._cache_checkpoint_trace_error = reason
        if publisher is not None:
            _fail(publisher, reason)
        print(
            "DSV4_CHECKPOINT_TRACE_ERROR "
            + json.dumps(dict(reason=reason, trusted=False)),
            file=sys.stderr,
        )
        return None


def live_heartbeat(publisher):
    """Return an owner-thread poll callback for the live transport."""
    if publisher is None:
        return None
    state = publisher.state
    trace = state._cache_checkpoint_trace
    if trace.live_sink is None:
        return None

    def poll():
        if (
            trace.error is not None
            or time.monotonic() - trace.last_live_publication
            < LIVE_HEARTBEAT_INTERVAL_S
        ):
            return
        try:
            publisher.heartbeat()
            _flush_trace(state)
        except Exception as exc:
            _fail(publisher, f"checkpoint live heartbeat failed: {exc}")

    return poll


def _tokens(request):
    # Tokens alone do not identify embeddings, adapters or cache salts.
    if (
        getattr(request, "lora_request", None) is not None
        or getattr(request, "cache_salt", None) is not None
        or getattr(request, "prompt_embeds", None) is not None
        or getattr(request, "mm_features", None)
        or getattr(request, "_prompt_embeds_per_block_hashes", {})
        or getattr(request, "prompt_is_token_ids", None) is not None
    ):
        return None
    if getattr(request, "prompt_token_ids", None) is None:
        return None
    return getattr(request, "all_token_ids", None)


def lookup(coordinator, request, maximum, *, result=None):
    """Find or register a precomputed hit with a scoped token bridge."""
    state = _state(coordinator)
    publisher = (
        getattr(state, "_cache_checkpoint_publisher", None)
        if state is not None
        else None
    )

    def find_or_register():
        if result is None:
            return coordinator.find_longest_cache_hit(request.block_hashes, maximum)
        kv_soft_checkpoint.register_result(coordinator, request.block_hashes, result)
        return result

    if publisher is None:
        return find_or_register()
    previous = getattr(state, "_cache_checkpoint_context", None)
    try:
        tokens = _tokens(request)
        state._cache_checkpoint_context = (
            _RequestContext(request.block_hashes, tokens)
            if tokens is not None
            else None
        )
    except Exception as exc:
        _fail(publisher, f"request checkpoint binding failed: {exc}")
        state._cache_checkpoint_context = None
    try:
        hit = find_or_register()
    finally:
        state._cache_checkpoint_context = previous
    if getattr(state, "_cache_checkpoint_trace", None) is not None:
        try:
            publisher.heartbeat()
            _flush_trace(state)
        except Exception as exc:
            _fail(publisher, f"checkpoint diagnostic heartbeat failed: {exc}")
    return hit


def registered(coordinator, block_hashes, key, hit, hit_blocks):
    """Called only after the existing proof verifier and register succeeded."""
    state = _state(coordinator)
    publisher = (
        getattr(state, "_cache_checkpoint_publisher", None)
        if state is not None
        else None
    )
    if publisher is None:
        return
    try:
        context = getattr(state, "_cache_checkpoint_context", None)
        if (
            context is None
            or context.block_hashes is not block_hashes
            or len(hit_blocks) != len(coordinator.single_type_managers)
        ):
            return
        publisher.registered(key, hit, context.token_ids)
        _flush_trace(state)
    except Exception as exc:
        _fail(publisher, f"checkpoint registration notice failed: {exc}")


def removed(state, key):
    """Called after the original common drop finished releasing all owners."""
    publisher = getattr(state, "_cache_checkpoint_publisher", None)
    if publisher is not None:
        try:
            publisher.removed(key)
            _flush_trace(state)
        except Exception as exc:
            _fail(publisher, f"checkpoint removal notice failed: {exc}")


def cleared(pool):
    """Called only at successful reset return, after every real hash reset."""
    state = getattr(pool, "_soft_checkpoint", None)
    publisher = (
        getattr(state, "_cache_checkpoint_publisher", None)
        if state is not None
        else None
    )
    if publisher is not None:
        try:
            publisher.cleared()
            _flush_trace(state)
        except Exception as exc:
            _fail(publisher, f"checkpoint clear notice failed: {exc}")
