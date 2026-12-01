# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""One CPU authority for exact announced-checkpoint queries and recovery.

The caller binds trusted local publisher/lifecycle channels to ranks. An
optional shared router reserves work centrally; the default remains read-only
shadow queries. Local callers must bind real engine-finished and explicit engine
terminal observations. This module does not authenticate those observations or
pin cache pages. Snapshot nonces bind one fresh fetch transaction. Completed
routing receipts are retained for a bounded retry window; in-flight and unknown
outcomes are not expired because engine work may still be active. This is not a
durable recovery protocol.
"""

from __future__ import annotations

import hashlib
import math
import secrets
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from vllm.v1.core.cache_checkpoint_events import LIVENESS_EXPIRED, Checkpoint

from .cache_aware_routing import CacheAwareRouter
from .cache_checkpoint_shared_index import SharedCheckpointIndex, event_from_record

SCOPE = "announced_checkpoint_subset_not_residency"


class CheckpointCoordinator:
    """Callable JSON-ready handler, serialized even without a serial transport."""

    def __init__(
        self,
        index: SharedCheckpointIndex,
        *,
        clock: Callable[[], float] = time.monotonic,
        snapshot_fetch_timeout_s: float = 10.0,
        router: CacheAwareRouter | None = None,
        use_announcements: bool = True,
        completed_receipt_ttl_s: float = 600.0,
        max_completed_receipts: int = 1024,
    ):
        if not isinstance(index, SharedCheckpointIndex):
            raise ValueError("index must be a SharedCheckpointIndex")
        if not callable(clock):
            raise ValueError("clock must be callable")
        if (
            isinstance(snapshot_fetch_timeout_s, bool)
            or not isinstance(snapshot_fetch_timeout_s, (int, float))
            or not math.isfinite(snapshot_fetch_timeout_s)
            or snapshot_fetch_timeout_s <= 0
        ):
            raise ValueError("snapshot_fetch_timeout_s must be positive and finite")
        if type(use_announcements) is not bool:
            raise ValueError("use_announcements must be bool")
        if (
            isinstance(completed_receipt_ttl_s, bool)
            or not isinstance(completed_receipt_ttl_s, (int, float))
            or not math.isfinite(completed_receipt_ttl_s)
            or completed_receipt_ttl_s <= 0
        ):
            raise ValueError("completed_receipt_ttl_s must be positive and finite")
        if type(max_completed_receipts) is not int or max_completed_receipts <= 0:
            raise ValueError("max_completed_receipts must be a positive integer")
        if router is not None and (
            not isinstance(router, CacheAwareRouter)
            or router.rank_count != index.rank_count
            or router.block_size != index.block_size
            or router.snapshot()["namespace_sha256"] != index.namespace_sha256
        ):
            raise ValueError("router differs from trusted index binding")
        self.index = index
        self.router = router
        self.use_announcements = use_announcements
        self._clock = clock
        self.snapshot_fetch_timeout_s = float(snapshot_fetch_timeout_s)
        self.completed_receipt_ttl_s = float(completed_receipt_ttl_s)
        self.max_completed_receipts = max_completed_receipts
        self._last_clock: float | None = None
        self._pending: dict[int, tuple[str, float]] = {}
        # Unknown/in-flight tickets stay until both terminal and finished facts arrive.
        self._requests: dict[str, dict] = {}
        self._completed_requests: OrderedDict[str, float] = OrderedDict()
        self._publication: list[dict[str, Any]] = [
            {
                "rank": rank,
                "events_applied": 0,
                "snapshots_installed": 0,
                "event_errors": 0,
                "liveness_rejections": 0,
                "other_event_errors": 0,
                "last_event_error": None,
            }
            for rank in range(index.rank_count)
        ]
        self._lock = threading.RLock()

    @staticmethod
    def _fields(request: dict, fields: set[str]) -> None:
        if set(request) != {"op"} | fields:
            raise ValueError("request fields differ from the operation schema")

    def _rank(self, rank: object) -> int:
        if type(rank) is not int or not 0 <= rank < self.index.rank_count:
            raise ValueError("invalid rank")
        return rank

    def _now(self) -> float:
        try:
            value = self._clock()
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError("clock must return a finite nonnegative number")
            value = float(value)
            if self._last_clock is not None and value < self._last_clock:
                raise ValueError("clock moved backwards")
        except Exception as exc:
            self._pending.clear()
            for rank in range(self.index.rank_count):
                self.index.invalidate(rank, "coordinator clock failed")
            raise ValueError(f"coordinator clock failed: {exc}") from exc
        self._last_clock = value
        return value

    @staticmethod
    def _digest(value: str) -> bytes:
        if (
            type(value) is not str
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError("digest must be a canonical lowercase SHA256")
        return bytes.fromhex(value)

    def _bound_input(self, request: dict) -> tuple[int, tuple[bytes, ...]]:
        if (
            type(request["namespace_sha256"]) is not str
            or request["namespace_sha256"] != self.index.namespace_sha256
        ):
            raise ValueError("query namespace differs from trusted binding")
        if (
            type(request["block_size"]) is not int
            or request["block_size"] != self.index.block_size
        ):
            raise ValueError("query block_size differs from trusted binding")
        if type(request["request_id"]) is not str or not request["request_id"]:
            raise ValueError("request_id must be a nonempty string")
        count = request["prompt_tokens"]
        if type(count) is not int or count <= 0:
            raise ValueError("prompt_tokens must be a positive integer")
        prefixes = request["prefixes"]
        if (
            type(prefixes) is not list
            or len(prefixes) != count // self.index.block_size
        ):
            raise ValueError("prefix count must equal prompt_tokens // block_size")
        digests = tuple(self._digest(value) for value in prefixes)
        return count, digests

    def _query(self, request: dict, now: float) -> dict:
        self._fields(
            request,
            {
                "namespace_sha256",
                "block_size",
                "request_id",
                "prompt_tokens",
                "actual_rank",
                "prefixes",
            },
        )
        _, digests = self._bound_input(request)
        if request["actual_rank"] is not None:
            self._rank(request["actual_rank"])
        matches = self.index.exact_matches(digests)
        ranks = self.index.snapshot()["ranks"]
        return {
            "exact_matches": [
                match if rank["trusted"] else 0 for match, rank in zip(matches, ranks)
            ],
            "ranks": ranks,
            "scope": SCOPE,
            "query_received_monotonic_ns": int(now * 1_000_000_000),
        }

    def _router(self) -> CacheAwareRouter:
        if self.router is None:
            raise ValueError("central routing is not configured")
        return self.router

    def _request(self, request_id: str) -> dict:
        self._router()
        if type(request_id) is not str or not request_id:
            raise ValueError("request_id must be a nonempty string")
        if request_id not in self._requests:
            raise ValueError("unknown routing request_id")
        return self._requests[request_id]

    def _prune_completed(self, now: float) -> None:
        while self._completed_requests:
            request_id, completed_at = next(iter(self._completed_requests.items()))
            expired = now - completed_at >= self.completed_receipt_ttl_s
            over_limit = len(self._completed_requests) > self.max_completed_receipts
            if not expired and not over_limit:
                break
            self._completed_requests.popitem(last=False)
            self._requests.pop(request_id, None)

    @staticmethod
    def _status(request_id: str, record: dict, *, idempotent: bool) -> dict:
        result = asdict(record["decision"])
        for name in (
            "candidate_matches",
            "historical_matches",
            "announced_matches",
            "loads_before",
            "loads_after",
        ):
            result[name] = list(result[name])
        return {
            **result,
            "request_id": request_id,
            "idempotent": idempotent,
            "submission_state": record["submission_state"],
            "engine_finished": record["engine_finished"],
            "request_success": record["request_success"],
            "terminal_outcome": record["terminal_outcome"],
            "history_registered": record["history_registered"],
        }

    @staticmethod
    def _input_binding(count: int, prefixes: tuple[bytes, ...]) -> tuple[int, bytes]:
        """Bind the whole validated block-summary vector without retaining it.

        Fixed-size 32-byte elements make their concatenation unambiguous. This
        relies on SHA256 collision resistance, like the prefix index itself.
        Count remains separate: partial trailing tokens were never represented
        by the block summaries, and different counts must still conflict.
        """
        digest = hashlib.sha256(b"cache-checkpoint-routing-binding-v1\0")
        for prefix in prefixes:
            digest.update(prefix)
        return count, digest.digest()

    def _route_reserve(self, request: dict) -> dict:
        self._fields(
            request,
            {
                "namespace_sha256",
                "block_size",
                "request_id",
                "prompt_tokens",
                "prefixes",
            },
        )
        router = self._router()
        count, prefixes = self._bound_input(request)
        binding = self._input_binding(count, prefixes)
        request_id = request["request_id"]
        if request_id in self._requests:
            record = self._requests[request_id]
            if record["binding"] != binding:
                raise ValueError("request_id conflicts with its reserved content")
            return self._status(request_id, record, idempotent=True)
        announcements = (
            self.index.exact_matches(prefixes) if self.use_announcements else None
        )
        decision = router.reserve(
            count, prefixes, announcements=announcements, request_id=request_id
        )
        record = {
            "binding": binding,
            "decision": decision,
            "submission_state": "reserved",
            "engine_finished": False,
            "request_success": False,
            "terminal_outcome": None,
            "history_finalized": False,
            "history_registered": False,
        }
        self._requests[request_id] = record
        return self._status(request_id, record, idempotent=False)

    def _maybe_history(self, request_id: str, record: dict, now: float) -> None:
        if (
            record["engine_finished"]
            and record["terminal_outcome"] is not None
            and not record["history_finalized"]
        ):
            if record["terminal_outcome"] == "success":
                record["history_registered"] = self._router().confirm_success(
                    record["decision"].reservation
                )
            else:
                self._router().confirm_failure(record["decision"].reservation)
            record["history_finalized"] = True
            self._completed_requests[request_id] = now
            self._prune_completed(now)

    def _submission_update(self, request: dict) -> dict:
        self._fields(request, {"request_id", "state"})
        state = request["state"]
        if type(state) is not str or state not in ("submitted", "uncertain"):
            raise ValueError("submission state must be submitted or uncertain")
        record = self._request(request["request_id"])
        duplicate = record["submission_state"] == state
        record["submission_state"] = state
        return self._status(request["request_id"], record, idempotent=duplicate)

    def _engine_finished(self, request: dict, now: float) -> dict:
        self._fields(request, {"rank", "request_ids"})
        router = self._router()
        rank = self._rank(request["rank"])
        request_ids = request["request_ids"]
        if (
            type(request_ids) is not list
            or any(type(value) is not str or not value for value in request_ids)
            or len(set(request_ids)) != len(request_ids)
        ):
            raise ValueError("request_ids must be a list of distinct nonempty strings")
        # Validate the whole batch before releasing anything.
        records = [self._request(request_id) for request_id in request_ids]
        if any(record["decision"].rank != rank for record in records):
            raise ValueError("finished rank differs from reserved rank")
        finished, duplicates = [], []
        for request_id, record in zip(request_ids, records):
            if record["engine_finished"]:
                duplicates.append(request_id)
                continue
            router.release(record["decision"].reservation)
            record["engine_finished"] = True
            self._maybe_history(request_id, record, now)
            finished.append(request_id)
        return {
            "rank": rank,
            "finished_request_ids": finished,
            "duplicate_request_ids": duplicates,
        }

    def _set_terminal(self, request_id: str, outcome: str, now: float) -> dict:
        record = self._request(request_id)
        previous = record["terminal_outcome"]
        if previous is not None and previous != outcome:
            raise ValueError("engine terminal outcome conflicts with prior observation")
        record["terminal_outcome"] = outcome
        record["request_success"] = outcome == "success"
        self._maybe_history(request_id, record, now)
        return self._status(request_id, record, idempotent=previous == outcome)

    def _engine_first_token(self, request: dict) -> dict:
        self._fields(request, {"request_id", "rank", "local_cached_tokens"})
        rank = self._rank(request["rank"])
        record = self._request(request["request_id"])
        decision = record["decision"]
        cached = request["local_cached_tokens"]
        if rank != decision.rank or type(cached) is not int or cached < 0:
            raise ValueError("Invalid first-token feedback")
        first_token = getattr(self._router(), "first_token", None)
        if first_token is None:
            raise ValueError("First-token feedback requires workload routing")
        return {"registered": first_token(decision.reservation, cached)}

    def _engine_terminal(self, request: dict, now: float) -> dict:
        # Trusted lifecycle caller classifies actual engine reason and NaNs.
        # Failure alone is not proof that engine work has stopped.
        self._fields(request, {"request_id", "rank", "outcome"})
        rank = self._rank(request["rank"])
        outcome = request["outcome"]
        if type(outcome) is not str or outcome not in ("success", "failure"):
            raise ValueError("engine terminal outcome must be success or failure")
        record = self._request(request["request_id"])
        if record["decision"].rank != rank:
            raise ValueError("terminal rank differs from reserved rank")
        return self._set_terminal(request["request_id"], outcome, now)

    def _request_success(self, request: dict, now: float) -> dict:
        """Compatibility operation for trusted legacy success observers."""
        self._fields(request, {"request_id"})
        return self._set_terminal(request["request_id"], "success", now)

    def _event(self, request: dict, now: float) -> dict:
        rank = self._rank(request.get("rank"))
        previous = self.index.rank_snapshot(rank)
        publication = self._publication[rank]
        event = None
        try:
            self._fields(request, {"rank", "event_record"})
            event = event_from_record(request["event_record"])
            applied = self.index.apply(event, rank=rank)
            if applied and event.kind == "Cleared" and self.router is not None:
                self.router.reset_rank(rank)
        except (ValueError, TypeError, AttributeError) as exc:
            publication["event_errors"] += 1
            expired = (
                event is not None
                and previous["reason"] == LIVENESS_EXPIRED
                and str(exc) == "stream untrusted; authoritative reinitialize required"
                and event.boot_id == previous["boot_id"]
                and event.seq == previous["seq"] + 1
                and event.epoch == previous["epoch"] + (event.kind == "Cleared")
            )
            category = "liveness_rejections" if expired else "other_event_errors"
            publication[category] += 1
            wire = request.get("event_record")
            publication["last_event_error"] = {
                "message": str(exc)[:1024],
                "category": category,
                "prior_reason": previous["reason"][:1024],
                "prior_trusted": previous["trusted"],
                "prior_seq": previous["seq"],
                "event_seq": wire.get("seq")
                if type(wire) is dict and type(wire.get("seq")) is int
                else None,
                "received_monotonic_ns": int(now * 1_000_000_000),
            }
            self._pending.pop(rank, None)
            self.index.invalidate(rank, f"event rejected: {exc}")
            raise ValueError(str(exc)) from exc
        if applied:
            publication["events_applied"] += 1
        return {"applied": applied}

    def _snapshot(self, rank: int, snapshot: dict) -> dict:
        fields = {"rank", "namespace_sha256", "boot_id", "epoch", "seq", "bundles"}
        if type(snapshot) is not dict or set(snapshot) != fields:
            raise ValueError("snapshot fields differ from the wire schema")
        if type(snapshot["rank"]) is not int or snapshot["rank"] != rank:
            raise ValueError("snapshot rank differs from trusted channel")
        if (
            type(snapshot["namespace_sha256"]) is not str
            or snapshot["namespace_sha256"] != self.index.namespace_sha256
        ):
            raise ValueError("snapshot namespace differs from trusted binding")
        boot = snapshot["boot_id"]
        if type(boot) is not str or str(uuid.UUID(boot)) != boot:
            raise ValueError("snapshot boot_id must be a canonical UUID")
        for name in ("epoch", "seq"):
            if type(snapshot[name]) is not int or snapshot[name] < 0:
                raise ValueError(f"snapshot {name} must be a nonnegative integer")
        if type(snapshot["bundles"]) is not dict:
            raise ValueError("snapshot bundles must be an object")
        bundles = {}
        for bundle_id, checkpoint in snapshot["bundles"].items():
            if type(bundle_id) is not str or not bundle_id:
                raise ValueError("snapshot bundle_id must be a nonempty string")
            if type(checkpoint) is not dict or set(checkpoint) != {"length", "digest"}:
                raise ValueError("invalid snapshot checkpoint record")
            length = checkpoint["length"]
            if type(length) is not int or length <= 0 or length % self.index.block_size:
                raise ValueError(
                    "snapshot checkpoint length must be positive and aligned"
                )
            bundles[bundle_id] = Checkpoint(length, self._digest(checkpoint["digest"]))
        return {
            "boot_id": boot,
            "epoch": snapshot["epoch"],
            "seq": snapshot["seq"],
            "bundles": bundles,
        }

    def __call__(self, request: dict) -> dict:
        with self._lock:
            if type(request) is not dict or type(request.get("op")) is not str:
                raise ValueError("request must be an object with an operation")
            op = request["op"]
            if op not in {
                "query",
                "event",
                "begin_snapshot",
                "install_snapshot",
                "handoff",
                "invalidate",
                "inspect",
                "inspect_ranks",
                "inspect_requests",
                "route_reserve",
                "submission_update",
                "engine_finished",
                "request_success",
                "engine_terminal",
                "engine_first_token",
                "reset_rank",
            }:
                raise ValueError("unknown coordinator operation")
            now = self._now()
            self._prune_completed(now)
            if op == "query":
                return self._query(request, now)
            if op == "route_reserve":
                return self._route_reserve(request)
            if op == "submission_update":
                return self._submission_update(request)
            if op == "engine_finished":
                return self._engine_finished(request, now)
            if op == "engine_first_token":
                return self._engine_first_token(request)
            if op == "engine_terminal":
                return self._engine_terminal(request, now)
            if op == "request_success":
                return self._request_success(request, now)
            if op == "reset_rank":
                self._fields(request, {"rank"})
                rank = self._rank(request["rank"])
                self._router().reset_rank(rank)
                self._pending.pop(rank, None)
                self.index.invalidate(rank, "explicit cache reset")
                return {"reset": True, "rank": rank}
            if op == "event":
                return self._event(request, now)
            if op == "begin_snapshot":
                self._fields(request, {"rank"})
                rank = self._rank(request["rank"])
                self.index.invalidate(
                    rank, "fresh authoritative snapshot fetch pending"
                )
                nonce = secrets.token_hex(32)
                deadline = now + self.snapshot_fetch_timeout_s
                self._pending[rank] = (nonce, deadline)
                return {
                    "rank": rank,
                    "nonce": nonce,
                    "expires_monotonic_ns": int(deadline * 1_000_000_000),
                }
            if op == "install_snapshot":
                self._fields(request, {"rank", "nonce", "snapshot"})
                rank = self._rank(request["rank"])
                nonce = request["nonce"]
                pending = self._pending.get(rank)
                if (
                    type(nonce) is not str
                    or pending is None
                    or len(nonce) != 64
                    or any(char not in "0123456789abcdef" for char in nonce)
                    or not secrets.compare_digest(nonce, pending[0])
                ):
                    raise ValueError("unknown or already consumed snapshot nonce")
                del self._pending[rank]
                if now >= pending[1]:
                    raise ValueError("snapshot nonce expired")
                try:
                    decoded = self._snapshot(rank, request["snapshot"])
                    previous = self.index.snapshot()["ranks"][rank]
                    self.index.reinitialize(rank, **decoded)
                    if (
                        self.router is not None
                        and previous["boot_id"] is not None
                        and (
                            previous["boot_id"] != decoded["boot_id"]
                            or previous["epoch"] != decoded["epoch"]
                        )
                    ):
                        self.router.reset_rank(rank)
                except (ValueError, TypeError, AttributeError) as exc:
                    self.index.invalidate(rank, f"snapshot rejected: {exc}")
                    raise ValueError(str(exc)) from exc
                self._publication[rank]["snapshots_installed"] += 1
                return {"installed": True, "rank": rank}
            if op == "handoff":
                self._fields(request, {"rank", "boot_id"})
                rank = self._rank(request["rank"])
                self._pending.pop(rank, None)
                self.index.handoff_boot(rank, request["boot_id"])
                if self.router is not None:
                    self.router.reset_rank(rank)
                return {"handed_off": True, "rank": rank}
            if op == "invalidate":
                self._fields(request, {"rank", "reason"})
                rank = self._rank(request["rank"])
                self.index.invalidate(rank, request["reason"])
                self._pending.pop(rank, None)
                return {"invalidated": True, "rank": rank}
            requested_ids = None
            if op == "inspect_requests":
                self._fields(request, {"request_ids"})
                requested_ids = request["request_ids"]
                if (
                    type(requested_ids) is not list
                    or not requested_ids
                    or len(requested_ids) > 1024
                    or any(
                        type(value) is not str or not value for value in requested_ids
                    )
                    or len(set(requested_ids)) != len(requested_ids)
                ):
                    raise ValueError("request_ids must be unique nonempty strings")
            else:
                self._fields(request, set())
            result = {
                **self.index.snapshot(),
                "scope": SCOPE,
                "pending_snapshot_ranks": sorted(self._pending),
                "received_monotonic_ns": int(now * 1_000_000_000),
                "publication": [
                    {
                        **row,
                        "last_event_error": (
                            dict(row["last_event_error"])
                            if row["last_event_error"] is not None
                            else None
                        ),
                    }
                    for row in self._publication
                ],
            }
            # Recovery only needs the bounded rank summary. Keep the complete
            # diagnostic ledger on inspect, out of publisher RPC responses.
            if op == "inspect_ranks":
                result["receipt_counts"] = {
                    "total": len(self._requests),
                    "completed": len(self._completed_requests),
                    "pending": len(self._requests) - len(self._completed_requests),
                    "retention_s": self.completed_receipt_ttl_s,
                    "completed_limit": self.max_completed_receipts,
                }
                return result
            if self.router is not None:
                states = {
                    request_id: {
                        "rank": row["decision"].rank,
                        "reservation": row["decision"].reservation,
                        "submission_state": row["submission_state"],
                        "engine_finished": row["engine_finished"],
                        "request_success": row["request_success"],
                        "terminal_outcome": row["terminal_outcome"],
                        "history_finalized": row["history_finalized"],
                        "history_registered": row["history_registered"],
                    }
                    for request_id, row in self._requests.items()
                }
                if requested_ids is not None:
                    states = {
                        request_id: state
                        for request_id, state in states.items()
                        if any(
                            request_id.removeprefix("chatcmpl-").removeprefix("cmpl-")
                            == wire_id
                            or request_id.removeprefix("chatcmpl-")
                            .removeprefix("cmpl-")
                            .startswith(wire_id + "-")
                            for wire_id in requested_ids
                        )
                    }
                    matched: set[str] = set()
                    for request_id in states:
                        request_key = request_id.removeprefix("chatcmpl-").removeprefix(
                            "cmpl-"
                        )
                        matched.update(
                            wire_id
                            for wire_id in requested_ids
                            if request_key == wire_id
                            or request_key.startswith(wire_id + "-")
                        )
                    if matched != set(requested_ids):
                        raise ValueError("request_ids contain unknown routing receipts")
                result["routing"] = {
                    **self.router.snapshot(),
                    "request_states": states,
                    "pending_request_ids": sorted(
                        request_id
                        for request_id, row in states.items()
                        if not row["engine_finished"]
                    ),
                    # Legacy name: includes only unknown outcomes, not known failures.
                    "awaiting_success_request_ids": sorted(
                        request_id
                        for request_id, row in states.items()
                        if row["engine_finished"] and row["terminal_outcome"] is None
                    ),
                }
                result["routing_request_states"] = states
            return result
