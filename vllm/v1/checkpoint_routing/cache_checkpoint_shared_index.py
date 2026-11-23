# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shared read-only checkpoint index for a DP group.

Each data-parallel rank owns an independent :class:`CheckpointEventConsumer`.
This module only fans authenticated lifecycle/event calls out to the matching
rank consumer and exposes exact checkpoint matches for a shadow router.  It
never changes ``CacheAwareRouter`` accounting or routing, does not infer
physical residency, and does not implement transport or replay.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence

from vllm.v1.core.cache_checkpoint_events import (
    Checkpoint,
    CheckpointEvent,
    CheckpointEventConsumer,
)


def event_record(event: CheckpointEvent) -> dict:
    """Encode an event without Python's bool/int or bytes/bytearray equality."""
    if type(event) is not CheckpointEvent:
        raise ValueError("expected CheckpointEvent")
    for name in ("rank", "epoch", "seq"):
        value = getattr(event, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"event {name} must be a nonnegative integer")
    if (
        type(event.namespace_sha256) is not str
        or len(event.namespace_sha256) != 64
        or any(c not in "0123456789abcdef" for c in event.namespace_sha256)
    ):
        raise ValueError("event namespace must be a canonical SHA256")
    if type(event.boot_id) is not str or str(uuid.UUID(event.boot_id)) != event.boot_id:
        raise ValueError("event boot_id must be a canonical UUID")
    if type(event.kind) is not str:
        raise ValueError("event kind must be a string")
    if event.bundle_id is not None and (
        type(event.bundle_id) is not str or not event.bundle_id
    ):
        raise ValueError("event bundle_id must be a nonempty string or null")
    checkpoint = event.checkpoint
    if checkpoint is not None and (
        type(checkpoint) is not Checkpoint
        or type(checkpoint.length) is not int
        or checkpoint.length <= 0
        or type(checkpoint.digest) is not bytes
        or len(checkpoint.digest) != 32
    ):
        raise ValueError("invalid event checkpoint")
    if event.watermark_seq is not None and (
        type(event.watermark_seq) is not int or event.watermark_seq < 0
    ):
        raise ValueError("event watermark must be a nonnegative integer or null")
    return {
        "rank": event.rank,
        "namespace_sha256": event.namespace_sha256,
        "boot_id": event.boot_id,
        "epoch": event.epoch,
        "seq": event.seq,
        "kind": event.kind,
        "bundle_id": event.bundle_id,
        "checkpoint": None
        if checkpoint is None
        else {
            "length": checkpoint.length,
            "digest": checkpoint.digest.hex(),
        },
        "watermark_seq": event.watermark_seq,
    }


def event_from_record(record: dict) -> CheckpointEvent:
    """Decode the exact event wire schema; semantic order is checked on apply."""
    keys = {
        "rank",
        "namespace_sha256",
        "boot_id",
        "epoch",
        "seq",
        "kind",
        "bundle_id",
        "checkpoint",
        "watermark_seq",
    }
    if type(record) is not dict or set(record) != keys:
        raise ValueError("event record fields differ from the wire schema")
    checkpoint = record["checkpoint"]
    if checkpoint is not None:
        if type(checkpoint) is not dict or set(checkpoint) != {"length", "digest"}:
            raise ValueError("invalid checkpoint record")
        digest = checkpoint["digest"]
        if (
            type(digest) is not str
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("checkpoint digest must be a canonical SHA256")
        checkpoint = Checkpoint(checkpoint["length"], bytes.fromhex(digest))
    event = CheckpointEvent(**{**record, "checkpoint": checkpoint})
    event_record(event)
    return event


class SharedCheckpointIndex:
    """A fail-closed collection of rank-local checkpoint consumers.

    The namespace and block size are one trusted group-wide binding.  Every
    mutating operation names its rank explicitly (events additionally carry
    their rank and are checked against the selected consumer).  A bad event
    invalidates only that rank; other rank streams remain queryable.
    """

    def __init__(
        self,
        rank_count: int,
        namespace: str | Mapping,
        *,
        block_size: int = 256,
        liveness_timeout_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        dedup_capacity: int = 4096,
    ) -> None:
        if type(rank_count) is not int or rank_count < 1:
            raise ValueError("rank_count must be a positive integer")
        if not isinstance(namespace, (str, Mapping)) or not namespace:
            raise ValueError("namespace must be a nonempty trusted string or mapping")
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if not callable(clock):
            raise ValueError("clock must be callable")
        if type(dedup_capacity) is not int or dedup_capacity < 1:
            raise ValueError("dedup_capacity must be a positive integer")
        self.rank_count = rank_count
        self.block_size = block_size
        # Keep a private immutable-ish reference only for constructing the
        # consumers.  CheckpointEventConsumer canonicalizes the identity.
        self._namespace = (
            dict(namespace) if isinstance(namespace, Mapping) else namespace
        )
        self._consumers = tuple(
            CheckpointEventConsumer(
                rank,
                self._namespace,
                block_size=block_size,
                liveness_timeout_s=liveness_timeout_s,
                clock=clock,
            )
            for rank in range(rank_count)
        )
        self.namespace_sha256 = self._consumers[0].namespace_sha256
        self.dedup_capacity = dedup_capacity
        self._delivered: list[OrderedDict[int, str]] = [
            OrderedDict() for _ in range(rank_count)
        ]
        self._lock = threading.RLock()

    def _consumer(self, rank: int) -> CheckpointEventConsumer:
        if type(rank) is not int or not 0 <= rank < self.rank_count:
            raise ValueError("invalid rank")
        return self._consumers[rank]

    def handoff_boot(self, rank: int, boot_id: str) -> None:
        """Authenticate a replacement worker for one rank."""
        with self._lock:
            self._consumer(rank).handoff_boot(boot_id)
            self._delivered[rank].clear()

    def reinitialize(
        self,
        rank: int,
        *,
        boot_id: str,
        epoch: int,
        seq: int,
        bundles: Mapping,
    ) -> None:
        """Install a freshly fetched authoritative engine snapshot.

        This is a trusted owner API, not a replay endpoint. A transport must
        bind the response to a fresh fetch transaction; retransmitting an old
        snapshot is not a new observation and must not call this method.
        """
        with self._lock:
            self._consumer(rank).reinitialize(
                boot_id=boot_id, epoch=epoch, seq=seq, bundles=bundles
            )
            self._delivered[rank].clear()

    def invalidate(self, rank: int, reason: str) -> None:
        """Withdraw only the affected rank's announcements."""
        with self._lock:
            self._consumer(rank).invalidate(reason)

    def apply(self, event: CheckpointEvent, *, rank: int | None = None) -> bool:
        """Apply once, or return False for an identical retained retransmit.

        The explicit rank, when present, is the authenticated channel binding.
        Bad identities invalidate that channel's rank, never an event-selected
        victim. Duplicates cannot refresh announcement liveness. Events older
        than the bounded dedup window fail closed rather than being assumed
        identical. New boots always pass through lifecycle validation.
        """
        if type(event) is not CheckpointEvent:
            if rank is not None:
                self.invalidate(rank, "expected CheckpointEvent")
            raise ValueError("expected CheckpointEvent")
        target = event.rank if rank is None else rank
        with self._lock:
            consumer = self._consumer(target)
            state = consumer.snapshot()  # Check expiry even for a duplicate.
            try:
                record = event_record(event)
                if event.rank != target:
                    raise ValueError("event rank differs from selected rank")
            except (ValueError, TypeError, AttributeError) as exc:
                consumer.invalidate(str(exc))
                raise ValueError(str(exc)) from exc
            fingerprint = json.dumps(record, sort_keys=True, separators=(",", ":"))
            retained = self._delivered[target]
            if (
                state["trusted"]
                and event.boot_id == state["boot_id"]
                and event.namespace_sha256 == self.namespace_sha256
                and retained.get(event.seq) == fingerprint
            ):
                return False
            # A conflicting duplicate, gap, namespace mismatch, unknown boot or
            # replay outside the window must invalidate via the leaf consumer.
            consumer.apply(event)
            retained[event.seq] = fingerprint
            while len(retained) > self.dedup_capacity:
                retained.popitem(last=False)
            return True

    def longest(self, rank: int, prefixes: Sequence[bytes]) -> int:
        """Return the longest exact announced checkpoint for one rank.

        A rank that is untrusted returns zero through the leaf consumer.  The
        query is read-only: it never updates hints, reservations, or epochs.
        """
        with self._lock:
            return self._consumer(rank).longest(prefixes)

    def longest_by_rank(self, prefixes: Sequence[bytes]) -> tuple[int, ...]:
        """Return one exact longest-match length per rank in rank order."""
        with self._lock:
            return tuple(consumer.longest(prefixes) for consumer in self._consumers)

    def exact_match(self, rank: int, prefixes: Sequence[bytes]) -> int:
        """Alias for the exact longest-match query used by shadow routing."""
        return self.longest(rank, prefixes)

    def exact_matches(self, prefixes: Sequence[bytes]) -> tuple[int, ...]:
        """Alias returning exact longest-match lengths for all ranks."""
        return self.longest_by_rank(prefixes)

    def rank_snapshot(self, rank: int) -> dict:
        """Return one detached rank state, checking its announcement age."""
        with self._lock:
            return self._consumer(rank).snapshot()

    def snapshot(self) -> dict:
        """Return a detached JSON-ready view of all rank states."""
        with self._lock:
            return {
                "rank_count": self.rank_count,
                "block_size": self.block_size,
                "namespace_sha256": self.namespace_sha256,
                "dedup_capacity": self.dedup_capacity,
                "retained_events": [len(records) for records in self._delivered],
                "scope": "one authority object; cross-process sharing requires IPC",
                "ranks": [consumer.snapshot() for consumer in self._consumers],
            }
