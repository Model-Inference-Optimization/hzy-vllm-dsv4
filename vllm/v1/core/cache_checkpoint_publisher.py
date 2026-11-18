# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ordered notices for the verified subset of an engine's complete checkpoints.

The engine hooks call this only after their original verification/registration.
An outbox is not a transport: the engine owner must take snapshots and drain
notices at ordered commit points. A consumer must still check liveness and let
the engine resolve the final hit; none of these notices pin cache pages.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import uuid
from array import array
from collections import deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

from .cache_checkpoint_events import Checkpoint, CheckpointEvent


@dataclass(frozen=True)
class CheckpointSnapshot:
    rank: int
    namespace_sha256: str
    boot_id: str
    epoch: int
    seq: int
    bundles: Mapping[str, Checkpoint]


class EngineCheckpointPublisher:
    """One engine owner, with bounded, nonblocking, in-memory delivery.

    Registration without a trustworthy token context is deliberately omitted
    by the hooks. Snapshots cover the announced subset, not every cached block.
    Mutations always consume sequence numbers, including during an overflow.
    Overflow suppresses delivery and heartbeats until a fresh snapshot is cut.
    """

    def __init__(
        self,
        state,
        rank: int,
        namespace: str | Mapping,
        *,
        block_size: int = 256,
        max_events: int = 4096,
        boot_id: str | None = None,
    ):
        for name, value, minimum in (
            ("rank", rank, 0),
            ("block_size", block_size, 1),
            ("max_events", max_events, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(namespace, (str, Mapping)) or not namespace:
            raise ValueError("namespace must be a nonempty trusted string or mapping")
        identity = json.dumps(
            dict(namespace) if isinstance(namespace, Mapping) else namespace,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        boot_id = str(uuid.uuid4()) if boot_id is None else boot_id
        if not isinstance(boot_id, str) or str(uuid.UUID(boot_id)) != boot_id:
            raise ValueError("boot_id must be a canonical UUID")
        if type(state.epoch) is not int or state.epoch < 0:
            raise ValueError("state must have a nonnegative epoch")
        self.state = state
        self.rank = rank
        self.block_size = block_size
        self.max_events = max_events
        self.namespace_sha256 = hashlib.sha256(identity.encode()).hexdigest()
        self.boot_id = boot_id
        self._epoch = state.epoch
        self._seq = 0
        self._owner = threading.get_ident()
        self._bundles: dict[Hashable, tuple[str, Checkpoint]] = {}
        self._outbox: deque[CheckpointEvent] = deque()
        self._requires_snapshot = True
        self._reason = "initial_snapshot_required"
        self._overflows = 0

    def _check_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError(
                "checkpoint publisher must run on its engine owner thread"
            )

    def _check_epoch(self) -> None:
        if self.state.epoch != self._epoch:
            raise ValueError(
                "engine epoch changed without a successful clear notification"
            )

    def _checkpoint(self, hit: int, token_ids: Sequence[int]) -> Checkpoint:
        if type(hit) is not int or hit <= 0 or hit % self.block_size:
            raise ValueError("hit must be a positive aligned raw-token boundary")
        if hit > len(token_ids):
            raise ValueError("hit exceeds finalized request tokens")
        # Match CacheAwareRouter._prefixes exactly, including little-endian
        # uint32 packing and the namespace/parent SHA256 chain. Never use an
        # engine cache key in place of the current request's token content.
        if (
            isinstance(token_ids, array)
            and token_ids.typecode == "I"
            and token_ids.itemsize == 4
        ):
            tokens = token_ids[:hit]
        else:
            tokens = array("I")
            for token in token_ids[:hit]:
                if type(token) is not int or not 0 <= token <= 0xFFFFFFFF:
                    raise ValueError("token IDs must be unsigned 32-bit integers")
                tokens.append(token)
        if sys.byteorder != "little":
            tokens.byteswap()
        data = memoryview(tokens).cast("B")
        parent = bytes.fromhex(self.namespace_sha256)
        step = self.block_size * 4
        for offset in range(0, len(data), step):
            digest = hashlib.sha256(parent)
            digest.update(data[offset : offset + step])
            parent = digest.digest()
        return Checkpoint(hit, parent)

    def _emit(
        self,
        kind: str,
        bundle_id: str | None = None,
        checkpoint: Checkpoint | None = None,
    ) -> CheckpointEvent:
        self._seq += 1
        event = CheckpointEvent(
            self.rank,
            self.namespace_sha256,
            self.boot_id,
            self._epoch,
            self._seq,
            kind,
            bundle_id,
            checkpoint,
            self._seq if kind == "Heartbeat" else None,
        )
        if not self._requires_snapshot:
            if len(self._outbox) == self.max_events:
                self._outbox.clear()
                self._requires_snapshot = True
                self._reason = "outbox_overflow"
                self._overflows += 1
            else:
                self._outbox.append(event)
        return event

    def registered(self, key: Hashable, hit: int, token_ids: Sequence[int]) -> bool:
        """Announce after original all-group proof and state.register succeed."""
        self._check_owner()
        self._check_epoch()
        if key not in self.state.bundles:
            raise ValueError(
                "registration is not present in the engine's complete bundles"
            )
        checkpoint = self._checkpoint(hit, token_ids)
        if key in self._bundles:
            if self._bundles[key][1] != checkpoint:
                raise ValueError("one engine bundle cannot change its token identity")
            return False  # Ordinary LRU refresh; no duplicate Stored.
        bundle_id = uuid.uuid4().hex
        self._bundles[key] = (bundle_id, checkpoint)
        self._emit("Stored", bundle_id, checkpoint)
        return True

    def removed(self, key: Hashable) -> bool:
        """Called after the original unified bundle drop has completed."""
        self._check_owner()
        self._check_epoch()
        if key in self.state.bundles:
            raise ValueError("bundle removal has not committed")
        record = self._bundles.pop(key, None)
        if record is None:
            return False
        self._emit("Removed", record[0])
        return True

    def cleared(self) -> None:
        """Called only at the successful end of the original pool reset."""
        self._check_owner()
        if self.state.epoch != self._epoch + 1 or self.state.bundles:
            raise ValueError("clear requires an empty engine and exactly one new epoch")
        self._epoch = self.state.epoch
        self._bundles.clear()
        self._emit("Cleared")

    def heartbeat(self) -> CheckpointEvent | None:
        """Commit on the same engine thread as mutations, never as a PID probe."""
        self._check_owner()
        if not self._ready_to_deliver():
            return None
        event = self._emit("Heartbeat")
        return None if self._requires_snapshot else event

    def fail(self, reason: str) -> None:
        """Hooks use this on notice errors, without interrupting the allocator."""
        self._check_owner()
        self._bundles.clear()
        self._outbox.clear()
        self._requires_snapshot = True
        self._reason = str(reason)

    def _ready_to_deliver(self) -> bool:
        # Checking the announced subset does not scan the physical pool. A
        # missing mutation hook must not release previously queued Stored or a
        # heartbeat that would refresh those stale confirmations.
        try:
            self._check_epoch()
            if any(key not in self.state.bundles for key in self._bundles):
                raise ValueError(
                    "engine membership changed without a removal notification"
                )
        except Exception as exc:
            self.fail(str(exc))
            return False
        return not self._requires_snapshot

    def snapshot_and_resume(self) -> CheckpointSnapshot:
        """Cut a current snapshot, then enqueue only strictly later notices.

        This method must be invoked by the engine owner. A subscriber consumes
        this snapshot before any later drained events. On delivery failure it
        requests another snapshot rather than replaying an old one.
        """
        self._check_owner()
        if type(self.state.epoch) is not int or self.state.epoch < self._epoch:
            raise ValueError("engine epoch cannot move backwards")
        if self.state.epoch != self._epoch:
            # A missed successful-clear hook cannot carry old content forward.
            self._bundles.clear()
            self._epoch = self.state.epoch
        for key in tuple(self._bundles):
            if key not in self.state.bundles:
                del self._bundles[key]
        bundles = {
            bundle_id: checkpoint for bundle_id, checkpoint in self._bundles.values()
        }
        snapshot = CheckpointSnapshot(
            self.rank,
            self.namespace_sha256,
            self.boot_id,
            self._epoch,
            self._seq,
            bundles,
        )
        self._outbox.clear()
        self._requires_snapshot = False
        self._reason = "ordered_engine_complete_checkpoint_subset"
        return snapshot

    def drain(self) -> tuple[CheckpointEvent, ...]:
        self._check_owner()
        if not self._ready_to_deliver():
            return ()
        result = tuple(self._outbox)
        self._outbox.clear()
        return result

    def inspection(self) -> dict:
        self._check_owner()
        return dict(
            rank=self.rank,
            namespace_sha256=self.namespace_sha256,
            boot_id=self.boot_id,
            epoch=self._epoch,
            seq=self._seq,
            announced_bundles=len(self._bundles),
            pending_events=len(self._outbox),
            requires_snapshot=self._requires_snapshot,
            reason=self._reason,
            overflows=self._overflows,
            max_events=self.max_events,
            scope=(
                "verified engine complete-checkpoint subset; "
                "no transport or page pinning"
            ),
        )
