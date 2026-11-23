# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU prototype for verified complete-checkpoint announcements.

Not connected to an engine or router. The caller must authenticate the event
source and bind rank/namespace from trusted configuration, and must provide an
authoritative complete snapshot to reinitialize after any stream uncertainty.
Full cache blocks alone are not proof of a recoverable checkpoint.

Optional liveness bounds the age of received announcements, not time spent
queued before receipt, and does not pin engine cache pages. Heartbeats must be
committed by the same ordered producer as cache changes, never a separate
process-alive probe. This remains a CPU prototype, not end-to-end integration.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

LIVENESS_EXPIRED = "announcement liveness expired; authoritative reinitialize required"


@dataclass(frozen=True)
class Checkpoint:
    length: int
    digest: bytes


@dataclass(frozen=True)
class CheckpointEvent:
    rank: int
    namespace_sha256: str
    boot_id: str
    epoch: int
    seq: int
    kind: str
    bundle_id: str | None = None
    checkpoint: Checkpoint | None = None
    watermark_seq: int | None = None


class CheckpointEventConsumer:
    """One trusted rank/namespace; exact checkpoint membership only.

    Sequences increase by one across epochs within a boot. Cleared is the only
    incremental event that advances epoch (by exactly one). Every duplicate,
    including an identical replay, invalidates the stream: this prototype
    deliberately does not promise delivery deduplication. Calls are atomic;
    producers must deliver each rank's stream in sequence order.

    Heartbeat's watermark_seq is the producer's committed sequence including
    that Heartbeat itself. It consumes one sequence and cannot advance epoch.
    With liveness enabled, only an authoritative snapshot or a valid in-order
    event refreshes the receiver's deadline. Expiry requires a new snapshot;
    an event arriving late cannot restore trust. No background timer runs.
    """

    def __init__(
        self,
        rank: int,
        namespace: str | Mapping,
        *,
        block_size: int = 256,
        liveness_timeout_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if type(rank) is not int or rank < 0:
            raise ValueError("rank must be a nonnegative integer")
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if not isinstance(namespace, (str, Mapping)) or not namespace:
            raise ValueError("namespace must be a nonempty trusted string or mapping")
        if liveness_timeout_s is not None:
            liveness_timeout_s = self._finite_time(
                liveness_timeout_s, "liveness_timeout_s"
            )
            if liveness_timeout_s <= 0:
                raise ValueError("liveness_timeout_s must be positive")
        if not callable(clock):
            raise ValueError("clock must be callable")
        identity = json.dumps(
            dict(namespace) if isinstance(namespace, Mapping) else namespace,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self.rank = rank
        self.block_size = block_size
        self.namespace_sha256 = hashlib.sha256(identity.encode()).hexdigest()
        self._boot_id: str | None = None
        self._retired_boots: set[str] = set()
        self._epoch = 0
        self._seq = 0
        self._seen_seq = 0
        self._seen_epoch = 0
        self._observed: dict[str, tuple[int, int]] = {}
        self._requires_handoff = False
        self._bundles: dict[str, Checkpoint] = {}
        self._owners: Counter[Checkpoint] = Counter()
        self._trusted = False
        self._reason = "requires_authoritative_snapshot"
        self._liveness_timeout_s = liveness_timeout_s
        self._clock = clock
        self._last_clock: float | None = None
        self._last_announcement: float | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _finite_time(value: float, name: str) -> float:
        try:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError
        except (ValueError, OverflowError):
            raise ValueError(f"{name} must be a finite nonnegative number") from None
        return value

    def _check_liveness(self) -> float | None:
        """Caller holds the lock. A failed clock cannot leave confirmed data."""
        if self._liveness_timeout_s is None:
            return None
        try:
            now = self._finite_time(self._clock(), "clock")
            if self._last_clock is not None and now < self._last_clock:
                raise ValueError("clock moved backwards")
        except Exception as exc:
            self._invalidate(f"liveness clock failed: {exc}")
            raise ValueError(self._reason) from exc
        self._last_clock = now
        if (
            self._trusted
            and self._last_announcement is not None
            and now - self._last_announcement >= self._liveness_timeout_s
        ):
            self._invalidate(LIVENESS_EXPIRED)
        return now

    @staticmethod
    def _integer(value: object, name: str) -> None:
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    @staticmethod
    def _boot(value: str) -> None:
        if not isinstance(value, str) or str(uuid.UUID(value)) != value:
            raise ValueError("boot_id must be a canonical UUID")

    @staticmethod
    def _bundle(value: object) -> None:
        if not isinstance(value, str) or not value:
            raise ValueError("bundle_id must be a nonempty string")

    def _checkpoint(self, value: object) -> None:
        if (
            type(value) is not Checkpoint
            or type(value.length) is not int
            or value.length <= 0
            or value.length % self.block_size
            or type(value.digest) is not bytes
            or len(value.digest) != 32
        ):
            raise ValueError(
                "checkpoint requires an aligned positive length and 32-byte digest"
            )

    def _invalidate(self, reason: str) -> None:
        self._bundles.clear()
        self._owners.clear()
        self._trusted = False
        self._reason = reason
        self._last_announcement = None

    def invalidate(self, reason: str) -> None:
        """Withdraw confirmations after a caller-observed transport failure.

        Stream watermarks and lifecycle bindings survive. Ordinary events
        cannot restore trust; the owner must fetch a fresh engine snapshot.
        """
        if type(reason) is not str or not reason:
            raise ValueError("invalidation requires a nonempty reason")
        with self._lock:
            self._invalidate(reason)

    def handoff_boot(self, boot_id: str) -> None:
        """Bind a new boot using authenticated worker lifecycle control.

        Only the lifecycle controller that confirms the old worker has stopped
        and authenticates the replacement rank/namespace/boot may call this.
        An event UUID cannot establish temporal order. An unknown UUID therefore
        retires the current boot conservatively and requires this handoff, even
        if that unknown announcement could have been delayed. A handoff never
        restores hints; a fresh complete snapshot is still required.
        """
        with self._lock:
            try:
                self._check_liveness()
                self._boot(boot_id)
                if boot_id in self._retired_boots:
                    raise ValueError("retired boot cannot be handed off")
                if boot_id == self._boot_id:
                    raise ValueError("handoff requires a replacement boot")
            except (ValueError, TypeError, AttributeError) as exc:
                self._invalidate(str(exc))
                raise ValueError(str(exc)) from exc
            if self._boot_id is not None:
                self._retired_boots.add(self._boot_id)
            self._boot_id = boot_id
            self._epoch = self._seq = 0
            self._seen_epoch, self._seen_seq = self._observed.get(boot_id, (0, 0))
            self._requires_handoff = False
            self._invalidate("handoff requires_authoritative_snapshot")

    def reinitialize(
        self, *, boot_id: str, epoch: int, seq: int, bundles: Mapping[str, Checkpoint]
    ) -> None:
        """Replace from a trusted complete snapshot, never an ordinary event.

        The snapshot covers the producer's announced, verified checkpoint
        subset. An empty mapping certifies no announced checkpoint, not an
        empty physical KV pool. Same-boot snapshots cannot precede an observed
        sequence or epoch. A new boot
        requires authenticated handoff_boot first (except initial bootstrap).
        Retired boot identities cannot be used again. A saved consumer
        inspection is not proof of current engine state.
        """
        with self._lock:
            try:
                now = self._check_liveness()
                self._boot(boot_id)
                self._integer(epoch, "epoch")
                self._integer(seq, "seq")
                if boot_id in self._retired_boots:
                    raise ValueError("retired boot cannot be reinitialized")
                if self._requires_handoff or (
                    self._boot_id is not None and boot_id != self._boot_id
                ):
                    raise ValueError("authenticated boot handoff required")
                if boot_id == self._boot_id and (
                    seq < self._seen_seq or epoch < self._seen_epoch
                ):
                    raise ValueError("snapshot would roll back the current boot")
                if not isinstance(bundles, Mapping):
                    raise ValueError("snapshot bundles must be a mapping")
                replacement = dict(bundles)
                for bundle_id, checkpoint in replacement.items():
                    self._bundle(bundle_id)
                    self._checkpoint(checkpoint)
            except (ValueError, TypeError, AttributeError) as exc:
                self._invalidate(str(exc))
                raise ValueError(str(exc)) from exc
            self._boot_id = boot_id
            self._epoch = self._seen_epoch = epoch
            self._seq = self._seen_seq = seq
            self._observed[boot_id] = (epoch, seq)
            self._bundles = replacement
            self._owners = Counter(replacement.values())
            self._trusted = True
            self._reason = "verified_complete_checkpoint_announcements"
            self._last_announcement = now

    def apply(self, event: CheckpointEvent) -> None:
        """Apply one authenticated announcement; any error fails this rank closed."""
        with self._lock:
            try:
                if type(event) is not CheckpointEvent:
                    raise ValueError("expected CheckpointEvent")
                if type(event.rank) is not int or event.rank != self.rank:
                    raise ValueError("event rank differs from trusted binding")
                if event.namespace_sha256 != self.namespace_sha256:
                    raise ValueError("event namespace differs from trusted binding")
                self._boot(event.boot_id)
                self._integer(event.epoch, "epoch")
                self._integer(event.seq, "seq")
                if event.kind == "Heartbeat":
                    self._integer(event.watermark_seq, "watermark_seq")
                    if event.watermark_seq != event.seq:
                        raise ValueError(
                            "Heartbeat watermark must equal its committed sequence"
                        )
                elif event.watermark_seq is not None:
                    raise ValueError("only Heartbeat can contain a watermark")
                if event.kind == "Stored":
                    self._bundle(event.bundle_id)
                    self._checkpoint(event.checkpoint)
                elif event.kind == "Removed":
                    self._bundle(event.bundle_id)
                    if event.checkpoint is not None:
                        raise ValueError("Removed cannot contain a checkpoint")
                elif event.kind in ("Cleared", "Heartbeat"):
                    if event.bundle_id is not None or event.checkpoint is not None:
                        raise ValueError(
                            f"{event.kind} cannot contain a bundle or checkpoint"
                        )
                else:
                    raise ValueError("unknown checkpoint event kind")
                if event.boot_id in self._retired_boots:
                    raise ValueError("event boot differs: retired boot")
                seen_epoch, seen_seq = self._observed.get(event.boot_id, (0, 0))
                self._observed[event.boot_id] = (
                    max(seen_epoch, event.epoch),
                    max(seen_seq, event.seq),
                )
                if event.boot_id != self._boot_id:
                    if self._boot_id is not None:
                        self._retired_boots.add(self._boot_id)
                    self._requires_handoff = True
                    raise ValueError(
                        "event boot differs; authenticated handoff required"
                    )
                self._seen_epoch, self._seen_seq = self._observed[event.boot_id]
                now = self._check_liveness()
                if not self._trusted:
                    raise ValueError(
                        "stream untrusted; authoritative reinitialize required"
                    )
                if event.seq != self._seq + 1:
                    raise ValueError("event sequence gap, replay or out of order")
                expected_epoch = self._epoch + (1 if event.kind == "Cleared" else 0)
                if event.epoch != expected_epoch:
                    raise ValueError("event epoch out of order")
                if event.kind == "Stored":
                    assert event.bundle_id is not None and event.checkpoint is not None
                    if event.bundle_id in self._bundles:
                        raise ValueError("bundle already stored")
                    self._bundles[event.bundle_id] = event.checkpoint
                    self._owners[event.checkpoint] += 1
                elif event.kind == "Removed":
                    assert event.bundle_id is not None
                    if event.bundle_id not in self._bundles:
                        raise ValueError(
                            "Removed requires one existing bundle and no checkpoint"
                        )
                    checkpoint = self._bundles.pop(event.bundle_id)
                    self._owners[checkpoint] -= 1
                    if self._owners[checkpoint] == 0:
                        del self._owners[checkpoint]
                elif event.kind == "Cleared":
                    self._bundles.clear()
                    self._owners.clear()
                self._epoch, self._seq = event.epoch, event.seq
                self._last_announcement = now
            except (ValueError, TypeError, AttributeError) as exc:
                self._invalidate(str(exc))
                raise ValueError(str(exc)) from exc

    def longest(self, prefixes: Sequence[bytes]) -> int:
        """Return the longest exact checkpoint in router._prefixes digests.

        Prefixes must use the same trusted namespace and block size; callers
        supply digests of the current tokens, not preselected historical keys.
        A missing ancestor does not invalidate a separately announced descendant.
        """
        prefixes = tuple(prefixes)
        if any(type(digest) is not bytes or len(digest) != 32 for digest in prefixes):
            raise ValueError("prefixes must contain 32-byte digests")
        with self._lock:
            self._check_liveness()
            if not self._trusted:
                return 0
            return max(
                (
                    (index + 1) * self.block_size
                    for index, digest in enumerate(prefixes)
                    if Checkpoint((index + 1) * self.block_size, digest) in self._owners
                ),
                default=0,
            )

    def snapshot(self) -> dict:
        """Inspection only; not an authoritative engine snapshot for recovery."""
        with self._lock:
            now = self._check_liveness()
            state = dict(
                rank=self.rank,
                namespace_sha256=self.namespace_sha256,
                boot_id=self._boot_id,
                epoch=self._epoch,
                seq=self._seq,
                seen_seq=self._seen_seq,
                seen_epoch=self._seen_epoch,
                requires_handoff=self._requires_handoff,
                trusted=self._trusted,
                reason=self._reason,
                bundles=len(self._bundles),
                exact_checkpoints=len(self._owners),
                integration=(
                    "local consumer; live transport and routing are caller-owned"
                ),
            )
            if self._liveness_timeout_s is not None:
                if self._last_announcement is None:
                    announcement_age = None
                else:
                    last_announcement: float = self._last_announcement
                    announcement_age = (
                        now - last_announcement if now is not None else None
                    )
                state.update(
                    liveness_timeout_s=self._liveness_timeout_s,
                    announcement_age_s=announcement_age,
                )
            return state
