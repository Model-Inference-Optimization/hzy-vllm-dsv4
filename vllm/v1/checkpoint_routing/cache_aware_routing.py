# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Online content routing using historical prefix hints, not residency claims.

Call route synchronously before the sender's first await, and finish in finally.
Namespaces must come from trusted model/tenant configuration. This index alone
does not enforce engine-side tenant cache isolation or observe cache eviction.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import threading
import time
import uuid
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import repeat
from operator import is_


@dataclass(frozen=True)
class RankLoad:
    inflight: int
    prompt_tokens: int
    observed_hint_tokens: int = 0
    reserved_uncached_tokens: int = 0


@dataclass(frozen=True, eq=False)
class _Pending:
    rank: int
    prompt_tokens: int
    _epoch: int
    _prefixes: tuple[bytes, ...]
    _uncached_tokens: int
    request_id: str | None = None
    admitted_at: float = 0.0
    matched_tokens: int = 0


@dataclass(frozen=True)
class RoutingDecision:
    rank: int
    matched_tokens: int
    candidate_matches: tuple[int, ...]
    reason: str
    route_cpu_ns: int
    loads_before: tuple[RankLoad, ...]
    loads_after: tuple[RankLoad, ...]
    reservation: str
    cache_state: str = "historical_hint_not_confirmed_residency"
    historical_matches: tuple[int, ...] = ()
    announced_matches: tuple[int, ...] = ()


class CacheAwareRouter:
    """One process, one trusted namespace, multiple rank-local hint indexes.

    Loads reserve full prompt tokens conservatively; historical matches never
    discount reserved work. Candidates must meet both max_load_skew checks:
    inflight difference and prompt-work difference (incoming-prompt units).
    If their intersection is empty, least-inflight then least-work wins and the
    decision explicitly reports a conflict fallback; both bounds are not promised.
    Hashing covers full blocks only; partial trailing blocks receive no credit.
    """

    def __init__(
        self,
        rank_count: int,
        namespace: str | Mapping,
        *,
        block_size: int = 256,
        min_match_tokens: int = 1024,
        min_match_fraction: float = 0.5,
        max_load_skew: int = 8,
        max_hint_blocks_per_rank: int = 65536,
        token_encoding: str = "loop",
    ):
        for name, value, minimum in (
            ("rank_count", rank_count, 1),
            ("block_size", block_size, 1),
            ("min_match_tokens", min_match_tokens, 1),
            ("max_load_skew", max_load_skew, 0),
            ("max_hint_blocks_per_rank", max_hint_blocks_per_rank, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (
            not isinstance(min_match_fraction, (int, float))
            or not math.isfinite(min_match_fraction)
            or not 0 <= min_match_fraction <= 1
        ):
            raise ValueError("min_match_fraction must be in [0, 1]")
        if not isinstance(namespace, (str, Mapping)) or not namespace:
            raise ValueError("namespace must be a nonempty trusted string or mapping")
        if type(token_encoding) is not str or token_encoding not in (
            "loop",
            "bulk_strict",
        ):
            raise ValueError("token_encoding must be loop or bulk_strict")
        identity = json.dumps(
            dict(namespace) if isinstance(namespace, Mapping) else namespace,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self._namespace_hash = hashlib.sha256(identity.encode()).digest()
        self.rank_count = rank_count
        self.block_size = block_size
        self.min_match_tokens = min_match_tokens
        self.min_match_fraction = min_match_fraction
        self.max_load_skew = max_load_skew
        self.max_hint_blocks_per_rank = max_hint_blocks_per_rank
        self.token_encoding = token_encoding
        self._hints: list[dict[bytes, float]] = [{} for _ in range(rank_count)]
        self._epochs = [0] * rank_count
        self._loads = [RankLoad(0, 0) for _ in range(rank_count)]
        self._pending: dict[str, _Pending] = {}
        self._released: dict[str, _Pending] = {}
        self._cursor = 0
        self._lock = threading.Lock()

    def _prefixes(self, token_ids: Sequence[int]) -> tuple[int, tuple[bytes, ...]]:
        # Copy once: subsequent caller mutation cannot change the reservation.
        if (
            isinstance(token_ids, array)
            and token_ids.typecode == "I"
            and token_ids.itemsize == 4
        ):
            tokens = array("I", token_ids)
        elif self.token_encoding == "bulk_strict" and (
            type(token_ids) is list or type(token_ids) is tuple
        ):
            snapshot = tuple(token_ids)
            # Compare identities in C, never hash/compare types: a metaclass
            # may be unhashable or compare equal to int. This still rejects
            # bool and int subclasses before array can coerce them.
            if not all(map(is_, map(type, snapshot), repeat(int))):
                raise ValueError("token IDs must be unsigned 32-bit integers")
            try:
                # array performs the uint32 range check in C. The tuple is an
                # owned snapshot for lists; no caller mutation can change it.
                tokens = array("I", snapshot)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError("token IDs must be unsigned 32-bit integers") from exc
        else:
            tokens = array("I")
            for token in token_ids:
                if type(token) is not int or not 0 <= token <= 0xFFFFFFFF:
                    raise ValueError("token IDs must be unsigned 32-bit integers")
                tokens.append(token)
        if not tokens:
            raise ValueError("token IDs must not be empty")
        if sys.byteorder != "little":
            tokens.byteswap()
        data = memoryview(tokens).cast("B")
        parent = self._namespace_hash
        prefixes = []
        step = self.block_size * 4
        for offset in range(0, len(data) - step + 1, step):
            digest = hashlib.sha256(parent)
            digest.update(data[offset : offset + step])
            parent = digest.digest()
            prefixes.append(parent)
        return len(tokens), tuple(prefixes)

    def route(self, token_ids: Sequence[int]) -> RoutingDecision:
        started = time.thread_time_ns()
        count, prefixes = self._prefixes(token_ids)
        decision = self.reserve(count, prefixes)
        return replace(decision, route_cpu_ns=time.thread_time_ns() - started)

    def reserve(
        self,
        prompt_tokens: int,
        prefixes: tuple[bytes, ...],
        *,
        announcements: tuple[int, ...] | None = None,
        request_id: str | None = None,
    ) -> RoutingDecision:
        """Atomically choose and reserve from trusted, already hashed input.

        Namespace/block-size binding belongs to the trusted caller. Announced
        lengths only strengthen historical hints; a zero never revokes history.
        Full prompt work is reserved even when a prefix match is known.
        """
        started = time.thread_time_ns()
        count = prompt_tokens
        if type(count) is not int or count <= 0:
            raise ValueError("prompt_tokens must be a positive integer")
        if (
            type(prefixes) is not tuple
            or len(prefixes) != count // self.block_size
            or any(type(value) is not bytes or len(value) != 32 for value in prefixes)
        ):
            raise ValueError("prefixes must be one 32-byte digest per full block")
        if announcements is not None and (
            type(announcements) is not tuple
            or len(announcements) != self.rank_count
            or any(
                type(value) is not int
                or value < 0
                or value > len(prefixes) * self.block_size
                or value % self.block_size
                for value in announcements
            )
        ):
            raise ValueError(
                "announcements must contain one aligned match length per rank"
            )
        announced = announcements or (0,) * self.rank_count
        with self._lock:
            before = self._snapshot_loads()
            historical = self._historical_matches(prefixes)
            matches = [max(hint, notice) for hint, notice in zip(historical, announced)]
            order = [
                (self._cursor + i) % self.rank_count for i in range(self.rank_count)
            ]
            rank, reason = self._choose_rank(
                count, before, historical, announced, matches, order
            )
            reservation = uuid.uuid4().hex
            uncached = self._new_work(count, matches[rank])
            self._pending[reservation] = _Pending(
                rank,
                count,
                self._epochs[rank],
                prefixes,
                uncached,
                request_id,
                time.monotonic(),
                matches[rank],
            )
            load = self._loads[rank]
            self._loads[rank] = RankLoad(
                load.inflight + 1,
                load.prompt_tokens + count,
                0,
                load.reserved_uncached_tokens + uncached,
            )
            self._cursor = (rank + 1) % self.rank_count
            after = self._snapshot_loads()
        return RoutingDecision(
            rank,
            matches[rank],
            tuple(matches),
            reason,
            time.thread_time_ns() - started,
            before,
            after,
            reservation,
            (
                "historical_hint_and_announced_checkpoint_subset_not_residency"
                if announcements is not None
                else "historical_hint_not_confirmed_residency"
            ),
            tuple(historical),
            announced,
        )

    def _new_work(self, count: int, matched: int) -> int:
        return count - matched

    def _historical_matches(self, prefixes):
        historical = []
        for hints in self._hints:
            blocks = 0
            for prefix in prefixes:
                if prefix not in hints:
                    break
                blocks += 1
            historical.append(blocks * self.block_size)
        return historical

    def _choose_rank(self, count, before, historical, announced, matches, order):
        minimum_work = min(x.prompt_tokens for x in before)
        minimum_inflight = min(x.inflight for x in before)
        load_eligible = [
            r
            for r in order
            if (
                before[r].inflight <= minimum_inflight + self.max_load_skew
                and before[r].prompt_tokens <= minimum_work + self.max_load_skew * count
            )
        ]
        useful = [
            r
            for r in order
            if (
                matches[r] >= self.min_match_tokens
                and matches[r] >= count * self.min_match_fraction
            )
        ]
        eligible = [r for r in useful if r in load_eligible]
        if eligible:
            rank = min(
                eligible,
                key=lambda r: (
                    -matches[r],
                    -announced[r],
                    before[r].prompt_tokens,
                    before[r].inflight,
                ),
            )
            reason = (
                "announced_checkpoint"
                if announced[rank] >= historical[rank] and announced[rank] > 0
                else "historical_prefix_hint"
            )
        elif load_eligible:
            rank = min(
                load_eligible,
                key=lambda r: (
                    before[r].observed_hint_tokens + before[r].reserved_uncached_tokens,
                    before[r].inflight,
                    before[r].prompt_tokens,
                ),
            )
            reason = "load_guard" if useful else "cold_least_load"
        else:
            rank = min(
                order, key=lambda r: (before[r].inflight, before[r].prompt_tokens)
            )
            reason = "load_guard_conflict_least_inflight"
        return rank, reason

    def _release_load(self, pending: _Pending) -> None:
        rank = pending.rank
        load = self._loads[rank]
        self._loads[rank] = RankLoad(
            load.inflight - 1,
            load.prompt_tokens - pending.prompt_tokens,
            0,
            load.reserved_uncached_tokens - pending._uncached_tokens,
        )

    def _register_history(self, pending: _Pending) -> bool:
        rank = pending.rank
        if pending._epoch != self._epochs[rank]:
            return False
        self._hints[rank].update(dict.fromkeys(pending._prefixes, time.monotonic()))
        if len(self._hints[rank]) > self.max_hint_blocks_per_rank:
            self._hints[rank].clear()
            self._epochs[rank] += 1
            return False
        return True

    def release(self, reservation: str) -> None:
        """Release engine-finished work; retain an epoch-bound terminal ticket.

        The central caller may receive the finished signal before the normal
        engine terminal observation. This never registers history;
        confirm_success/confirm_failure need that separate observation.
        Unknown/duplicate releases change no accounting. Tickets belong to a
        finite diagnostic run without durable recovery or ticket eviction.
        """
        with self._lock:
            if type(reservation) is not str or reservation not in self._pending:
                raise ValueError("unknown or already released reservation")
            pending = self._pending.pop(reservation)
            self._release_load(pending)
            self._released[reservation] = pending

    def confirm_success(self, reservation: str) -> bool:
        """Consume a released ticket after a normal engine terminal was observed."""
        with self._lock:
            if type(reservation) is not str or reservation not in self._released:
                raise ValueError("unknown or already confirmed released reservation")
            return self._register_history(self._released.pop(reservation))

    def confirm_failure(self, reservation: str) -> None:
        """Consume a released ticket after a failed terminal; never release load.

        The trusted caller independently establishes engine-finished first.
        No historical hint is registered.
        """
        with self._lock:
            if type(reservation) is not str or reservation not in self._released:
                raise ValueError("unknown or already confirmed released reservation")
            del self._released[reservation]

    def finish(
        self,
        reservation: str,
        *,
        success: bool,
        prompt_tokens: int | None = None,
        cached_tokens: int | None = None,
    ) -> None:
        """Release once; register successful input as a historical hint only.

        Supplied usage is checked, never interpreted as current residency.
        Unknown/duplicate reservations raise without changing accounting.
        """
        if type(success) is not bool:
            raise ValueError("success must be bool")
        with self._lock:
            if not isinstance(reservation, str) or reservation not in self._pending:
                raise ValueError("unknown or already finished reservation")
            pending = self._pending[reservation]
            if prompt_tokens is not None and (
                type(prompt_tokens) is not int or prompt_tokens != pending.prompt_tokens
            ):
                raise ValueError("usage prompt_tokens differs from routed input")
            if cached_tokens is not None and (
                type(cached_tokens) is not int
                or not 0 <= cached_tokens <= pending.prompt_tokens
            ):
                raise ValueError("invalid usage cached_tokens")
            del self._pending[reservation]
            self._release_load(pending)
            if success:
                self._register_history(pending)

    def reset_rank(self, rank: int) -> None:
        """Invalidate hints and stale completions after restart/reset/uncertainty.

        Existing reservations retain accounting until their sender calls finish.
        """
        if type(rank) is not int or not 0 <= rank < self.rank_count:
            raise ValueError("invalid rank")
        with self._lock:
            self._epochs[rank] += 1
            self._hints[rank].clear()

    def loads(self) -> tuple[RankLoad, ...]:
        with self._lock:
            return self._snapshot_loads()

    def _snapshot_loads(self) -> tuple[RankLoad, ...]:
        return tuple(
            RankLoad(
                x.inflight,
                x.prompt_tokens,
                len(self._hints[r]) * self.block_size,
                x.reserved_uncached_tokens,
            )
            for r, x in enumerate(self._loads)
        )

    def snapshot(self) -> dict:
        """JSON-ready accounting; hint size is not measured cache occupancy."""
        with self._lock:
            return dict(
                cache_state="historical_hint_not_confirmed_residency",
                namespace_sha256=self._namespace_hash.hex(),
                ranks=[
                    dict(
                        rank=r,
                        epoch=self._epochs[r],
                        inflight=x.inflight,
                        prompt_tokens=x.prompt_tokens,
                        observed_hint_tokens=x.observed_hint_tokens,
                        reserved_uncached_tokens=x.reserved_uncached_tokens,
                    )
                    for r, x in enumerate(self._snapshot_loads())
                ],
                max_hint_blocks_per_rank=self.max_hint_blocks_per_rank,
            )
