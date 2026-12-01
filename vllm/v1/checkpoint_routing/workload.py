# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Central request reservations reconciled with engine scheduler snapshots."""

import json
import os
import time
from dataclasses import replace
from pathlib import Path

from .cache_aware_routing import CacheAwareRouter, _Pending

SNAPSHOT_ENV = "V4FLASH_WORKLOAD_SNAPSHOTS"
INTERVAL = 0.05
ACTIVE_SEQ_LIMIT = 32


class WorkloadSnapshotWriter:
    def __init__(self, directory, rank):
        directory = Path(directory)
        directory.mkdir(mode=0o700, exist_ok=True)
        self.target = directory / f"rank-{rank}.json"
        self.last = -float("inf")

    def publish(self, scheduler):
        now = time.monotonic()
        if now - self.last < INTERVAL:
            return
        requests = {}
        for request_id, request in scheduler.requests.items():
            if request.is_finished():
                continue
            in_flight = max(
                0, request.num_in_flight_tokens - request.num_stale_output_tokens
            )
            processed = max(0, request.num_computed_tokens - in_flight)
            remaining = max(0, request.num_prompt_tokens - processed)
            admission_pending = (
                request.num_computed_tokens == 0
                and request.num_preemptions == 0
                and request.prefill_stats is not None
                and request.prefill_stats.num_prompt_tokens == 0
            )
            requests[request_id] = (remaining, admission_pending)
        running, waiting = scheduler.get_request_counts()
        payload = {
            "time": now,
            "requests": requests,
            "running": running,
            "waiting": waiting,
            "kv": scheduler.get_kv_cache_usage(),
            "token_budget": scheduler.max_num_scheduled_tokens,
            "max_seqs": scheduler.max_num_active_reqs,
        }
        temporary = self.target.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")))
        os.replace(temporary, self.target)
        self.last = now


class WorkloadRouter(CacheAwareRouter):
    def __init__(
        self,
        *args,
        snapshot_dir,
        token_budget=8192,
        max_seqs=256,
        clock=time.monotonic,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._snapshot_dir = Path(snapshot_dir)
        self._clock = clock
        self._snapshots = [None] * self.rank_count
        self._read_at = -float("inf")
        self._token_budget = token_budget
        self._max_seqs = max_seqs

    @staticmethod
    def _new_work(count, matched):
        return max(1, count - matched)

    def _historical_matches(self, prefixes):
        return [
            next(
                (
                    depth * self.block_size
                    for depth in range(len(prefixes), 0, -1)
                    if prefixes[depth - 1] in hints
                ),
                0,
            )
            for hints in self._hints
        ]

    def _register_history(self, pending):
        rank = pending.rank
        if pending._epoch != self._epochs[rank]:
            return False
        hints = self._hints[rank]
        now = time.monotonic()
        for key in pending._prefixes:
            hints.pop(key, None)
            hints[key] = now
        for key in list(hints)[: max(0, len(hints) - self.max_hint_blocks_per_rank)]:
            del hints[key]
        return True

    def confirm_success(self, reservation):
        with self._lock:
            pending = self._released.pop(reservation)
            return pending.prompt_tokens == 0 or self._register_history(pending)

    def invalidate_missed_prefix(self, pending, actual_local):
        if pending._epoch != self._epochs[pending.rank]:
            return
        first = actual_local // self.block_size
        last = pending.matched_tokens // self.block_size
        hints = self._hints[pending.rank]
        for key in pending._prefixes[first:last]:
            stamp = hints.get(key)
            if stamp is not None and stamp <= pending.admitted_at:
                del hints[key]

    def first_token(self, reservation, actual_local):
        with self._lock:
            pending = self._pending.get(reservation)
            if pending is None or pending.prompt_tokens == 0:
                return False
            self.invalidate_missed_prefix(pending, actual_local)
            rank = pending.rank
            load = self._loads[rank]
            self._loads[rank] = replace(
                load,
                prompt_tokens=load.prompt_tokens - pending.prompt_tokens,
                reserved_uncached_tokens=(
                    load.reserved_uncached_tokens - pending._uncached_tokens
                ),
            )
            self._register_history(pending)
            self._pending[reservation] = replace(
                pending,
                prompt_tokens=0,
                _uncached_tokens=0,
            )
            return True

    def _read_snapshots(self, now):
        if now - self._read_at >= INTERVAL:
            for rank in range(self.rank_count):
                try:
                    path = self._snapshot_dir / f"rank-{rank}.json"
                    self._snapshots[rank] = json.loads(path.read_text())
                except FileNotFoundError:
                    self._snapshots[rank] = None
            self._read_at = now
        return [
            snapshot if snapshot and 0 <= now - snapshot["time"] <= 2 else None
            for snapshot in self._snapshots
        ]

    def _choose_rank(self, count, before, historical, announced, matches, order):
        probe_file = os.environ.get("V4FLASH_WORKLOAD_PROBE_RANK")
        if probe_file and (path := Path(probe_file)).is_file():
            rank = int(path.read_text())
            path.unlink()
            if rank not in order:
                raise ValueError("Invalid probe rank")
            return rank, "workload_probe"

        snapshots = self._read_snapshots(self._clock())
        pending_by_rank: list[dict[str, _Pending]] = [{} for _ in before]
        for row in self._pending.values():
            if row.request_id is not None:
                pending_by_rank[row.rank][row.request_id] = row
        minimum_match = max(self.min_match_tokens, 2048)
        predicted = [
            min(count - 1, match) if match >= minimum_match else 0 for match in matches
        ]
        scores, geometry = [], []
        for rank, (load, snapshot) in enumerate(zip(before, snapshots)):
            pending = pending_by_rank[rank]
            if snapshot is None:
                outstanding = load.reserved_uncached_tokens
                waiting = sum(row.prompt_tokens > 0 for row in pending.values())
                active, kv = load.inflight, 0
                token_budget, max_seqs = self._token_budget, self._max_seqs
            else:
                rows = snapshot["requests"]
                outstanding = 0
                for request_id, (remaining, admission_pending) in rows.items():
                    reservation = pending.get(request_id)
                    if reservation is not None:
                        if reservation.prompt_tokens == 0:
                            remaining = 0
                        elif admission_pending:
                            remaining = min(remaining, reservation._uncached_tokens)
                    outstanding += remaining
                outstanding += sum(
                    row._uncached_tokens
                    for req, row in pending.items()
                    if req not in rows
                )
                waiting = snapshot["waiting"]
                active = max(
                    len(rows.keys() | pending.keys()),
                    load.inflight,
                    waiting + snapshot["running"],
                )
                kv = snapshot["kv"]
                token_budget, max_seqs = snapshot["token_budget"], snapshot["max_seqs"]
            active_limit = min(max_seqs, ACTIVE_SEQ_LIMIT)
            unit = token_budget / active_limit
            workload = (
                outstanding + active * unit + waiting * 6 * max(0, kv - 0.5) * unit
            )
            scores.append(workload + self._new_work(count, predicted[rank]))
            geometry.append((waiting, active, kv, active_limit))

        selected = min(order, key=scores.__getitem__)
        candidates = [selected]
        for rank in order:
            waiting, active, kv, active_limit = geometry[rank]
            if (
                rank != selected
                and predicted[rank] >= 32768
                and predicted[rank] - predicted[selected] >= 16384
                and waiting <= 4
                and active < active_limit
                and kv < 0.80
                and scores[rank] - scores[selected] <= 65536
            ):
                candidates.append(rank)
        chosen = min(
            candidates,
            key=lambda rank: (
                scores[rank] + 3 * self._new_work(count, predicted[rank]),
                (rank - self._cursor) % self.rank_count,
            ),
        )
        reason = "workload_cold" if not any(matches) else "workload_score"
        if chosen != selected:
            reason = "workload_recompute_cost"
        return chosen, reason
