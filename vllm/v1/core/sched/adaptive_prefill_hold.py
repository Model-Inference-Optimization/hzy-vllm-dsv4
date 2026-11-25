# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Learn DP prefill hold limits from the existing step handshake."""

from collections import deque
from dataclasses import dataclass
from statistics import median


@dataclass
class StepSample:
    prefill_rows: int
    solo_context: int | None
    elapsed_us: int
    older_prefill_pending: bool


class AdaptivePrefillHold:
    def __init__(self, budget_ms: float, pipeline_depth: int = 1):
        self.budget_us = int(budget_ms * 1000)
        self.decode_us = 0
        self.decode_reserves: dict[int, int] = {}
        self.prefill_pipeline: deque[StepSample] = deque(maxlen=pipeline_depth)
        self.solo_costs: dict[tuple[int, int], int] = {}
        self.peer_gap_us: dict[int, int] = {}
        self.reset_wave()

    def reset_wave(self) -> None:
        self.elapsed_us = 0
        self.previous_decode_shape = 0
        self.prefill_pipeline.clear()
        self.hold_elapsed_us = 0
        self.hold_reserve_us = 0
        self.hold_active = False
        self.hold_exhausted = False
        self.reason = 0
        self.pending_arrivals: dict[int, int] = {}
        self.previous_ready: set[int] = set()
        self.previous_solo_shape = (0, 0)
        self.previous_full_decode = False
        self.solo_rank: int | None = None
        self.hold_limit_us = 0
        self.hold_cost_us = 0
        self.hold_cost_floor_us = 0

    @staticmethod
    def _shape(rows: int, context: int) -> tuple[int, int]:
        return rows.bit_length(), (context + rows).bit_length()

    def _observe_step(self, elapsed_us: int, prefill_rows: int) -> None:
        if not elapsed_us:
            return
        previous_rows, previous_context = self.previous_solo_shape
        pending = self.prefill_pipeline
        if pending.maxlen == len(pending):
            pending.popleft()
        older_prefill_pending = any(sample.prefill_rows for sample in pending)
        solo_context = (
            previous_context
            if self.previous_full_decode and 0 < prefill_rows <= previous_rows
            else None
        )
        pending.append(
            StepSample(prefill_rows, solo_context, elapsed_us, older_prefill_pending)
        )
        if not older_prefill_pending and not prefill_rows and self.previous_full_decode:
            self.decode_us = elapsed_us
            key = self.previous_decode_shape
            self.decode_reserves[key] = max(
                elapsed_us, self.decode_reserves.get(key, 0)
            )
        if len(pending) != pending.maxlen or not self.decode_us:
            return
        first, *following = pending
        if (
            first.solo_context is not None
            and not first.older_prefill_pending
            and not any(sample.prefill_rows for sample in following)
        ):
            # Async scheduling can pay the cost in a later host iteration.
            # An isolated prefill is the only mixed batch in this interval.
            elapsed = max(sample.elapsed_us for sample in pending)
            shape = self._shape(first.prefill_rows, first.solo_context)
            self.solo_costs[shape] = max(0, elapsed - self.decode_us)

    def advance(
        self,
        counts: tuple[int, int, int],
        ready: list[int],
        elapsed_us: int,
        previous_prefill_rows: int,
        head_shape: tuple[int, int],
        decode_rows: int,
    ) -> bool:
        prefill_ranks, decode_ranks, continuing_ranks = counts
        if self.hold_active:
            self.hold_elapsed_us += elapsed_us
        self.hold_active = False
        self.elapsed_us += elapsed_us
        self._observe_step(elapsed_us, previous_prefill_rows)
        self.previous_decode_shape = decode_rows.bit_length()

        current_ready = {rank for rank, value in enumerate(ready) if value}
        arrivals = current_ready - self.previous_ready
        if arrivals:
            for rank, since in tuple(self.pending_arrivals.items()):
                if arrivals - {rank}:
                    self.peer_gap_us[rank] = self.elapsed_us - since
                    del self.pending_arrivals[rank]
            if len(current_ready) == 1:
                rank = next(iter(arrivals))
                self.pending_arrivals[rank] = self.elapsed_us
        self.previous_ready = current_ready
        self.previous_full_decode = decode_ranks == len(ready)
        eligible = (
            self.previous_full_decode
            and prefill_ranks == 1
            and not continuing_ranks
            and len(current_ready) == 1
            and head_shape[0] > 0
        )
        self.previous_solo_shape = head_shape if eligible else (0, 0)

        if not eligible:
            self.solo_rank = None
            self.hold_limit_us = 0
            self.hold_cost_us = 0
            self.hold_cost_floor_us = 0
            self.hold_elapsed_us = 0
            self.hold_reserve_us = 0
            self.hold_exhausted = False
            self.reason = 0
            return False

        rank = next(iter(current_ready))
        if rank != self.solo_rank or previous_prefill_rows:
            self.solo_rank = rank
            self.hold_elapsed_us = 0
            self.hold_exhausted = False
            target = self._shape(*head_shape)
            cost = 0
            if self.solo_costs:
                closest = min(
                    self.solo_costs,
                    key=lambda shape: (
                        abs(target[0] - shape[0]) + abs(target[1] - shape[1]),
                        abs(target[0] - shape[0]),
                        shape,
                    ),
                )
                cost = self.solo_costs[closest] * 2 ** (target[0] - closest[0])
            peer_gap = self.peer_gap_us.get(rank, 0)
            self.hold_cost_us = int(cost)
            self.hold_cost_floor_us = (
                int(median(self.solo_costs.values())) if (self.solo_costs) else 0
            )
            self.hold_limit_us = int(min(self.budget_us, cost, peer_gap))
            if not self.solo_costs or not self.decode_us:
                self.reason = 1  # still learning step cost
            elif not peer_gap:
                self.reason = 2  # awaiting a peer interval sample
            elif cost <= peer_gap and cost <= self.budget_us:
                self.reason = 3  # limited by modeled GPU time saved
            elif peer_gap < self.budget_us:
                self.reason = 4  # limited by the observed peer interval
            else:
                self.reason = 5  # limited by the configured TTFT budget
            if self.hold_limit_us and self.hold_cost_us < self.hold_cost_floor_us:
                self.hold_limit_us = 0
                self.reason = 6  # spare the cheaper solo prefills

        # Reserve the upper envelope of observed clean decode steps at this load.
        # A preceding mixed batch can still occupy the async worker queue.
        self.hold_reserve_us = self.decode_reserves.get(self.previous_decode_shape, 0)
        hold = (
            not self.hold_exhausted
            and self.hold_reserve_us > 0
            and not any(sample.prefill_rows for sample in self.prefill_pipeline)
            and self.hold_elapsed_us + self.hold_reserve_us <= self.hold_limit_us
        )
        if (
            self.hold_reserve_us > 0
            and self.hold_elapsed_us + self.hold_reserve_us > self.hold_limit_us
        ):
            self.hold_exhausted = bool(self.hold_limit_us)
        self.hold_active = hold
        return hold
