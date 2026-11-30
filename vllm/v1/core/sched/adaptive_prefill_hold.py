# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Learn DP prefill hold limits from the existing step handshake."""

from collections import deque
from dataclasses import dataclass


@dataclass
class StepSample:
    prefill_rows: int
    solo_context: int | None
    elapsed_us: int
    older_prefill_pending: bool


class AdaptivePrefillHold:
    def __init__(
        self,
        budget_ms: float,
        pipeline_depth: int = 1,
        minimum_head_rows: int = 0,
    ):
        self.budget_us = int(budget_ms * 1000)
        self.minimum_head_rows = minimum_head_rows
        self.decode_us = 0
        self.decode_reserves: dict[int, int] = {}
        self.prefill_pipeline: deque[StepSample] = deque(maxlen=pipeline_depth)
        self.solo_costs: dict[tuple[int, int], int] = {}
        self.reset_wave()

    def reset_wave(self) -> None:
        self.elapsed_us = 0
        self.previous_decode_shape = 0
        self.prefill_pipeline.clear()
        self.hold_elapsed_us = 0
        self.hold_reserve_us = 0
        self.last_hold_charge_step: tuple[int, int] | None = None
        self.hold_exhausted = False
        self.reason = 0
        self.previous_solo_shape = (0, 0)
        self.previous_full_decode = False
        self.solo_rank: int | None = None
        self.head_seq = 0
        self.hold_limit_us = 0
        self.hold_cost_us = 0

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
        head_seqs: list[int],
        elapsed_by_rank_us: tuple[int, ...],
        previous_prefill_rows: int,
        head_shape: tuple[int, int],
        decode_rows: int,
        *,
        step: tuple[int, int],
        previous_hold_seq: int = 0,
        previous_hold_reserve_us: int = 0,
    ) -> bool:
        elapsed_us = max(elapsed_by_rank_us)
        prefill_ranks, decode_ranks, continuing_ranks = counts
        self.elapsed_us += elapsed_us
        self._observe_step(elapsed_us, previous_prefill_rows)
        self.previous_decode_shape = decode_rows.bit_length()

        current_ready = [rank for rank, seq in enumerate(head_seqs) if seq]
        self.previous_full_decode = decode_ranks == len(head_seqs)
        solo_observed = (
            self.previous_full_decode
            and prefill_ranks == 1
            and not continuing_ranks
            and len(current_ready) == 1
            and head_shape[0] > 0
        )
        self.previous_solo_shape = head_shape if solo_observed else (0, 0)
        eligible = solo_observed and head_shape[0] >= self.minimum_head_rows

        if not eligible:
            self.solo_rank = None
            self.head_seq = 0
            self.hold_limit_us = 0
            self.hold_cost_us = 0
            self.hold_elapsed_us = 0
            self.hold_reserve_us = 0
            self.hold_exhausted = False
            self.reason = 0
            return False

        (rank,) = current_ready
        head_seq = head_seqs[rank]
        if rank != self.solo_rank or head_seq != self.head_seq:
            self.solo_rank = rank
            self.head_seq = head_seq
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
            self.hold_cost_us = int(cost)
            self.hold_limit_us = int(min(self.budget_us, cost))
            if not self.solo_costs or not self.decode_us:
                self.reason = 1  # still learning step cost
            elif cost <= self.budget_us:
                self.reason = 3  # limited by modeled GPU time saved
            else:
                self.reason = 5  # limited by the configured TTFT budget
        elif (
            previous_hold_seq == head_seq
            and previous_hold_reserve_us > 0
            and step != self.last_hold_charge_step
        ):
            # Work already queued before the hold costs both choices the same.
            self.hold_elapsed_us += previous_hold_reserve_us
            self.last_hold_charge_step = step

        # Reserve the upper envelope of observed clean decode steps at this load.
        self.hold_reserve_us = self.decode_reserves.get(self.previous_decode_shape, 0)
        hold = (
            not self.hold_exhausted
            and self.hold_reserve_us > 0
            and self.hold_elapsed_us + self.hold_reserve_us <= self.hold_limit_us
        )
        if (
            self.hold_reserve_us > 0
            and self.hold_elapsed_us + self.hold_reserve_us > self.hold_limit_us
        ):
            self.hold_exhausted = bool(self.hold_limit_us)
        return hold
