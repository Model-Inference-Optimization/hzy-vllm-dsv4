# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Learn DP prefill hold limits from the existing step handshake."""


class AdaptivePrefillHold:
    def __init__(self, budget_ms: float):
        self.budget_us = int(budget_ms * 1000)
        self.decode_us = 0
        self.solo_costs: dict[tuple[int, int], int] = {}
        self.peer_gap_us: dict[int, int] = {}
        self.reset_wave()

    def reset_wave(self) -> None:
        self.elapsed_us = 0
        self.pending_arrivals: dict[int, int] = {}
        self.previous_ready: set[int] = set()
        self.previous_solo_shape = (0, 0)
        self.previous_full_decode = False
        self.solo_rank: int | None = None
        self.hold_started_us = 0
        self.hold_limit_us = 0

    @staticmethod
    def _shape(rows: int, context: int) -> tuple[int, int]:
        return rows.bit_length(), (context + rows).bit_length()

    def advance(
        self,
        counts: tuple[int, int, int],
        ready: list[int],
        elapsed_us: int,
        previous_prefill_rows: int,
        head_shape: tuple[int, int],
    ) -> bool:
        prefill_ranks, decode_ranks, continuing_ranks = counts
        self.elapsed_us += elapsed_us
        prev_rows, prev_context = self.previous_solo_shape
        if elapsed_us and self.previous_full_decode:
            if 0 < previous_prefill_rows <= prev_rows:
                cost = max(0, elapsed_us - self.decode_us)
                self.solo_costs[self._shape(previous_prefill_rows, prev_context)] = cost
            elif not previous_prefill_rows:
                self.decode_us = elapsed_us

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
            return False

        rank = next(iter(current_ready))
        if rank != self.solo_rank:
            self.solo_rank = rank
            self.hold_started_us = self.elapsed_us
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
            self.hold_limit_us = int(min(self.budget_us, cost, peer_gap))

        # A hold schedules one more decode step. Reserve the observed cost of
        # that step before deciding whether there is room to keep waiting.
        return (
            self.decode_us > 0
            and self.elapsed_us - self.hold_started_us + self.decode_us
            <= self.hold_limit_us
        )
