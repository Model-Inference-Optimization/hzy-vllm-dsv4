# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

# A reaches full DP decode before refill. Eight pure-decode steps distinguish
# that phase from the continuously backlogged first prefill wave.
STEADY_DECODE_STEPS = 8
# The trace-calibrated wall time of one solo 4096-row mixed step is 516 ms.
SOLO_WAIT_S = 0.516
PREFILL_ROWS = 4096
DP_RANKS = 4


@dataclass
class PrefillAlignment:
    decode_steps: int = 0
    enabled: bool = False
    solo_since: float | None = None

    def advance(
        self,
        prefill_ranks: int,
        decode_ranks: int,
        continuing_ranks: int,
        now: float,
        *,
        hold_enabled: bool = True,
        cap_enabled: bool = True,
    ) -> tuple[bool, int]:
        if not self.enabled:
            if prefill_ranks == 0 and decode_ranks == DP_RANKS:
                self.decode_steps += 1
                self.enabled = self.decode_steps >= STEADY_DECODE_STEPS
            else:
                self.decode_steps = 0
        if not self.enabled or not prefill_ranks:
            self.solo_since = None
            return False, 0
        token_cap = PREFILL_ROWS if cap_enabled else 0
        if (
            not hold_enabled
            or prefill_ranks != 1
            or decode_ranks != DP_RANKS
            or continuing_ranks
        ):
            self.solo_since = None
            return False, token_cap
        if self.solo_since is None:
            self.solo_since = now
        return now - self.solo_since < SOLO_WAIT_S, token_cap
