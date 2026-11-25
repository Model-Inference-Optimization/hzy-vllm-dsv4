# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

# The trace-calibrated wall time of one solo 4096-row mixed step is 516 ms.
SOLO_WAIT_S = 0.516
PREFILL_ROWS = 4096


@dataclass
class PrefillAlignment:
    ranks: int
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
        if not prefill_ranks and not continuing_ranks and decode_ranks == self.ranks:
            self.enabled = True
        if not self.enabled or not prefill_ranks:
            self.solo_since = None
            return False, 0
        token_cap = PREFILL_ROWS if cap_enabled else 0
        if (
            not hold_enabled
            or prefill_ranks != 1
            or decode_ranks != self.ranks
            or continuing_ranks
        ):
            self.solo_since = None
            return False, token_cap
        if self.solo_since is None:
            self.solo_since = now
        return now - self.solo_since < SOLO_WAIT_S, token_cap
