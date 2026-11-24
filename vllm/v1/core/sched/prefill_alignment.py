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


# AgentX C32 mixed-step fit. For two equal prefills, subtract the extra
# cost of the peer rows and one decode-only step from the solo step cost.
def prefill_wait_limit(rows: int) -> float:
    rows = min(rows, 8192)
    estimated_saving = (
        -0.0004253
        + 0.0529522 * (rows > 256)
        + 0.1308782 * (rows > 1024)
        + 0.1492640 * (rows > 4096)
        + 0.0985539 * rows / 4096
    )
    return max(0.0, min(SOLO_WAIT_S, estimated_saving))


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
        head_rows: int | None = None,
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
        token_cap = PREFILL_ROWS if head_rows is None else max(PREFILL_ROWS, head_rows)
        if not cap_enabled:
            token_cap = 0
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
        wait = SOLO_WAIT_S if head_rows is None else prefill_wait_limit(head_rows)
        return now - self.solo_since < wait, token_cap
