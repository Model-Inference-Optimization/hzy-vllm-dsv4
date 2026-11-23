# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from array import array

import pytest

from vllm.v1.checkpoint_routing.cache_aware_routing import CacheAwareRouter, RankLoad


def router(**kwargs):
    return CacheAwareRouter(
        4,
        {"tenant": "trusted-a", "model": "revision-a"},
        block_size=4,
        min_match_tokens=8,
        **kwargs,
    )


def complete(r, tokens, success=True):
    d = r.route(tokens)
    r.finish(d.reservation, success=success, prompt_tokens=len(tokens), cached_tokens=0)
    return d


def test_common_short_prefix_branches_and_balances_cold_placement():
    r = router()
    requests = [[1, 2, 3, 4] + [100 + i] * 16 for i in range(128)]
    decisions = [complete(r, tokens) for tokens in requests]
    assert [sum(d.rank == rank for d in decisions) for rank in range(4)] == [32] * 4
    for tokens, original in zip(requests, decisions):
        d = complete(r, tokens)
        assert d.rank == original.rank
        assert d.matched_tokens == 20


def test_pending_and_failures_never_register_hints():
    r = router()
    tokens = list(range(20))
    a, b = r.route(tokens), r.route(tokens)
    assert a.rank != b.rank
    assert a.candidate_matches == b.candidate_matches == (0, 0, 0, 0)
    r.finish(b.reservation, success=False)
    r.finish(a.reservation, success=False)
    c = r.route(tokens)
    assert c.candidate_matches == (0, 0, 0, 0)
    r.finish(c.reservation, success=True)
    d = complete(r, tokens)
    assert d.rank == c.rank and d.matched_tokens == 20


def test_reset_blocks_stale_completion_and_duplicate_finish_preserves_load():
    r = router()
    tokens = list(range(20))
    a = complete(r, tokens)
    pending = r.route(tokens)
    r.reset_rank(a.rank)
    r.finish(pending.reservation, success=True)
    d = r.route(tokens)
    assert d.candidate_matches == (0, 0, 0, 0)
    r.finish(d.reservation, success=False)
    with pytest.raises(ValueError, match="already finished"):
        r.finish(d.reservation, success=True)
    assert r.loads() == (RankLoad(0, 0),) * 4


def test_bulk_strict_encoding_preserves_hashes_routes_and_owned_snapshots():
    original, candidate = router(), router(token_encoding="bulk_strict")
    assert original.token_encoding == "loop"
    values = [0, 0xFFFFFFFF] + list(range(18))
    for supplied in (values, tuple(values), array("I", values), values + [900] * 4):
        assert original._prefixes(supplied) == candidate._prefixes(supplied)
        before, after = complete(original, supplied), complete(candidate, supplied)
        assert (
            before.rank,
            before.matched_tokens,
            before.candidate_matches,
            before.reason,
            before.loads_before,
            before.loads_after,
        ) == (
            after.rank,
            after.matched_tokens,
            after.candidate_matches,
            after.reason,
            after.loads_before,
            after.loads_after,
        )
    mutable = list(values)
    decision = candidate.route(mutable)
    expected = original._prefixes(mutable)[1]
    mutable[0] = 123
    assert candidate._pending[decision.reservation]._prefixes == expected
    candidate.finish(decision.reservation, success=False)
