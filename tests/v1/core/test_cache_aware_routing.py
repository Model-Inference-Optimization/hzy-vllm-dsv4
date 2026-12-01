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


def workload_router(tmp_path, rank_count=4, **kwargs):
    from vllm.v1.checkpoint_routing.workload import WorkloadRouter

    return WorkloadRouter(rank_count, "tests", snapshot_dir=tmp_path, **kwargs)


def test_workload_first_token_releases_prefill_and_publishes_prefix(tmp_path):
    r = workload_router(tmp_path)
    prompt = list(range(2048))
    first = r.route(prompt)
    assert r.first_token(first.reservation, 0)
    assert r.loads()[first.rank] == RankLoad(1, 0, 2048, 0)
    second = r.route(prompt)
    assert second.rank == first.rank
    assert second.matched_tokens == 2048
    assert not r.first_token(first.reservation, 0)
    r.release(first.reservation)
    assert r.confirm_success(first.reservation)
    r.finish(second.reservation, success=False)


def test_workload_miss_invalidation_preserves_newer_prefixes(tmp_path):
    r = workload_router(tmp_path, rank_count=1)
    prompt = list(range(1024))
    original = complete(r, prompt)
    count, prefixes = r._prefixes(prompt)
    pending = r.reserve(count, prefixes)
    renewal = r.route(prompt[:512])
    assert r.first_token(renewal.reservation, 256)
    r.invalidate_missed_prefix(r._pending[pending.reservation], 256)
    result = r.route(prompt)
    assert result.rank == original.rank
    assert result.matched_tokens == 512


def test_workload_cold_routes_balance_live_reservations(tmp_path):
    r = workload_router(tmp_path)
    ranks = [r.route([i] * 512).rank for i in range(12)]
    assert ranks == [0, 1, 2, 3] * 3


@pytest.mark.parametrize("match,active", [(1024, 1), (2048, 9)])
def test_workload_short_reuse_does_not_override_active_load(tmp_path, match, active):
    import json

    now = [0.0]
    r = workload_router(tmp_path, rank_count=2, clock=lambda: now[0])
    prompt = list(range(match))
    assert complete(r, prompt).rank == 0
    now[0] = 1.0
    (tmp_path / "rank-0.json").write_text(
        json.dumps(
            dict(
                time=now[0],
                running=active,
                waiting=0,
                kv=0.25,
                requests={},
                token_budget=8192,
                max_seqs=256,
            )
        )
    )
    assert r.route(prompt + [100000] * 256).rank == 1


@pytest.mark.parametrize("active,expected", [(31, 0), (32, 1)])
def test_workload_beta_overrides_base_score_only_below_active_limit(
    tmp_path, active, expected
):
    import json

    now = [0.0]
    r = workload_router(tmp_path, rank_count=2, clock=lambda: now[0])
    prompt = list(range(65536))
    assert complete(r, prompt).rank == 0
    now[0] = 1.0
    base = dict(
        time=now[0],
        running=1,
        waiting=0,
        kv=0.25,
        token_budget=8192,
        max_seqs=256,
    )
    for rank, remaining in enumerate((70000, 0)):
        snapshot = base | {
            "running": active if rank == 0 else 1,
            "requests": {f"running-{rank}": [remaining, False]},
        }
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps(snapshot))
    chosen = r.route(prompt + [100000] * 256)
    assert chosen.rank == expected
    assert (chosen.reason == "workload_recompute_cost") == (expected == 0)
