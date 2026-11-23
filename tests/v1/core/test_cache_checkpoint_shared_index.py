# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import uuid

import pytest

from vllm.v1.checkpoint_routing.cache_aware_routing import CacheAwareRouter
from vllm.v1.checkpoint_routing.cache_checkpoint_shared_index import (
    SharedCheckpointIndex,
)
from vllm.v1.core.cache_checkpoint_events import Checkpoint, CheckpointEvent

NAMESPACE = {"tenant": "trusted-a", "model": "revision-a"}
BOOTS = [str(uuid.uuid4()) for _ in range(4)]
OTHER_BOOT = str(uuid.uuid4())


def setup():
    index = SharedCheckpointIndex(4, NAMESPACE, block_size=4)
    router = CacheAwareRouter(1, NAMESPACE, block_size=4)
    _, prefixes = router._prefixes(list(range(24)))
    for rank, boot in enumerate(BOOTS):
        index.reinitialize(rank, boot_id=boot, epoch=0, seq=0, bundles={})
    return index, prefixes


def event(
    index,
    rank,
    seq,
    kind="Stored",
    *,
    bundle="one",
    checkpoint=None,
    epoch=0,
    boot_id=None,
    watermark_seq=None,
):
    state = index.snapshot()["ranks"][rank]
    return CheckpointEvent(
        rank,
        state["namespace_sha256"],
        boot_id or BOOTS[rank],
        epoch,
        seq,
        kind,
        bundle,
        checkpoint,
        watermark_seq,
    )


def test_four_ranks_are_independent_and_query_is_read_only():
    index, prefixes = setup()
    index.apply(event(index, 0, 1, checkpoint=Checkpoint(8, prefixes[1])))
    index.apply(event(index, 1, 1, checkpoint=Checkpoint(16, prefixes[3])))
    index.apply(event(index, 2, 1, checkpoint=Checkpoint(20, prefixes[4])))
    assert index.longest_by_rank(prefixes) == (8, 16, 20, 0)
    before = index.snapshot()
    assert index.exact_matches(prefixes) == (8, 16, 20, 0)
    assert index.snapshot() == before


def test_rank_failure_does_not_poison_other_ranks():
    index, prefixes = setup()
    index.apply(event(index, 0, 1, checkpoint=Checkpoint(8, prefixes[1])))
    index.apply(event(index, 1, 1, checkpoint=Checkpoint(16, prefixes[3])))
    with pytest.raises(ValueError, match="gap"):
        index.apply(event(index, 0, 3, checkpoint=Checkpoint(20, prefixes[4])))
    assert index.longest(0, prefixes) == 0
    assert index.longest(1, prefixes) == 16
    states = index.snapshot()["ranks"]
    assert not states[0]["trusted"]
    assert states[1]["trusted"]


def test_restart_requires_rank_local_handoff_and_snapshot():
    index, prefixes = setup()
    index.apply(event(index, 2, 1, checkpoint=Checkpoint(20, prefixes[4])))
    replacement = str(uuid.uuid4())
    with pytest.raises(ValueError, match="handoff"):
        index.reinitialize(2, boot_id=replacement, epoch=0, seq=0, bundles={})
    index.handoff_boot(2, replacement)
    index.reinitialize(2, boot_id=replacement, epoch=0, seq=0, bundles={})
    assert index.longest(2, prefixes) == 0
    assert index.longest(1, prefixes) == 0
    old = event(index, 2, 1, checkpoint=Checkpoint(20, prefixes[4]))
    with pytest.raises(ValueError, match="retired"):
        index.apply(old)


@pytest.mark.parametrize(
    ("notice", "message"),
    [
        ({"kind": "Heartbeat", "bundle": None}, "watermark_seq must"),
        ({"kind": "Stored", "bundle": None}, "bundle_id must"),
        ({"kind": "Stored"}, "checkpoint requires"),
        ({"kind": "Removed", "bundle": None}, "bundle_id must"),
    ],
)
def test_missing_event_payload_invalidates_rank(notice, message):
    index, prefixes = setup()
    index.apply(event(index, 0, 1, checkpoint=Checkpoint(8, prefixes[1])))
    index.apply(event(index, 1, 1, checkpoint=Checkpoint(8, prefixes[1])))
    with pytest.raises(ValueError, match=message):
        index.apply(event(index, 0, 2, **notice))
    assert index.longest_by_rank(prefixes)[:2] == (0, 8)
    assert not index.rank_snapshot(0)["trusted"]
