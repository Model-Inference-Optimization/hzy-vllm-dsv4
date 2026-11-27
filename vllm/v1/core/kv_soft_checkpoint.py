# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Budgeted eviction preference for verified local Full/SWA checkpoints.

Copied into a private vLLM overlay by the builder. This module never mutates
KV references, hashes, returned computed blocks, or the total free capacity.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter, OrderedDict

from vllm.v1.core import cache_checkpoint_hooks


class SoftCheckpointQueue:
    """Two original intrusive queues; ordinary victims precede protected ones."""

    def __init__(self, ordinary, state):
        self.ordinary = ordinary
        self.protected = type(ordinary)([])
        self.state = state
        self.protected_ids = set()

    @property
    def num_free_blocks(self):
        return self.ordinary.num_free_blocks + self.protected.num_free_blocks

    def _queue(self, block):
        return self.protected if block.block_id in self.protected_ids else self.ordinary

    def remove(self, block):
        self._queue(block).remove(block)
        self.protected_ids.discard(block.block_id)

    def popleft(self):
        return self.popleft_n(1)[0]

    def popleft_n(self, count):
        assert count <= self.num_free_blocks
        ordinary_count = min(count, self.ordinary.num_free_blocks)
        result = self.ordinary.popleft_n(ordinary_count)
        fallback = self.protected.popleft_n(count - ordinary_count)
        self.state.metrics["protected_victims"] += len(fallback)
        for block in fallback:
            self.protected_ids.remove(block.block_id)
        return result + fallback

    def append(self, block):
        self.append_n([block])

    def append_n(self, blocks):
        ordinary, protected = [], []
        for block in blocks:
            if self.state.is_protected(block):
                protected.append(block)
                self.protected_ids.add(block.block_id)
            else:
                ordinary.append(block)
        self.ordinary.append_n(ordinary)
        self.protected.append_n(protected)

    def prepend_n(self, blocks):
        # Unhashed pages always stay ordinary. A protected cached page follows
        # the protected queue's FIFO convention even if passed to prepend.
        ordinary, protected = [], []
        for block in blocks:
            if self.state.is_protected(block):
                protected.append(block)
                self.protected_ids.add(block.block_id)
            else:
                ordinary.append(block)
        self.ordinary.prepend_n(ordinary)
        self.protected.append_n(protected)

    def promote(self, block):
        if block.ref_cnt == 0 and block.block_id not in self.protected_ids:
            self.ordinary.remove(block)
            self.protected.append(block)
            self.protected_ids.add(block.block_id)

    def demote(self, block):
        if block.block_id in self.protected_ids:
            self.protected.remove(block)
            self.protected_ids.remove(block.block_id)
            self.ordinary.append(block)

    def get_all_free_blocks(self):
        return (
            self.ordinary.get_all_free_blocks() + self.protected.get_all_free_blocks()
        )

    def iter_blocks_after(self, cursor):
        if cursor is not None and cursor.block_id in self.protected_ids:
            yield from self.protected.iter_blocks_after(cursor)
        else:
            yield from self.ordinary.iter_blocks_after(cursor)
            yield from self.protected.iter_blocks_after(None)


class SoftCheckpointState:
    """Complete bundle LRU, with physical-page sharing and bounded metadata."""

    def __init__(self, pool, budget):
        if not 0 <= budget < pool.num_gpu_blocks:
            raise ValueError("Soft checkpoint page budget must exclude the null block")
        self.pool = pool
        self.budget = budget
        self.bundles = OrderedDict()
        self.owners = {}  # physical ID -> set of complete-bundle identities
        self.expected = {}  # physical ID -> original primary cache key
        self.requests = {}  # request ID -> had positive admission / registered
        self.memberships = 0
        self.metrics: Counter[str] = Counter()
        self.epoch = 0
        self.queue = SoftCheckpointQueue(pool.free_block_queue, self)
        pool.free_block_queue = self.queue

    def is_protected(self, block):
        return (
            block.block_id in self.expected
            and self.expected[block.block_id] == block.block_hash
        )

    def drop(self, key):
        blocks = self.bundles.pop(key)
        self.memberships -= len(blocks)
        released = []
        for block in blocks:
            owners = self.owners[block.block_id]
            owners.remove(key)
            if not owners:
                del self.owners[block.block_id]
                del self.expected[block.block_id]
                self.queue.demote(block)
                released.append(block.block_id)
        cache_checkpoint_hooks.removed(self, key)
        return released

    def invalidate(self, block):
        # Called before a physical page loses/repoints any cache key. Drop all
        # affected complete bundles, including shared-page owners.
        keys = tuple(self.owners.get(block.block_id, ()))
        self.metrics["invalidated_bundles"] += len(keys)
        for key in keys:
            self.drop(key)

    def clear(self):
        for key in list(self.bundles):
            self.drop(key)
        self.requests.clear()
        self.metrics.clear()
        self.epoch += 1
        self.report("cache_reset")

    def report(self, event, request_id=None):
        # One compact line per completed request/reset, never per block/hash.
        # This candidate is a mechanism diagnostic; log cost is part of any
        # measured candidate run and must not be subtracted from its timings.
        fields = {
            "event": event,
            "time_ns": time.time_ns(),
            "epoch": self.epoch,
            "request_id": request_id,
            "budget_pages": self.budget,
            "bundles": len(self.bundles),
            "protected_pages": len(self.owners),
            "memberships": self.memberships,
            "free_blocks": self.pool.get_num_free_blocks(),
            **{
                name: self.metrics[name]
                for name in (
                    "registered",
                    "refreshed",
                    "protected_victims",
                    "invalidated_bundles",
                    "budget_dropped_bundles",
                    "rejected_invalid",
                    "rejected_oversize",
                    "peak_protected_pages",
                    "peak_memberships",
                )
            },
        }
        if os.environ.get("V4FLASH_DP_CHECKPOINT_RANK_LOG") == "1":
            import multiprocessing

            import regex as re

            process_name = multiprocessing.current_process().name
            match = re.fullmatch(r"EngineCore_DP(\d+)", process_name)
            if match is None:
                raise RuntimeError(
                    "Cannot identify checkpoint DP rank: " + process_name
                )
            fields.update(dp_rank=int(match[1]), pid=os.getpid())
        print(
            "V4FLASH_SOFT_CHECKPOINT "
            + json.dumps(fields, ensure_ascii=True, separators=(",", ":")),
            flush=True,
        )

    def register(self, key, blocks):
        unique = {block.block_id: block for block in blocks}
        blocks = list(unique.values())
        if not blocks or any(
            block.is_null
            or block.pool is None
            or block.pool() is not self.pool
            or block.block_hash is None
            or self.pool.cached_block_hashes_by_block.get(block.block_id)
            for block in blocks
        ):
            self.metrics["rejected_invalid"] += 1
            return False
        if len(blocks) > self.budget:
            self.metrics["rejected_oversize"] += 1
            return False
        if key in self.bundles:
            old = self.bundles[key]
            if [b.block_id for b in old] == [b.block_id for b in blocks]:
                self.bundles.move_to_end(key)
                self.metrics["refreshed"] += 1
                return True
            self.drop(key)
        for block in blocks:
            if (
                block.block_id in self.expected
                and self.expected[block.block_id] != block.block_hash
            ):
                self.invalidate(block)
        fresh = sum(block.block_id not in self.owners for block in blocks)
        # Sharing cannot create unbounded overlapping-bundle metadata. Keep
        # total physical-page memberships <= twice the distinct-page budget.
        while self.bundles and (
            len(self.owners) + fresh > self.budget
            or self.memberships + len(blocks) > 2 * self.budget
        ):
            released = self.drop(next(iter(self.bundles)))
            self.metrics["budget_dropped_bundles"] += 1
            fresh += sum(block_id in unique for block_id in released)
        if len(self.owners) + fresh > self.budget:
            raise AssertionError("Complete-bundle page accounting drift")
        self.bundles[key] = blocks
        self.memberships += len(blocks)
        for block in blocks:
            self.owners.setdefault(block.block_id, set()).add(key)
            self.expected[block.block_id] = block.block_hash
            self.queue.promote(block)
        self.metrics["registered"] += 1
        self.metrics["peak_protected_pages"] = max(
            self.metrics["peak_protected_pages"], len(self.owners)
        )
        self.metrics["peak_memberships"] = max(
            self.metrics["peak_memberships"], self.memberships
        )
        return True


def install(pool):
    if os.environ.get("V4FLASH_KV_SOFT_CHECKPOINT") != "1":
        return
    if not pool.enable_caching:
        raise ValueError("Soft checkpoints require prefix caching")
    # Explicit launch snapshot, never a hardcoded hardware/model constant.
    budget = int(os.environ["V4FLASH_KV_SOFT_CHECKPOINT_PAGES"])
    pool._soft_checkpoint = SoftCheckpointState(pool, budget)


def state_for(coordinator):
    managers = coordinator.single_type_managers
    if not managers:
        return None
    state = getattr(managers[0].block_pool, "_soft_checkpoint", None)
    if state is None:
        return None
    if getattr(coordinator, "enable_partial_hash_hits", False) or any(
        type(manager).__name__ not in ("FullAttentionManager", "SlidingWindowManager")
        or manager.dcp_world_size != 1
        or manager.pcp_world_size != 1
        or manager.block_pool is not state.pool
        for manager in managers
    ):
        raise RuntimeError(
            "Soft checkpoint candidate requires one local Full/SWA pool, "
            "no partial hits or CP"
        )
    return state


def register_result(coordinator, block_hashes, result):
    """Re-verify exact local proof and register the original successful hit."""
    state = state_for(coordinator)
    if state is None or result[1] == 0:
        return False
    hit_blocks, hit, _ = result
    pool = state.pool
    selected, identity = {}, []
    for manager, adopted in zip(coordinator.single_type_managers, hit_blocks):
        group = manager.kv_cache_group_id
        if type(manager).__name__ == "FullAttentionManager":
            need = hit // manager.block_size
            if len(adopted) != need or any(block.is_null for block in adopted):
                return False
            group_blocks = list(adopted)
        else:
            size = manager.block_size
            if hit % size:
                return False
            need = type(manager)._contiguous_blocks_for_hit(
                manager.kv_cache_spec.sliding_window, size, manager.use_eagle
            )
            last = hit + (size if manager.use_eagle else 0)
            group_blocks = []
            for end in range(last - (need - 1) * size, last + 1, size):
                if end <= 0 or end % pool.hash_block_size:
                    return False
                cached = pool.get_cached_block(
                    block_hashes[end // pool.hash_block_size - 1], [group]
                )
                if cached is None:
                    return False
                group_blocks.append(cached[0])
        if not group_blocks:
            return False
        identity.append((group, group_blocks[-1].block_hash))
        for block in group_blocks:
            selected[block.block_id] = block
    key = (hit, tuple(identity))
    registered = state.register(key, list(selected.values()))
    if registered:
        cache_checkpoint_hooks.registered(
            coordinator, block_hashes, key, hit, hit_blocks
        )
    return registered


def admitted(coordinator, request_id, local_tokens, external_tokens):
    state = state_for(coordinator)
    if state is not None:
        # External blocks become eligible for local proof after the connector
        # finishes loading them. Suppress cold-prefill registration for this
        # admission, as for an existing local hit.
        state.requests[request_id] = local_tokens > 0 or external_tokens > 0


def finished(coordinator, request_id, event):
    state = state_for(coordinator)
    if state is not None:
        state.requests.pop(request_id, None)
        state.report(event, request_id)


def prefill_cached(coordinator, request, computed, boundaries):
    """Register one conservative complete checkpoint on cold prefill finish.

    A positive admission already registered its actual shared hit; replacing it
    with a unique continuation checkpoint would consume the budget pointlessly.
    """
    state = state_for(coordinator)
    if (
        state is None
        or computed < request.num_prompt_tokens
        or state.requests.get(request.request_id, False)
    ):
        return
    state.requests[request.request_id] = True
    candidates = [boundary for boundary in boundaries if boundary > 0]
    if not candidates:
        return
    recovery = min(candidates)
    # This call uses the unchanged fixed-point finder. Its post-query hook
    # registers only a fully verified result, possibly at a lower boundary.
    cache_checkpoint_hooks.lookup(coordinator, request, recovery)
