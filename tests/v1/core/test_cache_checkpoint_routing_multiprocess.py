# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU integration: four spawned frontends, one real UDS routing authority.

Engine completion is explicitly simulated with the two real coordinator RPCs.
This checks process coordination, not GPU execution or physical KV residency.
"""

import asyncio
import gc
import json
import multiprocessing
import os
from dataclasses import asdict
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from vllm.v1.checkpoint_routing.cache_aware_routing import CacheAwareRouter
from vllm.v1.checkpoint_routing.cache_checkpoint_coordinator import (
    CheckpointCoordinator,
)
from vllm.v1.checkpoint_routing.cache_checkpoint_frontend import (
    install_checkpoint_routing,
)
from vllm.v1.checkpoint_routing.cache_checkpoint_ipc import (
    CheckpointIPCClient,
    CheckpointIPCRemoteError,
    CheckpointIPCServer,
    CheckpointIPCTransportError,
)
from vllm.v1.checkpoint_routing.cache_checkpoint_live import _LiveSink
from vllm.v1.checkpoint_routing.cache_checkpoint_shared_index import (
    SharedCheckpointIndex,
)
from vllm.v1.core.cache_checkpoint_publisher import EngineCheckpointPublisher

NAMESPACE = {"model": "cpu-process-test", "tenant": "trusted-test"}
RANKS = 4
BLOCK = 64
PREFIX_LENGTH = 4096


def _reservation_message(identity, tokens):
    hasher = CacheAwareRouter(
        RANKS, NAMESPACE, block_size=BLOCK, token_encoding="bulk_strict"
    )
    count, prefixes = hasher._prefixes(tokens)
    return {
        "op": "route_reserve",
        "request_id": identity,
        "namespace_sha256": hasher._namespace_hash.hex(),
        "block_size": BLOCK,
        "prompt_tokens": count,
        "prefixes": [value.hex() for value in prefixes],
    }


def _request(identity, tokens, session_id=None):
    return SimpleNamespace(
        request_id=identity,
        prompt_token_ids=tokens,
        data_parallel_rank=None,
        sampling_params=SimpleNamespace(n=1),
        session_id=session_id,
    )


def _complete(client, request_id, rank, *, success_first):
    """Simulate both engine facts in either order; never infer from HTTP close."""
    if success_first:
        client.call("request_success", request_id=request_id)
    completed = client.call("engine_finished", rank=rank, request_ids=[request_id])
    if not success_first:
        client.call("request_success", request_id=request_id)
    duplicate = client.call("engine_finished", rank=rank, request_ids=[request_id])
    assert completed["finished_request_ids"] == [request_id]
    assert duplicate["finished_request_ids"] == []
    assert duplicate["duplicate_request_ids"] == [request_id]


def _frontend_worker(path, worker_index, barrier, results):
    client = CheckpointIPCClient(path, timeout_s=5)
    rows: list[dict] = []
    dispatched = []

    class LLM:
        async def _add_request(self, request, parent_req=None, index=0):
            dispatched.append((request.request_id, request.data_parallel_rank))
            return request.request_id

    undo = install_checkpoint_routing(
        LLM,
        namespace=NAMESPACE,
        rank_count=RANKS,
        block_size=BLOCK,
        rpc=lambda message: client.call(**message),
        record=rows.append,
    )
    try:
        # Four different processes race the identical request ID. Only one
        # authority reservation may exist, even when all four receive replies.
        common_tokens = [900_000 + i for i in range(PREFIX_LENGTH)]
        shared_message = _reservation_message("same-id", common_tokens)
        barrier.wait(timeout=15)
        common = client.call(**shared_message)
        barrier.wait(timeout=15)
        common_snapshot = client.call("inspect")["routing"]
        barrier.wait(timeout=15)
        if worker_index == 0:
            client.call("submission_update", request_id="same-id", state="submitted")
            _complete(client, "same-id", common["rank"], success_first=True)
        barrier.wait(timeout=15)
        common_replay = client.call(**shared_message)
        conflicting = _reservation_message("same-id", common_tokens + [123])
        try:
            client.call(**conflicting)
        except CheckpointIPCRemoteError:
            conflict_rejected = True
        else:
            conflict_rejected = False

        # Each worker's first token differs, so these four prefixes are truly
        # independent. All remain inflight until every process has submitted.
        tokens = [worker_index * 100_000 + i for i in range(PREFIX_LENGTH)]
        cold_id = f"cold-{worker_index}"
        cold_request = _request(cold_id, tokens)
        asyncio.run(LLM()._add_request(cold_request))
        barrier.wait(timeout=15)
        cold_snapshot = client.call("inspect")["routing"]
        barrier.wait(timeout=15)
        _complete(
            client,
            cold_id,
            cold_request.data_parallel_rank,
            success_first=worker_index % 2 == 0,
        )
        barrier.wait(timeout=15)
        after_cold = client.call("inspect")["routing"]
        barrier.wait(timeout=15)

        # A fresh request ID with the same long content prefix must return to
        # its successful owner, without any session ID or explicit rank.
        warm_id = f"warm-{worker_index}"
        warm_request = _request(
            warm_id,
            tokens + [800_000 + worker_index] * BLOCK,
            session_id=f"tree-{worker_index}",
        )
        asyncio.run(LLM()._add_request(warm_request))
        barrier.wait(timeout=15)
        warm_snapshot = client.call("inspect")["routing"]
        barrier.wait(timeout=15)
        _complete(
            client,
            warm_id,
            warm_request.data_parallel_rank,
            success_first=worker_index % 2 != 0,
        )
        barrier.wait(timeout=15)
        final_snapshot = client.call("inspect")["routing"]
        results.put(
            {
                "pid": os.getpid(),
                "worker": worker_index,
                "common": common,
                "common_replay": common_replay,
                "common_snapshot": common_snapshot,
                "conflict_rejected": conflict_rejected,
                "cold_snapshot": cold_snapshot,
                "after_cold": after_cold,
                "warm_snapshot": warm_snapshot,
                "final_snapshot": final_snapshot,
                "cold_rank": cold_request.data_parallel_rank,
                "warm_rank": warm_request.data_parallel_rank,
                "rows": rows,
                "dispatched": dispatched,
            }
        )
    finally:
        undo()


def _assert_no_inflight(snapshot):
    assert snapshot["pending_request_ids"] == []
    assert snapshot["awaiting_success_request_ids"] == []
    assert all(
        rank["inflight"] == 0
        and rank["prompt_tokens"] == 0
        and rank["reserved_uncached_tokens"] == 0
        for rank in snapshot["ranks"]
    )


def test_four_process_routing_shares_atomic_load_and_success_history(tmp_path):
    index = SharedCheckpointIndex(RANKS, NAMESPACE, block_size=BLOCK)
    router = CacheAwareRouter(
        RANKS, NAMESPACE, block_size=BLOCK, token_encoding="bulk_strict"
    )
    authority = CheckpointCoordinator(index, router=router)
    context = multiprocessing.get_context("spawn")
    barrier, results = context.Barrier(RANKS), context.Queue()
    path = str(tmp_path / "routing.sock")
    workers = []
    with CheckpointIPCServer(path, authority):
        try:
            workers = [
                context.Process(
                    target=_frontend_worker, args=(path, i, barrier, results)
                )
                for i in range(RANKS)
            ]
            for worker in workers:
                worker.start()
            observed = [results.get(timeout=30) for _ in workers]
            for worker in workers:
                worker.join(10)
                assert worker.exitcode == 0
            assert len({result["pid"] for result in observed}) == RANKS

            first = [result["common"] for result in observed]
            assert sum(not decision["idempotent"] for decision in first) == 1
            assert len({decision["reservation"] for decision in first}) == 1
            assert len({decision["rank"] for decision in first}) == 1
            assert sorted(result["cold_rank"] for result in observed) == list(
                range(RANKS)
            )
            assert len(authority({"op": "inspect"})["routing"]["request_states"]) == 9

            for result in observed:
                common_snapshot = result["common_snapshot"]
                assert sum(rank["inflight"] for rank in common_snapshot["ranks"]) == 1
                assert len(common_snapshot["request_states"]) == 1
                assert result["common_replay"]["idempotent"] is True
                assert result["common_replay"]["engine_finished"] is True
                assert result["conflict_rejected"] is True

                cold_snapshot = result["cold_snapshot"]
                assert all(rank["inflight"] == 1 for rank in cold_snapshot["ranks"])
                assert all(
                    rank["prompt_tokens"] == PREFIX_LENGTH
                    for rank in cold_snapshot["ranks"]
                )
                assert len(cold_snapshot["pending_request_ids"]) == RANKS
                _assert_no_inflight(result["after_cold"])
                assert result["warm_rank"] == result["cold_rank"]
                assert all(
                    rank["inflight"] == 1
                    and rank["prompt_tokens"] == PREFIX_LENGTH + BLOCK
                    for rank in result["warm_snapshot"]["ranks"]
                )
                _assert_no_inflight(result["final_snapshot"])
                assert all(
                    state["engine_finished"]
                    and state["request_success"]
                    and state["history_registered"]
                    for state in result["final_snapshot"]["request_states"].values()
                )

                assert len(result["dispatched"]) == 2
                cold_row, warm_row = result["rows"]
                assert cold_row["valid"] and warm_row["valid"]
                assert cold_row["decision"]["matched_tokens"] == 0
                assert warm_row["decision"]["matched_tokens"] == PREFIX_LENGTH
                assert (
                    warm_row["decision"]["historical_matches"][result["cold_rank"]]
                    == PREFIX_LENGTH
                )
                assert warm_row["decision"]["announced_matches"] == [0] * RANKS
                assert warm_row["decision"]["rank"] == result["cold_rank"]
            _assert_no_inflight(authority({"op": "inspect"})["routing"])
        finally:
            for worker in workers:
                worker.join(2)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(5)
            results.close()
            results.join_thread()
    assert not Path(path).exists()


def test_completed_routing_receipts_expire_and_obey_the_count_limit():
    now = [0.0]
    index = SharedCheckpointIndex(
        RANKS, NAMESPACE, block_size=BLOCK, clock=lambda: now[0]
    )
    router = CacheAwareRouter(
        RANKS, NAMESPACE, block_size=BLOCK, token_encoding="bulk_strict"
    )
    authority = CheckpointCoordinator(
        index,
        router=router,
        clock=lambda: now[0],
        completed_receipt_ttl_s=10,
        max_completed_receipts=2,
    )
    tokens = [300_000 + i for i in range(PREFIX_LENGTH)]

    def complete(request_id):
        decision = authority(_reservation_message(request_id, tokens))
        authority(
            {"op": "submission_update", "request_id": request_id, "state": "submitted"}
        )
        authority({"op": "request_success", "request_id": request_id})
        authority(
            {
                "op": "engine_finished",
                "rank": decision["rank"],
                "request_ids": [request_id],
            }
        )

    for number in range(3):
        complete(f"completed-{number}")
    retained = authority({"op": "inspect"})["routing_request_states"]
    assert set(retained) == {"completed-1", "completed-2"}

    replay = _reservation_message("completed-2", tokens)
    assert authority(replay)["idempotent"]

    unknown_id = "still-active"
    decision = authority(_reservation_message(unknown_id, tokens))
    authority(
        {"op": "submission_update", "request_id": unknown_id, "state": "uncertain"}
    )
    now[0] = 11.0
    after_expiry = authority({"op": "inspect"})["routing_request_states"]
    assert set(after_expiry) == {unknown_id}
    assert after_expiry[unknown_id]["submission_state"] == "uncertain"

    replayed = authority(replay)
    assert not replayed["idempotent"]
    assert replayed["rank"] == decision["rank"]


def test_publishers_recover_over_1mib_request_ledger_and_keep_publishing(tmp_path):
    """An idle expiry must not fetch the unbounded diagnostic request ledger."""
    now = [0.0]
    index = SharedCheckpointIndex(
        RANKS, NAMESPACE, block_size=BLOCK, liveness_timeout_s=30, clock=lambda: now[0]
    )
    router = CacheAwareRouter(
        RANKS, NAMESPACE, block_size=BLOCK, token_encoding="bulk_strict"
    )
    authority = CheckpointCoordinator(
        index,
        router=router,
        clock=lambda: now[0],
        completed_receipt_ttl_s=3600,
        max_completed_receipts=8192,
    )
    path = str(tmp_path / "recovery.sock")
    config = {
        "rank_count": RANKS,
        "block_size": BLOCK,
        "socket_path": path,
        "rpc_timeout_s": 5,
        "trace_directory": str(tmp_path),
        "log_events": False,
    }
    publishers, sinks = [], []
    with CheckpointIPCServer(path, authority):
        client = CheckpointIPCClient(path)
        try:
            for rank in range(RANKS):
                engine = SimpleNamespace(epoch=0, bundles={})
                publisher = EngineCheckpointPublisher(
                    engine, rank, NAMESPACE, block_size=BLOCK
                )
                sink = _LiveSink(publisher, config, "cpu-test", index.namespace_sha256)
                sink.publish("snapshot", asdict(publisher.snapshot_and_resume()))
                publishers.append(publisher)
                sinks.append(sink)

            tokens = list(range(BLOCK))
            for number in range(4096):
                request_id = f"chatcmpl-0123456789abcdef-{number:08x}"
                decision = client.call(**_reservation_message(request_id, tokens))
                client.call(
                    "submission_update", request_id=request_id, state="submitted"
                )
                client.call(
                    "engine_terminal",
                    request_id=request_id,
                    rank=decision["rank"],
                    outcome="success",
                )
                client.call(
                    "engine_finished", rank=decision["rank"], request_ids=[request_id]
                )

            diagnostic = authority({"op": "inspect"})
            assert len(diagnostic["routing_request_states"]) == 4096
            assert len(json.dumps(diagnostic, separators=(",", ":")).encode()) > 1 << 20
            with pytest.raises(CheckpointIPCRemoteError, match="exceeds byte limit"):
                client.call("inspect")
            selected = client.call(
                "inspect_requests",
                request_ids=[
                    "0123456789abcdef-00000000",
                    "0123456789abcdef-00000fff",
                ],
            )
            assert set(selected["routing_request_states"]) == {
                "chatcmpl-0123456789abcdef-00000000",
                "chatcmpl-0123456789abcdef-00000fff",
            }
            with pytest.raises(
                CheckpointIPCRemoteError, match="unknown routing receipts"
            ):
                client.call(
                    "inspect_requests",
                    request_ids=["not-a-completed-request"],
                )
            summary = client.call("inspect_ranks")
            assert "routing" not in summary
            assert "routing_request_states" not in summary
            assert len(json.dumps(summary).encode()) < 16384

            # Same ordered publisher can resume after its 30s announcement
            # deadline elapsed; use a clock jump rather than sleeping.
            now[0] = 31.0
            for publisher, sink in zip(publishers, sinks):
                publisher.heartbeat()
                for event in publisher.drain():
                    sink.publish("event", asdict(event))
            recovered = client.call("inspect_ranks")
            for state, activity in zip(recovered["ranks"], recovered["publication"]):
                assert state["trusted"]
                assert state["seq"] == 1
                assert activity["snapshots_installed"] == 2
                assert activity["event_errors"] == 1
                assert (
                    "liveness expired" in activity["last_event_error"]["prior_reason"]
                )

            # New Stored and Heartbeat notices must still reach all four
            # receivers after the recovery snapshots covered rejected events.
            now[0] = 32.0
            for rank, (publisher, sink) in enumerate(zip(publishers, sinks)):
                key = f"bundle-{rank}"
                publisher.state.bundles[key] = object()
                assert publisher.registered(key, BLOCK, tokens)
                publisher.heartbeat()
                for event in publisher.drain():
                    sink.publish("event", asdict(event))
            after = client.call("inspect_ranks")
            _, prefixes = router._prefixes(tokens)
            assert index.exact_matches(prefixes) == (BLOCK,) * RANKS
            assert all(
                state["seq"] == 3 and state["trusted"] for state in after["ranks"]
            )
            assert all(row["events_applied"] == 2 for row in after["publication"])
            assert all(
                not publisher.inspection()["requires_snapshot"]
                for publisher in publishers
            )
            assert len(authority({"op": "inspect"})["routing_request_states"]) == 4096
            _assert_no_inflight(authority({"op": "inspect"})["routing"])
        finally:
            for sink in sinks:
                sink.close()

    logs = list(tmp_path.glob("*-recovery.jsonl"))
    assert len(logs) == RANKS
    for path in logs:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert [row["action"] for row in records] == [
            "snapshot_installed",
            "event_rejected",
            "snapshot_installed",
        ]
        assert records[-1]["reason"] == "remote_stream_untrusted"
        assert records[-1]["snapshot_seq"] == 1
        assert "stream untrusted" in records[-1]["recovery"]["error"]
        assert records[-1]["recovery"]["publication"]["event_errors"] == 1
    assert set(tmp_path.glob("engine-rank-*.jsonl")) == set(logs)


def test_owner_heartbeat_preserves_announcements_but_missing_sequence_is_visible(
    tmp_path, monkeypatch
):
    from vllm.v1.core import cache_checkpoint_hooks as hooks

    now = [0.0]
    monkeypatch.setattr(hooks, "time", SimpleNamespace(monotonic=lambda: now[0]))
    index = SharedCheckpointIndex(
        RANKS, NAMESPACE, block_size=BLOCK, liveness_timeout_s=30, clock=lambda: now[0]
    )
    router = CacheAwareRouter(
        RANKS, NAMESPACE, block_size=BLOCK, token_encoding="bulk_strict"
    )
    authority = CheckpointCoordinator(index, router=router, clock=lambda: now[0])
    path = str(tmp_path / "heartbeat.sock")
    engine = SimpleNamespace(epoch=0, bundles={"bundle": object()})
    publisher = EngineCheckpointPublisher(engine, 0, NAMESPACE, block_size=BLOCK)
    config = dict(
        rank_count=RANKS,
        block_size=BLOCK,
        socket_path=path,
        rpc_timeout_s=5,
        trace_directory=str(tmp_path),
        log_events=False,
    )
    with CheckpointIPCServer(path, authority):
        sink = _LiveSink(publisher, config, "cpu-test", index.namespace_sha256)
        try:
            trace = SimpleNamespace(
                error=None, live_sink=sink, last_live_publication=0.0
            )

            def publish(kind, record):
                sink.publish(kind, record)
                trace.last_live_publication = now[0]

            trace.write = publish
            engine._cache_checkpoint_trace = trace
            engine._cache_checkpoint_publisher = publisher
            tokens = list(range(PREFIX_LENGTH))
            publish("snapshot", asdict(publisher.snapshot_and_resume()))
            publisher.registered("bundle", len(tokens), tokens)
            hooks._flush_trace(engine)
            initial = authority(_reservation_message("warm", tokens))
            assert initial["reason"] == "announced_checkpoint"
            _complete(CheckpointIPCClient(path), "warm", 0, success_first=True)

            poll = hooks.live_heartbeat(publisher)
            for elapsed in range(1, 66):
                now[0] = float(elapsed)
                poll()
            assert index.rank_snapshot(0)["trusted"]
            assert (
                authority({"op": "inspect_ranks"})["publication"][0]["events_applied"]
                == 14
            )

            now[0] = 95.0
            held = authority(_reservation_message("during-expiry", tokens))
            assert held["reason"] == "historical_prefix_hint"
            assert held["rank"] == initial["rank"]
            poll()
            healed = authority({"op": "inspect_ranks"})["publication"][0]
            assert healed["liveness_rejections"] == 1
            assert healed["other_event_errors"] == 0

            # Dropping one real event while the engine was active must remain visible.
            publisher.heartbeat()
            publisher.drain()
            now[0] = 100.0
            poll()
            healed = authority({"op": "inspect_ranks"})["publication"][0]
            assert healed["event_errors"] == 2
            assert healed["liveness_rejections"] == 1
            assert healed["other_event_errors"] == 1
            assert healed["last_event_error"]["message"].startswith(
                "event sequence gap"
            )
            assert index.rank_snapshot(0)["trusted"]
        finally:
            sink.close()


def test_live_heartbeat_retention_and_timeout_replay(tmp_path):
    """Exercise the live channel. Set DSV4_HEARTBEAT_STRESS=1 for 5.8 simulated days."""
    stress = os.environ.get("DSV4_HEARTBEAT_STRESS") == "1"
    interval = 5_000 if stress else 1_000
    ticks = 20 * interval if stress else 4 * interval
    reload_at = ticks // 2
    now = [0.0]
    index = SharedCheckpointIndex(
        RANKS, NAMESPACE, block_size=BLOCK, liveness_timeout_s=30, clock=lambda: now[0]
    )
    router = CacheAwareRouter(
        RANKS, NAMESPACE, block_size=BLOCK, token_encoding="bulk_strict"
    )
    authority = CheckpointCoordinator(index, router=router, clock=lambda: now[0])
    path = str(tmp_path / "retention.sock")
    config = dict(
        rank_count=RANKS,
        block_size=BLOCK,
        socket_path=path,
        rpc_timeout_s=5,
        trace_directory=str(tmp_path),
        log_events=False,
    )
    reply_delayed = Event()
    release_reply = Event()
    delayed_seq = None

    def handle(request):
        result = authority(request)
        if (
            request["op"] == "event"
            and request["rank"] == 0
            and request["event_record"]["seq"] == delayed_seq
            and result["applied"]
        ):
            reply_delayed.set()
            release_reply.wait(5)
        return result

    tokens = tuple(range(BLOCK))
    reservation = _reservation_message("placeholder", tokens)
    publishers, sinks, rss_kib = [], [], []
    sequence = 0
    with CheckpointIPCServer(path, handle):
        client = CheckpointIPCClient(path)
        try:
            for rank in range(RANKS):
                engine = SimpleNamespace(epoch=0, bundles={})
                publisher = EngineCheckpointPublisher(
                    engine, rank, NAMESPACE, block_size=BLOCK
                )
                sink = _LiveSink(publisher, config, "cpu-test", index.namespace_sha256)
                publishers.append(publisher)
                sinks.append(sink)
                sink.publish("snapshot", asdict(publisher.snapshot_and_resume()))

            for tick in range(1, ticks + 1):
                # Cover an idle period longer than 60 seconds.
                active = tick % interval >= 14 or tick == reload_at
                heartbeat_seq = sequence + 1
                sequence += 5 if active else 1
                for rank, (publisher, sink) in enumerate(zip(publishers, sinks)):
                    now[0] = 5.0 * tick + rank
                    assert publisher.heartbeat().seq == heartbeat_seq
                    if active:
                        for key in range(2):
                            publisher.state.bundles[key] = object()
                            assert publisher.registered(key, BLOCK, tokens)
                            del publisher.state.bundles[key]
                            assert publisher.removed(key)
                    for event in publisher.drain():
                        if (
                            rank == 0
                            and tick == reload_at + 1
                            and event.kind == "Heartbeat"
                        ):
                            delayed_seq = event.seq
                            normal_client = sink.client
                            sink.client = CheckpointIPCClient(path, timeout_s=0.5)
                            try:
                                with pytest.raises(
                                    CheckpointIPCTransportError
                                ) as timeout:
                                    sink.publish("event", asdict(event))
                                assert isinstance(timeout.value.__cause__, TimeoutError)
                                assert reply_delayed.is_set()
                            finally:
                                sink.client = normal_client
                                release_reply.set()
                            before = client.call("inspect_ranks")["ranks"][0]
                            assert before["seq"] == event.seq
                            assert client.call(
                                "event", rank=0, event_record=asdict(event)
                            ) == {"applied": False}
                            assert (
                                client.call("inspect_ranks")["ranks"][0]["seq"]
                                == event.seq
                            )
                        else:
                            sink.publish("event", asdict(event))

                if tick == reload_at:
                    sinks[0].publish(
                        "snapshot", asdict(publishers[0].snapshot_and_resume())
                    )

                if tick % interval == 0:
                    # Fill and overrun the receipt cap at each fixed-clock sample.
                    for number in range(1_200):
                        request_id = f"heartbeat-{tick}-{number}"
                        decision = client.call(
                            **{**reservation, "request_id": request_id}
                        )
                        client.call(
                            "submission_update",
                            request_id=request_id,
                            state="submitted",
                        )
                        client.call(
                            "engine_terminal",
                            request_id=request_id,
                            rank=decision["rank"],
                            outcome="success",
                        )
                        client.call(
                            "engine_finished",
                            rank=decision["rank"],
                            request_ids=[request_id],
                        )
                    state = client.call("inspect_ranks")
                    assert state["retained_events"] == [
                        0 if tick == reload_at else 4_096,
                        4_096,
                        4_096,
                        4_096,
                    ]
                    assert state["receipt_counts"]["total"] == 1_024
                    assert state["receipt_counts"]["pending"] == 0
                    assert state["pending_snapshot_ranks"] == []
                    for rank, (row, activity) in enumerate(
                        zip(state["ranks"], state["publication"])
                    ):
                        assert row["trusted"] and row["seq"] == sequence
                        assert activity["events_applied"] == sequence
                        assert activity["event_errors"] == 0
                        assert activity["snapshots_installed"] == 1 + (
                            rank == 0 and tick >= reload_at
                        )
                    gc.collect()
                    rss_line = next(
                        line
                        for line in Path("/proc/self/status").read_text().splitlines()
                        if line.startswith("VmRSS:")
                    )
                    rss_kib.append(int(rss_line.split()[1]))
        finally:
            release_reply.set()
            for sink in sinks:
                sink.close()

    print(
        f"checkpoint heartbeat events per rank: {sequence}, "
        f"RSS after warmup (KiB): {rss_kib}"
    )
    assert reply_delayed.is_set()
    assert max(rss_kib) - min(rss_kib) <= 8 * 1024


def test_snapshot_reloads_do_not_retain_nonces_in_the_engine(tmp_path):
    index = SharedCheckpointIndex(RANKS, NAMESPACE, block_size=BLOCK)
    authority = CheckpointCoordinator(index)
    socket_path = tmp_path / "nonce.sock"
    engine = SimpleNamespace(epoch=0, bundles={})
    publisher = EngineCheckpointPublisher(engine, 0, NAMESPACE, block_size=BLOCK)
    config = dict(
        rank_count=RANKS,
        block_size=BLOCK,
        socket_path=socket_path,
        rpc_timeout_s=5,
        trace_directory=str(tmp_path),
        log_events=False,
    )

    with CheckpointIPCServer(socket_path, authority):
        sink = _LiveSink(publisher, config, "cpu-test", index.namespace_sha256)
        try:
            for _ in range(513):
                sink.publish("snapshot", asdict(publisher.snapshot_and_resume()))
            assert not getattr(sink, "nonces", ())
            inspection = sink.client.call("inspect_ranks")
            assert inspection["publication"][0]["snapshots_installed"] == 513

            challenge = sink.client.call("begin_snapshot", rank=0)
            snapshot = asdict(publisher.snapshot_and_resume())
            install = dict(rank=0, nonce=challenge["nonce"], snapshot=snapshot)
            assert sink.client.call("install_snapshot", **install)["installed"]
            with pytest.raises(CheckpointIPCRemoteError, match="already consumed"):
                sink.client.call("install_snapshot", **install)
        finally:
            sink.close()
