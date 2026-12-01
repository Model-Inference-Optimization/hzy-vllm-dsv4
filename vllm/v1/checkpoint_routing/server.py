# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Independent shared cache-checkpoint authority."""

import argparse
import json
import os
import signal
import time
from pathlib import Path

from vllm.v1.core.cache_checkpoint_events import LIVENESS_EXPIRED


def serve(stage, plan, shared_config):
    """Serve the shared routing authority on the configured Unix socket."""
    from .cache_checkpoint_coordinator import CheckpointCoordinator
    from .cache_checkpoint_ipc import CheckpointIPCServer
    from .cache_checkpoint_shared_index import SharedCheckpointIndex

    online = "shared_routing" in plan
    options = plan["shared_routing" if online else "shared_shadow"]
    # Each serialized RPC is evaluated at its recorded receiver timestamp.
    # The same clock drives liveness and nonce deadlines, making CPU replay exact.
    observed_clock = [time.monotonic()]
    index = SharedCheckpointIndex(
        4,
        plan["namespace"],
        block_size=256,
        liveness_timeout_s=options["liveness_timeout_s"],
        clock=lambda: observed_clock[0],
    )
    routing = {}
    if online:
        from .cache_aware_routing import CacheAwareRouter
        from .workload import SNAPSHOT_ENV, WorkloadRouter

        snapshots = os.environ.get(SNAPSHOT_ENV)
        router_options = {
            key: options[key]
            for key in (
                "max_load_skew",
                "min_match_tokens",
                "min_match_fraction",
                "max_hint_blocks_per_rank",
                "token_encoding",
            )
        }
        if snapshots:
            router: CacheAwareRouter = WorkloadRouter(
                4,
                plan["namespace"],
                block_size=256,
                snapshot_dir=snapshots,
                **router_options,
            )
        else:
            router = CacheAwareRouter(
                4,
                plan["namespace"],
                block_size=256,
                **router_options,
            )
        routing = {"router": router, "use_announcements": options["use_announcements"]}
    coordinator = CheckpointCoordinator(
        index,
        clock=lambda: observed_clock[0],
        snapshot_fetch_timeout_s=options["snapshot_fetch_timeout_s"],
        **routing,
    )
    stream = (
        (stage / "shared-rpc.jsonl").open("x", encoding="utf-8")
        if plan.get("purpose", "diagnostic") == "diagnostic"
        else None
    )

    route_evidence = plan.get("record_route_liveness", False)
    if route_evidence:
        if stream is not None:
            stream.close()
        stream = (stage / "route-liveness.jsonl").open("x", encoding="utf-8")

    def handle(request):
        start = time.monotonic_ns()
        observed_clock[0] = start / 1_000_000_000
        if stream is None:
            return coordinator(request)
        if route_evidence:
            result = coordinator(request)
            if request["op"] == "route_reserve":
                fields = (
                    "request_id",
                    "rank",
                    "reason",
                    "announced_matches",
                    "historical_matches",
                    "idempotent",
                )
                stream.write(
                    json.dumps(
                        dict(
                            monotonic_ns=start,
                            expired_ranks=[
                                r["rank"]
                                for r in index.snapshot()["ranks"]
                                if r["reason"] == LIVENESS_EXPIRED
                            ],
                            **{name: result[name] for name in fields},
                        ),
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            return result
        receipt = {
            "schema": "cache-checkpoint-rpc-receipt-v1",
            "start_monotonic_ns": start,
            "request": request,
        }
        try:
            result = coordinator(request)
            receipt["result"] = result
            return result
        except Exception as exc:
            receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            receipt["end_monotonic_ns"] = time.monotonic_ns()
            stream.write(
                json.dumps(receipt, separators=(",", ":"), allow_nan=False) + "\n"
            )
            stream.flush()

    server = CheckpointIPCServer(
        shared_config["socket_path"], handle, timeout_s=options["rpc_timeout_s"]
    )
    try:
        server.serve_forever()
    finally:
        server.close()
        if stream is not None:
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--shared-config", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()

    def terminate(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    serve(
        args.stage,
        json.loads(args.plan.read_text()),
        json.loads(args.shared_config.read_text()),
    )


if __name__ == "__main__":
    main()
