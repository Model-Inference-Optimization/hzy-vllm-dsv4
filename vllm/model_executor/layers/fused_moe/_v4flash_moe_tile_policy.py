# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in exact-shape b12x plan policy; copied into a private vLLM overlay."""

import atexit
import hashlib
import importlib.metadata
import json
import os
import signal
import sys
import time
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from typing import Any, cast

FLAG = "V4FLASH_MOE_TILE_M32"
# Current inspected model/backend snapshot; this experiment is deliberately exact-shape.
SHAPE = (256, 512, 4096, 512, 6)
CAPABILITY = (12, 0)
EVIDENCE = "V4FLASH_MOE_TILE_EVIDENCE_DIR"
_STEP_COUNTS: dict[tuple[object, ...], int] = {}
_SIGNAL_INSTALLED = False
_EVIDENCE_HANDLE = None


def emit(event, **fields):
    global _EVIDENCE_HANDLE
    stat = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    record = dict(
        event=event,
        pid=os.getpid(),
        pgid=os.getpgrp(),
        start_ticks=stat[19],
        time_ns=time.time_ns(),
        **fields,
    )
    serialized = json.dumps(record, sort_keys=True)
    print("V4FLASH_MOE_TILE " + serialized, file=sys.stderr, flush=True)
    if os.environ.get(EVIDENCE):
        if _EVIDENCE_HANDLE is None:
            directory = Path(os.environ[EVIDENCE])
            directory.mkdir(parents=True, exist_ok=True)
            _EVIDENCE_HANDLE = (directory / f"worker-{os.getpid()}.jsonl").open("x")
        _EVIDENCE_HANDLE.write(serialized + "\n")
        _EVIDENCE_HANDLE.flush()


def eligible(shape, quant_mode, config):
    return (
        tuple(shape) == SHAPE
        and quant_mode == "w4a8_mx"
        and config.backend == "dynamic"
        and config.dynamic_route_mode == "grouped"
        and config.dynamic_tile_m == 16
    )


def plan_record(plan):
    plan = getattr(plan, "launch_plan", plan)
    # The dynamic ABI chunk ceiling is independent of this plan's token count.
    # plan_tp_moe_execution sizes routed_rows from T * topk, but overwrites
    # max_tokens_per_launch with the much larger safe ABI capacity.
    if (
        type(plan.routed_rows) is not int
        or type(plan.num_topk) is not int
        or plan.num_topk <= 0
        or plan.routed_rows % plan.num_topk
    ):
        raise RuntimeError("MoE plan has inconsistent routed-row token geometry")
    tokens = plan.routed_rows // plan.num_topk
    return dict(
        shape=[plan.weight_E, tokens, plan.k, plan.n, plan.num_topk],
        routed_rows=plan.routed_rows,
        max_tokens_per_launch=plan.max_tokens_per_launch,
        quant_mode=plan.quant_mode,
        implementation=plan.implementation,
        tile_m=plan.execution.tile_m,
        tile_n=plan.execution.tile_n,
        decode_config=asdict(plan.decode_config),
    )


def install(api):
    """Wrap the actual public plan/bind attributes used by vLLM."""
    control = os.environ.get(FLAG)
    if control is None:
        return api
    if control not in ("0", "1"):
        raise ValueError(f"Explicit {FLAG}=0/1 required")
    current = api.plan
    if getattr(current, "_v4flash_moe_tile", None) is not None:
        if current._v4flash_moe_tile != control:
            raise ValueError("Cannot change MoE tile policy in a running worker")
        return api
    original_plan, original_bind = current, api.bind
    seen_plans, seen_bindings, binding_logs_complete = set(), set(), set()
    import torch
    from b12x.moe.fused_moe import _compat, _impl

    sources = {}
    for module in (_compat, _impl):
        path = Path(module.__file__).resolve()
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

    @wraps(original_plan)
    def planned(caps, **kwargs):
        weight = getattr(caps, "weight_plan", None)
        shape = (
            getattr(weight, "num_experts", None),
            getattr(caps, "max_tokens", None),
            getattr(weight, "hidden_size", None),
            getattr(weight, "intermediate_size", None),
            getattr(caps, "num_topk", None),
        )
        if (
            tuple(shape) != SHAPE
            or getattr(caps, "quant_mode", None) != "w4a8_mx"
            or getattr(caps, "core_token_counts", None) not in (None, (512,))
        ):
            return original_plan(caps, **kwargs)
        before = caps.decode_config
        if not eligible(shape, caps.quant_mode, before):
            return original_plan(caps, **kwargs)
        if tuple(torch.cuda.get_device_capability(caps.device)) != CAPABILITY:
            return original_plan(caps, **kwargs)
        selected = replace(before, dynamic_tile_m=32) if control == "1" else before
        if asdict(selected) != dict(
            asdict(before), dynamic_tile_m=32 if control == "1" else 16
        ):
            raise RuntimeError("MoE tile policy changed an undeclared field")
        selected_caps = (
            replace(caps, decode_config=selected) if control == "1" else caps
        )
        plan = original_plan(selected_caps, **kwargs)
        record = plan_record(plan)
        differences = {}
        for name, expected in (
            ("shape", list(SHAPE)),
            ("implementation", "dynamic"),
            ("tile_m", selected.dynamic_tile_m),
            ("decode_config", asdict(selected)),
        ):
            if record[name] != expected:
                differences[name] = dict(expected=expected, actual=record[name])
        if plan.launch_plan.decode_config != selected:
            differences["decode_config_type_or_equality"] = dict(
                expected=type(selected).__module__ + "." + type(selected).__qualname__,
                actual=type(plan.launch_plan.decode_config).__module__
                + "."
                + type(plan.launch_plan.decode_config).__qualname__,
            )
        if differences:
            emit(
                "plan_rejected",
                enabled=int(control),
                before_config=asdict(before),
                selected_config=asdict(selected),
                differences=differences,
                **record,
            )
            raise RuntimeError("Selected MoE launch differs from the requested policy")
        key = json.dumps(record, sort_keys=True)
        if key not in seen_plans:
            emit("plan", enabled=int(control), before_config=asdict(before), **record)
            seen_plans.add(key)
        return plan

    @wraps(original_bind)
    def bound(plan, **kwargs):
        result = original_bind(plan, **kwargs)
        launch = getattr(plan, "launch_plan", None)
        if launch is None or plan_record(plan)["shape"] != list(SHAPE):
            return result
        dimensions = tuple(
            tuple(kwargs[name].shape)
            for name in ("a", "topk_ids", "topk_weights", "output")
        )
        shape_key = (dimensions, launch.execution.tile_m)
        if shape_key in binding_logs_complete:
            return result
        capturing = bool(torch.cuda.is_current_stream_capturing())
        key = (*shape_key, capturing)
        if key in seen_bindings:
            return result
        record = plan_record(plan)
        shapes = {
            name: list(kwargs[name].shape)
            for name in ("a", "topk_ids", "topk_weights", "output")
        }
        emit(
            "bind",
            enabled=int(control),
            input_shapes=shapes,
            cuda_graph_capturing=capturing,
            coverage="Python bind observation; not CUDA graph replay coverage",
            **record,
        )
        seen_bindings.add(key)
        if (*shape_key, not capturing) in seen_bindings:
            binding_logs_complete.add(shape_key)
        return result

    cast(Any, planned)._v4flash_moe_tile = control
    api.plan, api.bind = planned, bound
    emit(
        "installed",
        enabled=int(control),
        b12x=importlib.metadata.version("b12x"),
        sources=sources,
    )
    return api


def snapshot_runtime_counts(reason):
    emit(
        "runtime_snapshot",
        reason=reason,
        counts=[
            dict(
                dp_rank=key[0],
                actual_local_tokens=key[1],
                graph_local_tokens=key[2],
                global_tokens=key[3],
                graph_mode=key[4],
                num_ubatches=key[5],
                split=key[6],
                count=count,
            )
            for key, count in sorted(_STEP_COUNTS.items())
        ],
    )


def record_runtime_step(
    dp_rank, local_tokens, graph_tokens, across_dp, mode, num_ubatches, dummy, split
):
    """Count real host forward returns outside captured graphs, without GPU sync."""
    global _SIGNAL_INSTALLED
    if os.environ.get(FLAG) not in ("0", "1") or dummy:
        return
    if not _SIGNAL_INSTALLED:
        if signal.getsignal(signal.SIGUSR1) != signal.SIG_DFL:
            raise RuntimeError(
                "MoE evidence refuses to replace an existing SIGUSR1 handler"
            )
        signal.signal(signal.SIGUSR1, lambda *_: snapshot_runtime_counts("SIGUSR1"))
        atexit.register(snapshot_runtime_counts, "atexit")
        _SIGNAL_INSTALLED = True
        emit("runtime_registered", signal="SIGUSR1", dp_rank=int(dp_rank))
    if across_dp is not None:
        if getattr(getattr(across_dp, "device", None), "type", "cpu") != "cpu":
            raise RuntimeError(
                "MoE evidence requires CPU DP metadata; refuses GPU sync"
            )
        counts = across_dp.tolist()
    else:
        counts = [int(graph_tokens)]
    global_tokens = sum(int(value) for value in counts)
    key = (
        int(dp_rank),
        int(local_tokens),
        int(graph_tokens),
        global_tokens,
        str(mode),
        int(num_ubatches),
        bool(split),
    )
    _STEP_COUNTS[key] = _STEP_COUNTS.get(key, 0) + 1
    if _STEP_COUNTS[key] > 1:
        return
    emit(
        "runtime_dispatch",
        enabled=int(os.environ[FLAG]),
        dp_rank=int(dp_rank),
        actual_local_tokens=int(local_tokens),
        graph_local_tokens=int(graph_tokens),
        tokens_across_dp=[int(value) for value in counts],
        global_tokens=global_tokens,
        graph_mode=str(mode),
        num_ubatches=int(num_ubatches),
        split=bool(split),
        coverage="Real non-dummy host forward return. Match non-split global_tokens "
        "to the plan and bind shapes; snapshots count runtime occurrences. "
        "No GPU synchronization or per-kernel trace.",
    )
