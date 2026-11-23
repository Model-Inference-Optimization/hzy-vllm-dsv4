# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in checkpoint queries and content routing after vLLM input processing.

Callbacks own transport. Shadow mode observes without changing dispatch;
routing mode selects a rank and reserves work at the central authority.
Neither mode records raw input tokens.
"""

from __future__ import annotations

import functools
import inspect
import math
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Any

from .cache_aware_routing import CacheAwareRouter

_INSTALL_LOCK = threading.Lock()
_MARKER = "_checkpoint_shadow_installation"
_RANK_FIELDS = (
    "rank",
    "trusted",
    "reason",
    "boot_id",
    "epoch",
    "seq",
    "seen_seq",
    "announcement_age_s",
)


def _response_summary(
    result: dict, rank_count: int, prompt_tokens: int, block_size: int
) -> dict:
    if type(result) is not dict:
        raise ValueError("checkpoint query response must be a dictionary")
    matches = result.get("exact_matches")
    ranks = result.get("ranks")
    if (
        type(matches) is not list
        or len(matches) != rank_count
        or any(
            type(value) is not int
            or not 0 <= value <= prompt_tokens
            or value % block_size
            for value in matches
        )
        or type(ranks) is not list
        or len(ranks) != rank_count
    ):
        raise ValueError("checkpoint query rank results differ from the binding")
    summaries = []
    for rank, value in enumerate(ranks):
        if (
            type(value) is not dict
            or type(value.get("rank")) is not int
            or value["rank"] != rank
        ):
            raise ValueError("checkpoint query rank identity differs")
        summary = {}
        for key in _RANK_FIELDS:
            if key not in value:
                continue
            item = value[key]
            if not (
                item is None
                or type(item) in (str, bool, int)
                or type(item) is float
                and math.isfinite(item)
            ):
                raise ValueError("checkpoint query metadata must be scalar")
            summary[key] = item
        if type(summary.get("trusted")) is not bool:
            raise ValueError("checkpoint query must report rank trust")
        if not summary["trusted"] and matches[rank]:
            raise ValueError("untrusted rank cannot report an exact match")
        summaries.append(summary)
    scope = result.get("scope")
    if scope != "announced_checkpoint_subset_not_residency":
        raise ValueError("checkpoint query scope differs")
    summary = {"exact_matches": list(matches), "ranks": summaries, "scope": scope}
    received = result.get("query_received_monotonic_ns")
    if received is not None:
        if type(received) is not int or received < 0:
            raise ValueError("checkpoint query receipt timestamp differs")
        summary["query_received_monotonic_ns"] = received
    return summary


def install_checkpoint_shadow(
    async_llm_class,
    *,
    namespace: str | Mapping,
    rank_count: int,
    block_size: int,
    query: Callable[[dict], dict],
    record: Callable[[dict], object],
):
    """Install one shadow query before ``AsyncLLM._add_request``; return undo.

    ``query`` and ``record`` are synchronous, bounded diagnostic callbacks.
    Neither a callback failure nor an unsupported input prevents the original
    coroutine from running. Cancellation and other BaseExceptions propagate.
    """
    if not callable(query) or not callable(record):
        raise ValueError("query and record must be callable")
    hasher = CacheAwareRouter(
        rank_count, namespace, block_size=block_size, token_encoding="bulk_strict"
    )
    with _INSTALL_LOCK:
        original = async_llm_class._add_request
        if getattr(original, _MARKER, False):
            raise ValueError("checkpoint shadow is already installed")
        if not inspect.iscoroutinefunction(original):
            raise ValueError("_add_request must be a coroutine function")
        signature = inspect.signature(original)
        if "request" not in signature.parameters:
            raise ValueError("_add_request has no named request parameter")
        originally_owned = "_add_request" in vars(async_llm_class)

        @functools.wraps(original)
        async def shadow(*args, **kwargs):
            started = time.monotonic_ns()
            row: dict[str, Any] = {
                "schema": "cache-checkpoint-frontend-shadow-v1",
                "start_monotonic_ns": started,
                "namespace_sha256": hasher._namespace_hash.hex(),
                "block_size": block_size,
                "rank_count": rank_count,
                "valid": False,
                "hash_cpu_ns": 0,
                "scope": "read_only_query_before_engine_add; dispatch_unchanged",
            }
            try:
                bound = signature.bind(*args, **kwargs)
                request: Any = bound.arguments["request"]
                request_id = request.request_id
                if type(request_id) is not str or not request_id:
                    raise ValueError("request identity is unavailable")
                row["request_id"] = request_id
                actual_rank = getattr(request, "data_parallel_rank", None)
                if actual_rank is not None and (
                    type(actual_rank) is not int or not 0 <= actual_rank < rank_count
                ):
                    raise ValueError("request rank is outside the binding")
                row["actual_rank"] = actual_rank
                row["rank_source"] = (
                    "EngineCoreRequest.data_parallel_rank; null means selection pending"
                )
                # Token-only matching cannot certify these other cache domains.
                if (
                    getattr(request, "lora_request", None) is not None
                    or getattr(request, "cache_salt", None) is not None
                    or getattr(request, "prompt_embeds", None) is not None
                    or getattr(request, "mm_features", None)
                ):
                    raise ValueError("request cache domain is unsupported")
                hash_started = time.thread_time_ns()
                try:
                    count, prefixes = hasher._prefixes(request.prompt_token_ids)
                finally:
                    row["hash_cpu_ns"] = time.thread_time_ns() - hash_started
                row["prompt_tokens"] = count
                message = {
                    "op": "query",
                    "namespace_sha256": hasher._namespace_hash.hex(),
                    "block_size": block_size,
                    "request_id": request_id,
                    "prompt_tokens": count,
                    "actual_rank": actual_rank,
                    "prefixes": [prefix.hex() for prefix in prefixes],
                }
                row["query_start_monotonic_ns"] = time.monotonic_ns()
                try:
                    result = query(message)
                finally:
                    row["query_end_monotonic_ns"] = time.monotonic_ns()
                    row["query_roundtrip_ns"] = (
                        row["query_end_monotonic_ns"] - row["query_start_monotonic_ns"]
                    )
                row["result"] = _response_summary(result, rank_count, count, block_size)
                row["valid"] = True
            except Exception as exc:
                # Exception text may contain request data supplied by callbacks.
                row["error_type"] = type(exc).__name__
                row["reason"] = "checkpoint_shadow_unavailable"
            finally:
                row["end_monotonic_ns"] = time.monotonic_ns()
                with suppress(Exception):
                    record(row)
            return await original(*args, **kwargs)

        setattr(shadow, _MARKER, True)
        async_llm_class._add_request = shadow

    removed = False

    def uninstall():
        nonlocal removed
        with _INSTALL_LOCK:
            if removed:
                return
            if async_llm_class._add_request is not shadow:
                raise RuntimeError("refuse to replace a later _add_request hook")
            if originally_owned:
                async_llm_class._add_request = original
            else:
                delattr(async_llm_class, "_add_request")
            removed = True

    return uninstall


def _routing_summary(result, request_id, rank_count, prompt_tokens, block_size):
    """Validate the dispatch binding and retain only declared decision fields."""
    if type(result) is not dict or result.get("request_id") != request_id:
        raise ValueError("routing response request identity differs")
    rank = result.get("rank")
    reservation = result.get("reservation")
    if type(rank) is not int or not 0 <= rank < rank_count:
        raise ValueError("routing response rank differs")
    if type(reservation) is not str or not reservation:
        raise ValueError("routing response reservation is missing")
    matches = result.get("candidate_matches")
    if (
        type(matches) is not list
        or len(matches) != rank_count
        or any(
            type(value) is not int
            or not 0 <= value <= prompt_tokens
            or value % block_size
            for value in matches
        )
    ):
        raise ValueError("routing response candidate lengths differ")
    matched = result.get("matched_tokens")
    if type(matched) is not int or matched != matches[rank]:
        raise ValueError("routing response selected length differs")
    summary = {
        "request_id": request_id,
        "rank": rank,
        "reservation": reservation,
        "matched_tokens": matched,
        "candidate_matches": list(matches),
    }
    for key in ("reason", "cache_state", "submission_state"):
        value = result.get(key)
        if type(value) is not str or not value:
            raise ValueError("routing response state differs")
        summary[key] = value
    cpu_ns = result.get("route_cpu_ns")
    if type(cpu_ns) is not int or cpu_ns < 0:
        raise ValueError("routing response CPU timing differs")
    summary["route_cpu_ns"] = cpu_ns
    for key in (
        "idempotent",
        "engine_finished",
        "request_success",
        "history_registered",
    ):
        value = result.get(key)
        if type(value) is not bool:
            raise ValueError("routing response lifecycle differs")
        summary[key] = value
    for key in ("loads_before", "loads_after"):
        values = result.get(key)
        if type(values) is not list or len(values) != rank_count:
            raise ValueError("routing response shared loads differ")
        loads = []
        for value in values:
            if type(value) is not dict:
                raise ValueError("routing response shared load differs")
            fields = {}
            for name in (
                "inflight",
                "prompt_tokens",
                "observed_hint_tokens",
                "reserved_uncached_tokens",
            ):
                item = value.get(name)
                if type(item) is not int or item < 0:
                    raise ValueError("routing response shared load accounting differs")
                fields[name] = item
            loads.append(fields)
        summary[key] = loads
    for key in ("historical_matches", "announced_matches"):
        if key in result:
            values = result[key]
            if (
                type(values) is not list
                or len(values) != rank_count
                or any(
                    type(value) is not int
                    or not 0 <= value <= prompt_tokens
                    or value % block_size
                    for value in values
                )
            ):
                raise ValueError(
                    "routing response historical or announced lengths differ"
                )
            summary[key] = list(values)
    # A repeated invocation must not submit a second copy to the engine. This
    # first adapter never retries an RPC whose dispatch result is unknown.
    if (
        summary["idempotent"]
        or summary["engine_finished"]
        or summary["submission_state"] != "reserved"
    ):
        raise ValueError("routing response already belongs to an existing submission")
    return summary


def install_checkpoint_routing(
    async_llm_class,
    *,
    namespace: str | Mapping,
    rank_count: int,
    block_size: int,
    rpc: Callable[[dict], dict],
    record: Callable[[dict], object],
):
    """Route finalized plain single-output input through one shared authority.

    Unlike the observational hook, route or validation faults reject admission:
    falling through would invoke vLLM's unrelated default placement. Once engine
    submission starts, exceptions and cancellation are marked uncertain rather
    than releasing a reservation. Only the engine terminal adapter can release.
    """
    if not callable(rpc) or not callable(record):
        raise ValueError("rpc and record must be callable")
    hasher = CacheAwareRouter(
        rank_count, namespace, block_size=block_size, token_encoding="bulk_strict"
    )
    with _INSTALL_LOCK:
        original = async_llm_class._add_request
        if getattr(original, _MARKER, False):
            raise ValueError("checkpoint frontend is already installed")
        if not inspect.iscoroutinefunction(original):
            raise ValueError("_add_request must be a coroutine function")
        signature = inspect.signature(original)
        if "request" not in signature.parameters:
            raise ValueError("_add_request has no named request parameter")
        originally_owned = "_add_request" in vars(async_llm_class)

        @functools.wraps(original)
        async def route(*args, **kwargs):
            row: dict[str, Any] = {
                "schema": "cache-checkpoint-frontend-routing-v1",
                "start_monotonic_ns": time.monotonic_ns(),
                "namespace_sha256": hasher._namespace_hash.hex(),
                "block_size": block_size,
                "rank_count": rank_count,
                "valid": False,
                "hash_cpu_ns": 0,
                "scope": "central_content_route_before_engine_add",
            }
            reserved = False
            request_id = None
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                request: Any = bound.arguments["request"]
                request_id = getattr(request, "request_id", None)
                if type(request_id) is not str or not request_id:
                    raise ValueError("request identity is unavailable")
                row["request_id"] = request_id
                if getattr(request, "data_parallel_rank", None) is not None:
                    raise ValueError("online content routing rejects an explicit rank")
                if (
                    bound.arguments.get("parent_req") is not None
                    or type(bound.arguments.get("index", 0)) is not int
                    or bound.arguments.get("index", 0) != 0
                ):
                    raise ValueError("online content routing requires a single request")
                sampling = getattr(request, "sampling_params", None)
                if (
                    sampling is None
                    or type(getattr(sampling, "n", None)) is not int
                    or sampling.n != 1
                    or getattr(request, "pooling_params", None) is not None
                ):
                    raise ValueError("online content routing requires n=1 generation")
                if (
                    getattr(request, "lora_request", None) is not None
                    or getattr(request, "cache_salt", None) is not None
                    or getattr(request, "prompt_embeds", None) is not None
                    or getattr(request, "prompt_is_token_ids", None) is not None
                    or getattr(request, "mm_features", None)
                    or getattr(request, "resumable", False)
                ):
                    raise ValueError(
                        "request cache domain or streaming mode is unsupported"
                    )
                hash_started = time.thread_time_ns()
                try:
                    count, prefixes = hasher._prefixes(request.prompt_token_ids)
                finally:
                    row["hash_cpu_ns"] = time.thread_time_ns() - hash_started
                row["prompt_tokens"] = count
                message = {
                    "op": "route_reserve",
                    "request_id": request_id,
                    "namespace_sha256": hasher._namespace_hash.hex(),
                    "block_size": block_size,
                    "prompt_tokens": count,
                    "prefixes": [prefix.hex() for prefix in prefixes],
                }
                row["route_start_monotonic_ns"] = time.monotonic_ns()
                try:
                    decision = rpc(message)
                finally:
                    row["route_end_monotonic_ns"] = time.monotonic_ns()
                    row["route_roundtrip_ns"] = (
                        row["route_end_monotonic_ns"] - row["route_start_monotonic_ns"]
                    )
                # Even a malformed response may have committed a reservation.
                reserved = True
                row["decision"] = _routing_summary(
                    decision, request_id, rank_count, count, block_size
                )
                request.data_parallel_rank = row["decision"]["rank"]
                row["actual_rank"] = request.data_parallel_rank
                try:
                    result = await original(*args, **kwargs)
                except BaseException:
                    try:
                        rpc(
                            {
                                "op": "submission_update",
                                "request_id": request_id,
                                "state": "uncertain",
                            }
                        )
                        row["submission_state"] = "uncertain"
                    except Exception as update_error:
                        row["submission_update_error_type"] = type(
                            update_error
                        ).__name__
                        row["submission_state"] = "uncertain_unacknowledged"
                    raise
                row["submission_state"] = "submitted_unacknowledged"
                update = rpc(
                    {
                        "op": "submission_update",
                        "request_id": request_id,
                        "state": "submitted",
                    }
                )
                if (
                    type(update) is not dict
                    or update.get("request_id") != request_id
                    or type(update.get("rank")) is not int
                    or update["rank"] != row["decision"]["rank"]
                    or update.get("reservation") != row["decision"]["reservation"]
                    or update.get("submission_state") != "submitted"
                ):
                    raise ValueError("submission update acknowledgment differs")
                row["submission_state"] = "submitted"
                row["valid"] = True
                return result
            except BaseException as exc:
                row["error_type"] = type(exc).__name__
                row["reason"] = "checkpoint_routing_unavailable"
                row["reservation_may_exist"] = (
                    reserved or "route_start_monotonic_ns" in row
                )
                raise
            finally:
                row["end_monotonic_ns"] = time.monotonic_ns()
                # Logging cannot reinterpret an already submitted request.
                with suppress(Exception):
                    record(row)

        setattr(route, _MARKER, True)
        async_llm_class._add_request = route

    removed = False

    def uninstall():
        nonlocal removed
        with _INSTALL_LOCK:
            if removed:
                return
            if async_llm_class._add_request is not route:
                raise RuntimeError("refuse to replace a later _add_request hook")
            if originally_owned:
                async_llm_class._add_request = original
            else:
                delattr(async_llm_class, "_add_request")
            removed = True

    return uninstall
