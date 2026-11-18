# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build and observe the opt-in, coordinated DP4 extension of the R6 executor."""

from __future__ import annotations

import argparse
import atexit
import difflib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

DP = "vllm/v1/worker/gpu/dp_utils.py"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
RUNTIME = "vllm/v1/worker/gpu/dp4_r6.py"
R6_FILES = (
    "vllm/model_executor/layers/fused_moe/runner/shared_experts.py",
    "vllm/model_executor/layers/sparse_attn_indexer.py",
    "vllm/models/deepseek_v4/attention.py",
    "vllm/models/deepseek_v4/nvidia/model.py",
    "vllm/v1/attention/backends/mla/flashinfer_mla.py",
    "vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py",
    DP,
    RUNNER,
    "vllm/v1/worker/gpu/ubatch_utils.py",
    "vllm/v1/worker/gpu_worker.py",
    "vllm/v1/worker/ubatch_utils.py",
    "vllm/v1/worker/ubatching.py",
    "vllm/v1/worker/workspace.py",
)
PRESERVED_FILES = (
    "vllm/third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_mqa_logits.cuh",
    "vllm/v1/attention/backends/mla/indexer.py",
    "vllm/v1/core/kv_soft_checkpoint.py",
)
COUNTERS = (
    "total_steps",
    "total_tokens",
    "eligible_steps",
    "requested_splits",
    "actual_splits",
    "split_tokens",
    "completed_splits",
    "completed_split_tokens",
    "fallback_steps",
    "single_steps",
)
ROUTES = ("single", "dp4-coordinated-r6")
_PROBE = None


def compatible_topology(config):
    """Fail closed: this extension keeps the DP handshake and EP disabled."""
    return (
        config is not None
        and config.tensor_parallel_size == 1
        and config.data_parallel_size == 4
        and config.decode_context_parallel_size == 1
        and config.prefill_context_parallel_size == 1
        and config.pipeline_parallel_size == 1
        and not config.enable_expert_parallel
        and not config.use_ubatching
    )


def dp4_r6_thresholds(config, num_tokens, uniform_decode, fallback):
    """Replace only the threshold decision inside the existing DP agreement."""
    if os.environ.get("V4FLASH_DP4_R6_ENABLE", "0") != "1":
        return fallback(config, num_tokens, uniform_decode=uniform_decode)
    if not compatible_topology(config):
        raise ValueError("DP4 R6 requires TP1/DP4/DCP1/PCP1/PP1, EP=0 and DBO off")
    if os.environ.get("V4FLASH_AR_DUAL", "0") != "1":
        return fallback(config, num_tokens, uniform_decode=uniform_decode)
    if os.environ.get("V4FLASH_AR_DUAL_PURE_PREFILL", "0") != "0":
        raise ValueError("DP4 R6 supports the original R6 gate, not R6a")
    threshold = int(os.environ.get("V4FLASH_AR_DUAL_MIN_TOKENS", "4096"))
    if threshold < 256:
        raise ValueError("DP4 R6 threshold must permit two 128-token aligned slices")
    return num_tokens >= threshold


def _process_identity():
    fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=os.getpid(), pgid=os.getpgrp(), start_ticks=fields[19])


class GateProbe:
    """CPU counters; records are flushed at phase boundaries, never per step."""

    def __init__(self, directory, dp_rank):
        if type(dp_rank) is not int or not 0 <= dp_rank < 4:
            raise ValueError("DP4 gate needs an explicit rank in 0..3")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / f"rank-{dp_rank}.jsonl"
        self.identity = _process_identity()
        self.dp_rank = dp_rank
        self.counters = dict.fromkeys(COUNTERS, 0)
        self.route_counts = dict.fromkeys(ROUTES, 0)
        self.num_tokens_histogram = {}
        self.padded_tokens_histogram = {}
        self.last_step = None
        with self.path.open("x"):
            pass

    def flush(self, reason):
        record = dict(
            schema="dp4-r6-gate-v1",
            **self.identity,
            dp_rank=self.dp_rank,
            time_ns=time.time_ns(),
            reason=reason,
            counters=dict(self.counters),
            route_counts=dict(self.route_counts),
            num_tokens_histogram=dict(self.num_tokens_histogram),
            padded_tokens_histogram=dict(self.padded_tokens_histogram),
            last_step=self.last_step,
            dual=os.environ.get("V4FLASH_AR_DUAL", "0"),
            extension=os.environ.get("V4FLASH_DP4_R6_ENABLE", "0"),
            min_tokens=int(os.environ.get("V4FLASH_AR_DUAL_MIN_TOKENS", "4096")),
            decision=(
                "existing DP handshake; every rank allows; minimum rank meets threshold"
            ),
        )
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
        return record

    def record(self, num_tokens, padded_tokens, requested, actual, dummy=False):
        if dummy:
            return
        if min(num_tokens, padded_tokens) < 0 or padded_tokens < num_tokens:
            raise ValueError("Gate token counts are invalid")
        threshold = int(os.environ.get("V4FLASH_AR_DUAL_MIN_TOKENS", "4096"))
        route = ROUTES[int(bool(actual))]
        self.counters["total_steps"] += 1
        self.counters["total_tokens"] += num_tokens
        self.counters["eligible_steps"] += int(num_tokens >= threshold)
        self.counters["requested_splits"] += int(bool(requested))
        self.counters["actual_splits"] += int(bool(actual))
        self.counters["split_tokens"] += num_tokens if actual else 0
        self.counters["fallback_steps"] += int(bool(requested) and not actual)
        self.counters["single_steps"] += int(not actual)
        self.route_counts[route] += 1
        for mapping, value in (
            (self.num_tokens_histogram, num_tokens),
            (self.padded_tokens_histogram, padded_tokens),
        ):
            key = str(value)
            mapping[key] = mapping.get(key, 0) + 1
        self.last_step = dict(
            num_tokens=num_tokens,
            padded_tokens=padded_tokens,
            requested_split=bool(requested),
            actual_split=bool(actual),
            route=route,
        )

    def completed(self, num_tokens):
        if self.last_step is None or not self.last_step["actual_split"]:
            raise RuntimeError("Cannot complete a split that was not dispatched")
        if self.last_step["num_tokens"] != num_tokens:
            raise RuntimeError("Completed split uses a different scheduler token count")
        self.counters["completed_splits"] += 1
        self.counters["completed_split_tokens"] += num_tokens


def record_step(dp_rank, num_tokens, padded_tokens, requested, actual, dummy=False):
    global _PROBE
    directory = os.environ.get("V4FLASH_DP4_R6_PROBE_DIR")
    if not directory or dummy:
        return
    if _PROBE is None:
        if signal.getsignal(signal.SIGUSR2) != signal.SIG_DFL:
            raise RuntimeError("DP4 R6 refuses to replace an existing SIGUSR2 handler")
        _PROBE = GateProbe(directory, dp_rank)
        signal.signal(signal.SIGUSR2, lambda *_: _PROBE.flush("SIGUSR2"))
        atexit.register(_PROBE.flush, "atexit")
        _PROBE.flush("registered")
    if _PROBE.dp_rank != dp_rank:
        raise RuntimeError("A gate process cannot change its DP rank")
    _PROBE.record(num_tokens, padded_tokens, requested, actual)


def record_completed_split(dp_rank, num_tokens):
    if not os.environ.get("V4FLASH_DP4_R6_PROBE_DIR"):
        return
    if _PROBE is None or _PROBE.dp_rank != dp_rank:
        raise RuntimeError("Split completion has no matching rank gate")
    _PROBE.completed(num_tokens)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    temporary.chmod(mode)
    os.replace(temporary, path)


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected R6 source anchor: " + repr(old[:100]))
    return source.replace(old, new, 1)


def patched_sources(dp, runner):
    dp = _once(
        dp,
        "from vllm.v1.worker.workspace import ar_dual_enabled\n",
        "from vllm.v1.worker.workspace import ar_dual_enabled\n"
        "from vllm.v1.worker.gpu.dp4_r6 import dp4_r6_thresholds\n",
    )
    dp = _once(
        dp,
        "        if check_ubatch_thresholds(\n",
        "        if dp4_r6_thresholds(\n",
    )
    dp = _once(
        dp,
        "            uniform_decode=uniform_decode_across_dp,\n",
        "            uniform_decode=uniform_decode_across_dp,\n"
        "            fallback=check_ubatch_thresholds,\n",
    )
    runner = _once(
        runner,
        "import functools\n",
        "from vllm.v1.worker.gpu.dp4_r6 import record_step, record_completed_split\n\n"
        "import functools\n",
    )
    runner = _once(
        runner,
        "        if batch_desc.num_tokens == 0:\n",
        "        _dp4_r6_requested_split = batch_desc.num_ubatches > 1\n\n"
        "        if batch_desc.num_tokens == 0:\n",
    )
    anchor = (
        "        self.step_timing.record_batch(\n"
        "            input_batch, batch_desc.cg_mode == CUDAGraphMode.FULL\n"
        "        )\n"
    )
    runner = _once(
        runner,
        anchor,
        "        record_step(\n"
        "            self.dp_rank, int(num_toks), "
        "int(input_batch.num_tokens_after_padding),\n"
        "            _dp4_r6_requested_split, "
        "ubatch_state is not None, dummy=dummy_run,\n"
        "        )\n\n" + anchor,
    )
    anchor = (
        "                    model_output = self.ubatch_runner.run(\n"
        "                        self.model, model_inputs, ubatch_state\n"
        "                    )\n"
    )
    runner = _once(
        runner,
        anchor,
        anchor + "                    if not dummy_run:\n"
        "                        record_completed_split(self.dp_rank, int(num_toks))\n",
    )
    compile(dp, DP, "exec")
    compile(runner, RUNNER, "exec")
    return dp, runner


def _inventory(root):
    return {
        str(path.relative_to(root)): sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in (".pyc", ".pyo")
    }


def apply_bundle(bundle, reverse=False):
    """Restore/reapply atomically without changing any hardlinked source inode."""
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    overlay = bundle / "overlay"
    before, after = ("after", "before") if reverse else ("before", "after")
    for relative, row in manifest["changes"].items():
        path = overlay / relative
        exists = row[f"{before}_sha256"] is not None
        if path.is_file() != exists or exists and sha(path) != row[f"{before}_sha256"]:
            raise ValueError("Refuse restoration of changed source: " + relative)
        if row[f"{after}_sha256"] is not None:
            saved = bundle / "sources" / after / relative
            if sha(saved) != row[f"{after}_sha256"]:
                raise ValueError("Saved source changed: " + str(saved))
    for relative, row in manifest["changes"].items():
        path = overlay / relative
        if row[f"{after}_sha256"] is None:
            path.unlink()
        else:
            _atomic_write(path, (bundle / "sources" / after / relative).read_bytes())


def prepare_overlay(best, old_stock, old_r6, output):
    """Compose the complete R6 delta onto the best frozen stock overlay."""
    best, old_stock, old_r6, output = [
        Path(path).resolve() for path in (best, old_stock, old_r6, output)
    ]
    if output.exists():
        raise FileExistsError(output)
    inventories = {
        name: _inventory(path)
        for name, path in (("best", best), ("old_stock", old_stock), ("old_r6", old_r6))
    }
    stock, r6 = inventories["old_stock"], inventories["old_r6"]
    changed = {
        name for name in stock.keys() | r6.keys() if stock.get(name) != r6.get(name)
    }
    if changed != set(R6_FILES):
        raise ValueError("R6 source delta changed: " + repr(sorted(changed)))
    for relative in changed:
        if inventories["best"].get(relative) != stock[relative]:
            raise ValueError("R6 delta conflicts with best source: " + relative)
    for relative in PRESERVED_FILES:
        if relative not in inventories["best"]:
            raise FileNotFoundError(best / relative)
    dp, runner = patched_sources(
        (old_r6 / DP).read_text(), (old_r6 / RUNNER).read_text()
    )
    replacements = {name: (old_r6 / name).read_bytes() for name in R6_FILES}
    replacements.update(
        {DP: dp.encode(), RUNNER: runner.encode(), RUNTIME: Path(__file__).read_bytes()}
    )
    if (best / RUNTIME).exists():
        raise FileExistsError(best / RUNTIME)
    output.mkdir()
    overlay = output / "overlay"
    shutil.copytree(
        best,
        overlay,
        symlinks=True,
        copy_function=os.link,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    changes: dict[str, dict[str, str | None]] = {}
    patch_parts: list[str] = []
    for relative, after in replacements.items():
        original = best / relative
        before = original.read_bytes() if original.is_file() else b""
        for side, content in (("before", before), ("after", after)):
            if side == "before" and not original.is_file():
                continue
            _atomic_write(output / "sources" / side / relative, content)
        _atomic_write(overlay / relative, after)
        if relative.endswith(".py"):
            compile(after, relative, "exec")
        changes[relative] = dict(
            before_sha256=stock.get(relative),
            after_sha256=sha(overlay / relative),
        )
        patch_parts.extend(
            difflib.unified_diff(
                before.decode().splitlines(True),
                after.decode().splitlines(True),
                fromfile="a/" + relative if original.is_file() else "/dev/null",
                tofile="b/" + relative,
            )
        )
    _atomic_write(output / "dp4-r6.patch", "".join(patch_parts).encode())
    # Use this frozen builder for restoration so the command remains executable.
    tool = output / "apply.py"
    _atomic_write(tool, Path(__file__).read_bytes())
    for name, reverse in (("restore.sh", True), ("reapply.sh", False)):
        script = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            'bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'exec uv run --active --no-project --offline python "'
            '$bundle/apply.py" --bundle "$bundle"'
            + (" --reverse" if reverse else "")
            + "\n"
        )
        _atomic_write(output / name, script.encode())
        (output / name).chmod(0o755)
    manifest = dict(
        schema="dp4-r6-coordinated-overlay-v1",
        best=str(best),
        old_stock=str(old_stock),
        old_r6=str(old_r6),
        overlay=str(overlay),
        changes=changes,
        r6_files=list(R6_FILES),
        source_inventories=inventories,
        preserved_files={name: inventories["best"][name] for name in PRESERVED_FILES},
        builder_sha256=sha(__file__),
        patch_sha256=sha(output / "dp4-r6.patch"),
        restore_command="bash " + str(output / "restore.sh"),
        reapply_command="bash " + str(output / "reapply.sh"),
        gate=(
            "all ranks allow; minimum scheduled tokens >= threshold; "
            "unchanged DP handshake"
        ),
        environment={"V4FLASH_DP4_R6_ENABLE": "1"},
        gpu_started=False,
    )
    _atomic_write(
        output / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode()
    )
    subprocess.run(["bash", str(output / "restore.sh")], check=True)
    for name, row in changes.items():
        path = overlay / name
        if row["before_sha256"] is None:
            assert not path.exists()
        else:
            assert sha(path) == row["before_sha256"]
    subprocess.run(["bash", str(output / "reapply.sh")], check=True)
    assert all(
        sha(overlay / name) == row["after_sha256"] for name, row in changes.items()
    )
    for name, path in (("best", best), ("old_stock", old_stock), ("old_r6", old_r6)):
        if _inventory(path) != inventories[name]:
            raise ValueError("Frozen input changed while building: " + name)
    manifest["restoration_rehearsal"] = ["before byte exact", "after byte exact"]
    manifest["restoration_commands_executed"] = [
        ["bash", str(output / name)] for name in ("restore.sh", "reapply.sh")
    ]
    manifest["files"] = _inventory(overlay)
    _atomic_write(
        output / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode()
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    apply_bundle(args.bundle, args.reverse)
