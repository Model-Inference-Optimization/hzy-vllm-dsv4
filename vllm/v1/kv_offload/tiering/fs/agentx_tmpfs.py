# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Buffered secondary KV tier for a private, shared tmpfs directory."""

import fcntl
import json
import os
import time
from pathlib import Path

from vllm.v1.kv_offload.tiering.async_lookup import LookupPhase
from vllm.v1.kv_offload.tiering.backpressure import (
    BackpressureDetector,
    DropStorePolicy,
)
from vllm.v1.kv_offload.tiering.fs.manager import (
    FileSystemTierManager,
    FsAsyncLookupManager,
)

GIB = 1 << 30


class NegativeProbeLookupManager(FsAsyncLookupManager):
    def __init__(self, tier, tier_type, *, max_probes=8192, probe_budget_ms=10.0):
        super().__init__(tier, tier_type)
        self.max_probes = max_probes
        self.budget_ns = int(probe_budget_ms * 1_000_000)
        self.probes = self.elapsed_ns = 0
        self.present = self.missing = self.budget_fallback = 0

    def lookup(self, key, req_context):
        result = super().lookup(key, req_context)
        if result is not None:
            return result
        state = self._lookup_state[key]
        if state.phase is not LookupPhase.PENDING:
            return None
        if self.probes >= self.max_probes or self.elapsed_ns >= self.budget_ns:
            self.budget_fallback += 1
            return None
        self.probes += 1
        started = time.monotonic_ns()
        try:
            os.stat(self._tier.file_mapper.get_file_name(key))
        except FileNotFoundError:
            result = False
            self.missing += 1
        except OSError:
            return None  # The native worker owns other lookup outcomes.
        else:
            # The final path is published atomically once the block is complete.
            result = True
            self.present += 1
        finally:
            self.elapsed_ns += time.monotonic_ns() - started
        state.generation = self._next_generation
        self._next_generation += 1
        state.result = result
        state.phase = LookupPhase.RESOLVED
        return result

    def flush(self):
        super().flush()
        self.probes = self.elapsed_ns = 0


class TmpfsCapacityDetector(BackpressureDetector):
    def __init__(
        self,
        root_dir,
        *,
        cap_bytes=320 * GIB,
        free_floor=16 * GIB,
        memory_floor=288 * GIB,
        policy=None,
    ):
        super().__init__(policy or DropStorePolicy())
        self.root = Path(root_dir)
        self.cap_bytes = cap_bytes
        self.free_floor = free_floor
        self.memory_floor = memory_floor
        self.block_bytes = 0
        self.completed = 0
        self.pressured = False

    def bind(self, block_bytes):
        self.block_bytes = block_bytes

    @staticmethod
    def admits(charged, pending, amount, cap, free, memory, free_floor, memory_floor):
        return (
            charged + amount <= cap
            and free >= free_floor + pending + amount
            and memory >= memory_floor + pending + amount
        )

    def should_store(self, num_blocks):
        amount = num_blocks * self.block_bytes
        if amount == 0:
            return False
        ledger = self.root / ".store-ledger"
        with (self.root / ".store-ledger.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            charged, pending = (
                map(int, ledger.read_text().split()) if ledger.exists() else (0, 0)
            )
            pending -= self.completed
            self.completed = 0
            fs = os.statvfs(self.root)
            with open("/proc/meminfo") as stream:
                memory = next(
                    int(row.split()[1]) * 1024
                    for row in stream
                    if row.startswith("MemAvailable:")
                )
            self.pressured = not self.admits(
                charged,
                pending,
                amount,
                self.cap_bytes,
                fs.f_bavail * fs.f_frsize,
                memory,
                self.free_floor,
                self.memory_floor,
            )
            allowed = super().should_store(num_blocks)
            if allowed:
                charged += amount
                pending += amount
            temporary = ledger.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(f"{charged} {pending}\n")
            os.replace(temporary, ledger)
        return allowed

    def finish_reservation(self, amount):
        self.completed += amount

    def is_under_pressure(self):
        return self.pressured

    def on_store_completed(self, elapsed_s, num_bytes):
        pass

    def reset(self):
        self.pressured = False
        self.policy.reset()


class AgentXTmpfsTierManager(FileSystemTierManager):
    def __init__(self, *, offloading_spec, root_dir, backpressure_detector, **kwargs):
        self.root = Path(root_dir)
        if not isinstance(backpressure_detector, TmpfsCapacityDetector):
            raise TypeError("AgentX tmpfs requires TmpfsCapacityDetector")
        owned = self.root.stat()
        if (
            self.root.resolve().parent != Path("/dev/shm")
            or owned.st_uid != os.getuid()
            or owned.st_mode & 0o077
            or os.environ.get("PYTHONHASHSEED") != "0"
        ):
            raise ValueError(
                "AgentX tmpfs requires an owned private root and hash seed 0"
            )
        super().__init__(
            offloading_spec=offloading_spec,
            root_dir=root_dir,
            backpressure_detector=backpressure_detector,
            **kwargs,
        )
        self._use_o_direct = False
        self._lookup_manager.shutdown()
        self.negative_lookup = NegativeProbeLookupManager(self, self.tier_type)
        self._lookup_manager = self.negative_lookup
        self.capacity = backpressure_detector
        self.capacity.bind(self._block_size)
        self.rank = offloading_spec.config.parallel.data_parallel_index
        self.last_metrics = 0.0

    def get_finished_jobs(self):
        stores = {
            job_id: len(job.keys) * self._block_size
            for job_id, job in self._store_jobs.items()
        }
        results = super().get_finished_jobs()
        for result in results:
            if amount := stores.get(result.job_id):
                self.capacity.finish_reservation(amount)
        return results

    def on_schedule_end(self, context):
        super().on_schedule_end(context)
        now = time.monotonic()
        if now - self.last_metrics >= 1:
            self.write_probe_counts()
            self.last_metrics = now

    def write_probe_counts(self):
        target = self.root / f".lookup-{self.rank}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "present": self.negative_lookup.present,
                    "missing": self.negative_lookup.missing,
                    "budget_fallback": self.negative_lookup.budget_fallback,
                }
            )
        )
        os.replace(temporary, target)

    def shutdown(self):
        super().shutdown()
        self.write_probe_counts()
