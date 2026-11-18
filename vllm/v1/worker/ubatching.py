# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from contextlib import AbstractContextManager

import torch

from vllm import forward_context
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.utils.torch_utils import current_stream

logger = init_logger(__name__)

_THREAD_ID_TO_CONTEXT: dict = {}
# Here we hardcode the number of microbatches to 2 for default.
_NUM_UBATCHES: int = 2
_CURRENT_CONTEXTS: list["UBatchContext | ARLaneContext | None"] = []


class UBatchContext:
    """Context manager for micro-batching synchronization using threading events."""

    def __init__(
        self,
        id: int,
        comm_stream: torch.cuda.Stream,
        compute_stream: torch.cuda.Stream,
        forward_context: ForwardContext,
        ready_barrier: threading.Barrier,
        cpu_wait_event: threading.Event,
        cpu_signal_event: threading.Event,
        gpu_comm_done_event: torch.Event,
        gpu_compute_done_event: torch.Event,
        schedule: str = "default",
        token_offset: int = 0,
    ):
        self.id = id
        self.comm_stream = comm_stream
        self.compute_stream = compute_stream
        self.forward_context = forward_context
        self.ready_barrier = ready_barrier
        self.cpu_wait_event = cpu_wait_event
        self.cpu_signal_event = cpu_signal_event
        self.current_stream = compute_stream
        self.gpu_comm_done_event = gpu_comm_done_event
        self.gpu_compute_done_event = gpu_compute_done_event
        self.schedule = schedule
        self.token_offset = token_offset
        self.recv_hook = None

    def __enter__(self):
        global _CURRENT_CONTEXTS, _THREAD_ID_TO_CONTEXT
        _THREAD_ID_TO_CONTEXT[threading.get_ident()] = self.id
        _CURRENT_CONTEXTS[self.id] = self
        # _NUM_UBATCHES is set in make_ubatch_contexts
        self.ready_barrier.wait()

        self.cpu_wait_event.wait()
        self.cpu_wait_event.clear()
        self._restore_context()
        # Assume we want to start on the compute stream
        self.update_stream(self.compute_stream)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _CURRENT_CONTEXTS, _THREAD_ID_TO_CONTEXT
        _CURRENT_CONTEXTS[self.id] = None
        del _THREAD_ID_TO_CONTEXT[threading.get_ident()]
        self.maybe_run_recv_hook()
        self.cpu_signal_event.set()
        self.cpu_wait_event.clear()
        return False

    def _restore_context(self):
        forward_context._forward_context = self.forward_context

    def update_stream(self, stream):
        self.current_stream = stream
        if current_stream() != self.current_stream:
            torch.cuda.set_stream(self.current_stream)

    def _signal_comm_done(self):
        self.gpu_comm_done_event.record(self.comm_stream)

    def _signal_compute_done(self):
        self.gpu_compute_done_event.record(self.compute_stream)

    def _wait_compute_done(self):
        self.comm_stream.wait_event(self.gpu_compute_done_event)

    def _wait_comm_done(self):
        self.compute_stream.wait_event(self.gpu_comm_done_event)

    def _cpu_yield(self):
        # It is critical for correctness that only one thread is running
        # at a time. These asserts just make sure that this is the only
        # thread running before waking the other one up and going to sleep
        assert forward_context._forward_context == self.forward_context
        assert current_stream() == self.current_stream
        assert not self.cpu_wait_event.is_set()

        self.cpu_signal_event.set()
        self.cpu_wait_event.wait()
        self.cpu_wait_event.clear()
        self._restore_context()

    def switch_to_comm(self):
        self.update_stream(self.comm_stream)

    def switch_to_compute(self):
        self.update_stream(self.compute_stream)

    def switch_to_comm_sync(self):
        self._signal_compute_done()
        self.update_stream(self.comm_stream)
        self._wait_compute_done()

    def switch_to_compute_sync(self):
        self._signal_comm_done()
        self.update_stream(self.compute_stream)
        self._wait_comm_done()

    def maybe_run_recv_hook(self):
        if self.recv_hook is not None:
            self.recv_hook()
            self.recv_hook = None

    def yield_(self):
        self.current_stream = current_stream()
        self._cpu_yield()
        self.update_stream(self.current_stream)

    def yield_and_switch_from_compute_to_comm(self):
        assert current_stream() == self.compute_stream
        self._signal_compute_done()
        self._cpu_yield()
        assert self.current_stream == self.compute_stream
        self.update_stream(self.comm_stream)
        self._wait_compute_done()

    def yield_and_switch_from_comm_to_compute(self):
        assert current_stream() == self.comm_stream
        self._signal_comm_done()
        self._cpu_yield()
        assert self.current_stream == self.comm_stream
        self.update_stream(self.compute_stream)
        self._wait_comm_done()


def dbo_enabled() -> bool:
    return len(_THREAD_ID_TO_CONTEXT) > 0


def dbo_current_ubatch_id() -> int:
    if len(_THREAD_ID_TO_CONTEXT) == 0:
        return 0
    return _THREAD_ID_TO_CONTEXT[threading.get_ident()]


def dbo_current_ubatch_token_offset() -> int:
    """Row offset of the calling ubatch inside the parent batch.

    Returns 0 when no DBO context is active on this thread.
    """
    if len(_THREAD_ID_TO_CONTEXT) == 0:
        return 0
    ctx = _CURRENT_CONTEXTS[_THREAD_ID_TO_CONTEXT[threading.get_ident()]]
    return ctx.token_offset


def _register_ubatch_function(func):
    def wrapper(*args, **kwargs):
        if len(_THREAD_ID_TO_CONTEXT) > 0:
            ctx_idx = _THREAD_ID_TO_CONTEXT[threading.get_ident()]
            ctx = _CURRENT_CONTEXTS[ctx_idx]
            func(ctx, *args, **kwargs)

    return wrapper


dbo_maybe_run_recv_hook = _register_ubatch_function(UBatchContext.maybe_run_recv_hook)
dbo_yield = _register_ubatch_function(UBatchContext.yield_)
dbo_yield_and_switch_from_compute_to_comm = _register_ubatch_function(
    UBatchContext.yield_and_switch_from_compute_to_comm
)
dbo_yield_and_switch_from_comm_to_compute = _register_ubatch_function(
    UBatchContext.yield_and_switch_from_comm_to_compute
)
dbo_switch_to_comm = _register_ubatch_function(UBatchContext.switch_to_comm)
dbo_switch_to_compute = _register_ubatch_function(UBatchContext.switch_to_compute)
dbo_switch_to_comm_sync = _register_ubatch_function(UBatchContext.switch_to_comm_sync)
dbo_switch_to_compute_sync = _register_ubatch_function(
    UBatchContext.switch_to_compute_sync
)


def dbo_register_recv_hook(recv_hook):
    if len(_THREAD_ID_TO_CONTEXT) > 0:
        ctx_idx = _THREAD_ID_TO_CONTEXT[threading.get_ident()]
        next_ctx = _CURRENT_CONTEXTS[(ctx_idx + 1) % _NUM_UBATCHES]
        next_ctx.recv_hook = recv_hook


def dbo_get_previous_event(func, *args, **kwargs):
    if len(_THREAD_ID_TO_CONTEXT) > 0:
        ctx_idx = _THREAD_ID_TO_CONTEXT[threading.get_ident()]
        ctx = _CURRENT_CONTEXTS[ctx_idx]
        # execute callable on the ubatch compute stream to record/wait events there
        with torch.cuda.stream(ctx.compute_stream):
            return func(*args, **kwargs)


class ARLaneContext:
    """A1 第二刀：TP-only 双 chunk 的执行上下文。

    与 ``UBatchContext`` 的三处**刻意差异**：
      1. **不写 ``_THREAD_ID_TO_CONTEXT``** ⇒ ``dbo_enabled()`` 恒为 False，
         MoE 侧 ``assert not dbo_enabled()`` 与
         ``if dbo_enabled():`` 分支全部留在 stock 路径；
      2. **不做 ``cpu_wait_event`` 交接** ⇒ 两个 chunk 真并发，而不是"单 GPU 交替"；
      3. scratch 隔离改由 **workspace lane**（``use_workspace_lane``）承担。

    ``cpu_wait_event`` 仅为兼容 ``UBatchRunner.finish()`` 的调用而存在，无交接语义。
    """

    def __init__(
        self,
        id: int,
        compute_stream: torch.cuda.Stream,
        forward_context: "ForwardContext",
        ready_barrier: threading.Barrier,
        lane: int,
        parent_stream: torch.cuda.Stream | None = None,
    ):
        self.id = id
        # **每个 chunk 一条自己的 compute stream** —— 真并发的前提。
        # DBO 之所以能共用一个 stream，是因为它靠 cpu_wait_event
        # 交接、任一时刻只有一个 chunk 在跑；
        # 我们要的是两流同时驻留，共用 stream 只会串行化，trace
        # 里也看不到"跨 lane 重叠"。
        self.compute_stream = compute_stream
        self.parent_stream = parent_stream
        self.start_event = torch.cuda.Event()
        self.done_event = torch.cuda.Event()
        self.forward_context = forward_context
        self.ready_barrier = ready_barrier
        self.lane = lane
        self.cpu_wait_event = threading.Event()
        self._lane_cm: AbstractContextManager[None] | None = None
        self._restored_stream = False

    def __enter__(self):
        _CURRENT_CONTEXTS[self.id] = self
        self.ready_barrier.wait()
        forward_context._forward_context = self.forward_context
        # 惰性导入：workspace.py 已 `from ...ubatching import
        # dbo_current_ubatch_id`，
        # 模块级互相 import 会成环。
        from vllm.v1.worker.workspace import use_workspace_lane

        self._lane_cm = use_workspace_lane(self.lane)
        self._lane_cm.__enter__()
        if current_stream() != self.compute_stream:
            torch.cuda.set_stream(self.compute_stream)
        # 等父流（发起本 step 的流）把输入张量准备好再开跑
        if self.parent_stream is not None:
            self.compute_stream.wait_event(self.start_event)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _CURRENT_CONTEXTS[self.id] = None
        if self._lane_cm is not None:
            # 让父流等本 chunk 算完（结果张量在父流上被消费）
            if self.parent_stream is not None:
                self.done_event.record(self.compute_stream)
                self.parent_stream.wait_event(self.done_event)
            self._lane_cm.__exit__(exc_type, exc_val, exc_tb)
        self._lane_cm = None
        return False


def make_ar_lane_contexts(
    num_micro_batches: int,
    compute_stream: torch.cuda.Stream,
    forward_contexts: list["ForwardContext"],
    ready_barrier: threading.Barrier,
) -> list[ARLaneContext]:
    """为 ``num_micro_batches`` 个 chunk 造 lane 上下文：**chunk i 固定用 lane i**。

    lane 必须是对 (stream, chunk 序号) 的静态函数：CUDA graph 捕获记录的是具体指针，
    轮换 lane 会让 replay 写进另一条 lane 的 buffer（别名）。
    """
    global _NUM_UBATCHES, _CURRENT_CONTEXTS
    assert num_micro_batches > 1, "num_micro_batches must be greater than 1"
    _NUM_UBATCHES = num_micro_batches
    if len(_CURRENT_CONTEXTS) < num_micro_batches:
        _CURRENT_CONTEXTS.extend([None] * (num_micro_batches - len(_CURRENT_CONTEXTS)))
    # 每条 lane 一条独立 compute stream；父流用事件与其对齐（入口
    # wait / 出口 record）。
    device = compute_stream.device
    lane_streams = [
        compute_stream if i == 0 else torch.cuda.Stream(device=device)
        for i in range(num_micro_batches)
    ]
    contexts = [
        ARLaneContext(
            id=i,
            compute_stream=lane_streams[i],
            forward_context=forward_contexts[i],
            ready_barrier=ready_barrier,
            lane=i,
            parent_stream=compute_stream,
        )
        for i in range(num_micro_batches)
    ]
    for ctx in contexts:
        if ctx.compute_stream is not compute_stream:
            ctx.start_event.record(compute_stream)
    return contexts


def make_ubatch_contexts(
    num_micro_batches: int,
    compute_stream: torch.cuda.Stream,
    comm_stream: torch.cuda.Stream,
    forward_contexts: list[ForwardContext],
    ready_barrier: threading.Barrier,
    schedule: str = "default",
    token_offsets: list[int] | None = None,
) -> list[UBatchContext]:
    global _NUM_UBATCHES, _CURRENT_CONTEXTS
    assert num_micro_batches > 1, "num_micro_batches must be greater than 1"

    _NUM_UBATCHES = num_micro_batches
    # Ensure the global context list is large enough
    if len(_CURRENT_CONTEXTS) < num_micro_batches:
        _CURRENT_CONTEXTS.extend([None] * (num_micro_batches - len(_CURRENT_CONTEXTS)))

    """
    Create a context manager for micro-batching synchronization.
    """
    cpu_events = [threading.Event() for _ in range(num_micro_batches)]
    gpu_comm_done_events = [torch.Event() for _ in range(num_micro_batches)]
    gpu_compute_done_events = [torch.Event() for _ in range(num_micro_batches)]

    ctxs = []
    for i in range(num_micro_batches):
        ctx = UBatchContext(
            id=i,
            compute_stream=compute_stream,
            comm_stream=comm_stream,
            forward_context=forward_contexts[i],
            ready_barrier=ready_barrier,
            cpu_wait_event=cpu_events[i],
            cpu_signal_event=cpu_events[(i + 1) % num_micro_batches],
            gpu_comm_done_event=gpu_comm_done_events[i],
            gpu_compute_done_event=gpu_compute_done_events[i],
            schedule=schedule,
            token_offset=token_offsets[i] if token_offsets else 0,
        )
        ctxs.append(ctx)

    return ctxs
