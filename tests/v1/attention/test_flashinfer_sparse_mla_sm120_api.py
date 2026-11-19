# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Behavior checks for FlashInfer SM120 sparse MLA backend selection."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import set_current_vllm_config
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    required_sm120_sparse_topk,
)
from vllm.platforms.interface import DeviceCapability
from vllm.utils import flashinfer as fi_utils
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dsv4_workspace_growth_preserves_earlier_graph_replay(monkeypatch) -> None:
    """A larger capture must not free scratch still referenced by an old graph."""
    import vllm.models.deepseek_v4.nvidia.flashinfer_sparse as backend

    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 sparse MLA")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    workspaces = {device: torch.empty(64, dtype=torch.uint8, device=device)}
    retired: list[torch.Tensor] = []
    monkeypatch.setattr(backend, "_flashinfer_dsv4_workspace_by_device", workspaces)
    monkeypatch.setattr(backend, "_flashinfer_dsv4_retired_workspaces", retired)
    cache = torch.zeros((1, 256, 1, 584), dtype=torch.uint8, device=device)
    extra_cache = torch.zeros((1, 64, 1, 584), dtype=torch.uint8, device=device)
    captured = []
    for tokens in (2, 16):
        query = torch.randn((tokens, 64, 512), dtype=torch.bfloat16, device=device)
        output = torch.empty_like(query)
        kwargs = dict(
            query=query,
            swa_kv_cache=cache,
            compressed_kv_cache=extra_cache,
            sparse_indices=torch.zeros((tokens, 128), dtype=torch.int32, device=device),
            extra_sparse_indices=torch.zeros(
                (tokens, 1, 8192), dtype=torch.int32, device=device
            ),
            swa_topk_lens=torch.full((tokens,), 128, dtype=torch.int32, device=device),
            extra_sparse_topk_lens=torch.full(
                (tokens,), 8192, dtype=torch.int32, device=device
            ),
            out=output,
            bmm1_scale=512**-0.5,
            kv_layout="NHD",
        )
        for _ in range(3):
            backend.run_flashinfer_sm120_sparse_attention(**kwargs)
        torch.accelerator.synchronize()
        expected = output.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            backend.run_flashinfer_sm120_sparse_attention(**kwargs)
        captured.append((graph, output, expected, kwargs))
    assert len(retired) == 2
    assert workspaces[device].numel() > retired[-1].numel()
    for graph, output, expected, _inputs in captured:
        output.fill_(float("nan"))
        graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(output, expected)


def _fake_vllm_config(model_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type, index_topk=2048),
        ),
    )


def test_sm120_backend_uses_dedicated_backend_name() -> None:
    assert FlashInferMLASparseSM120Backend.get_name() == "FLASHINFER_MLA_SPARSE_SM120"
    assert (
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120.get_class()
        is FlashInferMLASparseSM120Backend
    )


def test_sm120_backend_uses_sparse_mqa_for_prefill() -> None:
    impl_cls = FlashInferMLASparseSM120Backend.get_impl_cls()

    assert impl_cls.is_sparse
    assert not impl_cls.supports_dense_mha_prefill


def test_v32_glm_sm120_backend_accepts_glm_block_size(
    monkeypatch,
) -> None:
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)

    with set_current_vllm_config(_fake_vllm_config("glm4_moe")):
        invalid_reasons = FlashInferMLASparseSM120Backend.validate_configuration(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=256,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=DeviceCapability(12, 0),
            attn_type="decoder",
        )

    assert invalid_reasons == []


def test_sm120_dsv4_capability_checks_exact_dispatch_shape(monkeypatch) -> None:
    fake_module = SimpleNamespace(
        _DECODE_DSV4_DISPATCH=frozenset({(32, 128), (32, 192)})
    )
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)
    monkeypatch.setattr(fi_utils, "_get_submodule", lambda _name: fake_module)
    fi_utils.has_flashinfer_sparse_mla_sm120_config.cache_clear()

    assert fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 128)
    assert fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 192)
    assert not fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 256)
    assert not fi_utils.has_flashinfer_sparse_mla_sm120_config(16, 192)

    fi_utils.has_flashinfer_sparse_mla_sm120_config.cache_clear()


def test_sm120_dsv4_required_topk_tracks_dspark_width() -> None:
    causal = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    dspark = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )

    assert required_sm120_sparse_topk(causal, 128) == 128
    assert required_sm120_sparse_topk(dspark, 128) == 192
