<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap LLM serving for everyone
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentation</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
</p>

🔥 We have built a vLLM website to help you get started with vLLM. Please visit [vllm.ai](https://vllm.ai) to learn more.
For events, please visit [vllm.ai/events](https://vllm.ai/events) to join us.

---

## About

vLLM is a fast and easy-to-use library for LLM inference and serving.

Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley, vLLM has grown into one of the most active open-source AI projects built and maintained by a diverse community of many dozens of academic institutions and companies from over 2000 contributors.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- Continuous batching of incoming requests, chunked prefill, prefix caching
- Fast and flexible model execution with piecewise and full CUDA/HIP graphs
- Quantization: FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, ModelOpt, TorchAO, and [more](https://docs.vllm.ai/en/latest/features/quantization/index.html)
- Optimized attention kernels including FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA, and Triton
- Optimized GEMM/MoE kernels for various precisions using CUTLASS, TRTLLM-GEN, CuTeDSL
- Speculative decoding including n-gram, suffix, EAGLE, DFlash
- Automatic kernel generation and graph-level transformations using torch.compile
- Disaggregated prefill, decode, and encode

vLLM is flexible and easy to use with:

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, Intel GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, Iluvatar CoreX GPU, and more.

vLLM seamlessly supports 200+ model architectures on Hugging Face, including:

- Decoder-only LLMs (e.g., Llama, Qwen, Gemma)
- Mixture-of-Expert LLMs (e.g., Mixtral, DeepSeek-V3, Qwen-MoE, GPT-OSS)
- Hybrid attention and state-space models (e.g., Mamba, Qwen3.5)
- Multi-modal models (e.g., LLaVA, Qwen-VL, Pixtral)
- Embedding and retrieval models (e.g., E5-Mistral, GTE, ColBERT)
- Reward and classification models (e.g., Qwen-Math)

Find the full list of supported models [here](https://docs.vllm.ai/en/latest/models/supported_models.html).

## Getting Started

Install vLLM with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
uv pip install vllm
vllm download-kernels  # precompiled kernels for faster startup
```

Or [build from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source) for development.

Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

- [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
- [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) for how to get involved.

## Citation

If you use vLLM for your research, please cite our [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact Us

<!-- --8<-- [start:contact-us] -->
- For technical questions and feature requests, please use GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- For discussing with fellow users, please use the [vLLM Forum](https://discuss.vllm.ai)
- For coordinating contributions and development, please use [Slack](https://slack.vllm.ai)
- For security disclosures, please use GitHub's [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) feature
- For collaborations and partnerships, please contact us at [collaboration@vllm.ai](mailto:collaboration@vllm.ai)
<!-- --8<-- [end:contact-us] -->

## Media Kit

- If you wish to use vLLM's logo, please refer to [our media kit repo](https://github.com/vllm-project/media-kit)

## DeepSeek-V4-Flash (4× RTX PRO 6000 Blackwell) Optimization & Quickstart

This branch (`dsv4-0.34`, latest release **V8.3**) contains the four-GPU (`4× RTX PRO 6000 Blackwell`, 96 GB, SM120, PCIe 5.0 without NVLink) inference optimizations for `DeepSeek-V4-Flash-0731` built on top of `vLLM 0.34.0`:

- **Attention DP4/TP1 + R6 Uneven Dual-Stream Microbatching**: Localizes 5-group KV cache (`1 Full + 2 SWA + 2 Compressor`) per rank and overlaps cross-GPU PCIe MoE collectives across two interleaved CUDA streams (`V4FLASH_DP4_R6_ENABLE=1`, `V4FLASH_MOE_TILE_M32=1`, `B12X_DYNAMIC_MAX_ACTIVE_CLUSTERS=180`).
- **Five-Group Soft Checkpoints & Three-Tier KV Cache (L0 GPU / L1 Host / L2 Shared `tmpfs`)**: Protects periodic 4,096-token 5-group recovery bundles (`V4FLASH_KV_SOFT_CHECKPOINT=1`), pairs 64 GiB/rank Host DRAM (`--kv-offloading-size 64`) with a cross-rank shared `tmpfs` tier (`vllm.v1.kv_offload.tiering.fs.agentx_tmpfs.AgentXTmpfsTierManager`), and bounds promotion scans via confirmed pending-hit upper bounds.
- **Recompute-Cost-Aware Routing (`WorkloadRouter`)**: Central IPC routing authority (`vllm.v1.checkpoint_routing.server`) and middleware (`CheckpointRoutingMiddleware`) with 50 ms per-rank workload snapshots and $\beta=4$ recompute cost weighting.
- **Adaptive DP Prefill Hold, Ready Short-Tail Priority & SRPF**: Synchronizes cross-rank step elapsed times (`400 ms` budget, `1,024`-row threshold) with async Host KV double-buffering; prioritizes ready short tails ($\le 2,048$ uncached tokens) and allocates remaining budget by Shortest Remaining Prefill First (SRPF) while active chunked prefills are in flight.
- **DSpark K5 SM120 Native 6-Row Indexer & Native Transposed PV Prefill**: Enables SM120 native 6-row paged MQA indexer (`V4FLASH_INDEXER_SM120_NATIVE_NEXT_N=1`) for `num_speculative_tokens=5` (`q_len=6` FULL CUDA Graph replay) and supports the FlashInfer SM120 native transposed PV prefill kernel (`tools/recipes/dsv4/sm120-prefill-native-pv.patch` via `V4FLASH_NATIVE_PV_LIBRARY`).

### Launching the 4-GPU V8.3 Service

1. **Start the shared routing authority** (writes IPC socket configuration to `/tmp/dsv4-stage/shared-config.json`):

```bash
mkdir -p /tmp/dsv4-stage /dev/shm/dsv4-tmpfs-kv
python -P -m vllm.v1.checkpoint_routing.server \
  --plan plan.json \
  --shared-config /tmp/dsv4-stage/shared-config.json \
  --stage /tmp/dsv4-stage &
```

2. **Start the 4-GPU `DP4/TP1` vLLM server**:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export B12X_DYNAMIC_MAX_ACTIVE_CLUSTERS=180
export V4FLASH_DP4_R6_ENABLE=1
export V4FLASH_AR_DUAL=1
export V4FLASH_AR_LANES=2
export V4FLASH_AR_ATTN_SERIAL=1
export V4FLASH_AR_DUAL_MIN_TOKENS=4096
export V4FLASH_AR_SCHEDULE=overlap
export V4FLASH_MOE_TILE_M32=1
export V4FLASH_KV_SHARED_REPLAY=1
export V4FLASH_KV_SOFT_CHECKPOINT=1
export V4FLASH_KV_SOFT_CHECKPOINT_PAGES=18000
export V4FLASH_INDEXER_SM120_NATIVE_NEXT_N=1
export DSV4_CHECKPOINT_SHARED_CONFIG=/tmp/dsv4-stage/shared-config.json
export V4FLASH_WORKLOAD_SNAPSHOTS=/tmp/dsv4-stage/workload
# Optional: path to sparse_mla_sm120.so built with tools/recipes/dsv4/sm120-prefill-native-pv.patch
# export V4FLASH_NATIVE_PV_LIBRARY=/path/to/sparse_mla_sm120.so

vllm serve /path/to/DeepSeek-V4-Flash-0731 \
  --trust-remote-code \
  --served-model-name deepseek-v4-flash \
  --host 127.0.0.1 --port 8076 \
  --tensor-parallel-size 1 --data-parallel-size 4 \
  --moe-backend b12x \
  --kv-cache-dtype fp8 --attention_config.indexer_kv_dtype fp8 \
  --block-size 256 --max-num-seqs 256 --max-model-len 1048576 \
  --gpu-memory-utilization 0.952 \
  --max-num-batched-tokens 8192 --max-cudagraph-capture-size 1024 \
  --enable-prefix-caching --prefix-cache-retention-interval 4096 \
  --scheduler-reserve-full-isl \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic"}' \
  --tokenizer-mode deepseek_v4 --tool-call-parser deepseek_v4 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
  --renderer-num-workers 4 \
  --middleware vllm.v1.checkpoint_routing.cache_checkpoint_live.CheckpointRoutingMiddleware \
  --kv-offloading-size 64 \
  --kv-transfer-config '{"kv_connector": "OffloadingConnector", "engine_id": "dsv4-v83", "kv_role": "kv_both", "kv_connector_extra_config": {"spec_name": "TieringOffloadingSpec", "secondary_tiers": [{"type": "AgentXTmpfsTierManager", "module_path": "vllm.v1.kv_offload.tiering.fs.agentx_tmpfs", "root_dir": "/dev/shm/dsv4-tmpfs-kv", "n_read_threads": 4, "n_write_threads": 4, "locality": "LOCAL", "backpressure": {"backpressure_cls": "vllm.v1.kv_offload.tiering.fs.agentx_tmpfs.TmpfsCapacityDetector", "root_dir": "/dev/shm/dsv4-tmpfs-kv"}}]}}'
```
