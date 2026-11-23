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

## Local DSV4 version lines

| Branch | Role |
| --- | --- |
| `main` | Mirror of upstream vLLM. |
| `dsv4-0.32` | Frozen 0.32 rollback line based on `base-v0.32.0`. |
| `dsv4-0.34` | 0.34 adopted code, ported independently from upstream `v0.34.0`. It may include test and documentation commits beyond the latest adopted tag. |
| `exp/<topic>` | Short-lived candidate branch cut from `dsv4-0.34`. |

Branches identify development lines. Adopted snapshots use `adopted-<date>[-topic]` tags. On adoption, fast-forward the candidate into `dsv4-0.34`, tag the snapshot and delete the candidate branch. On closure, create an `archive/<name>` tag at its tip, verify that the commit is reachable, then delete the branch. This clone's `origin` is upstream vLLM. It has no project remote.

| Adopted tag | Code snapshot | Runtime |
| --- | --- | --- |
| `adopted-2026-11-22-heartbeat` | `b29e8fa59` | `~/runtimes/vllm034-checkpoint-heartbeat-b29e8fa59-20261122` |
| `adopted-2026-11-21-fixed-prefill` | `40b2e9dae`, rollback | `~/runtimes/vllm034-fixed-prefill-40b2e9dae-20261121` |
| `adopted-2026-11-21` | `f2c2cb6ee`, earlier 0.34 rollback | `~/runtimes/vllm034-checkpoint-f2c2cb6ee-20261119` |
| `adopted-2026-11-18` | `c63bc4c73`, 0.32 rollback | `~/2026-11-17-uneven-lifetime-event/runtime-uneven-shared-lifetime-event-return` |

The currently deployed runtime is `~/runtimes/vllm034-d8c1375cc-20261123`, built from `d8c1375cc`. Relative to `adopted-2026-11-22-heartbeat`, the build only relocates runtime code and fixes snapshot nonce retention, preserving service behavior. See the [runtime adoption and rollback report](../dsv4flash-lab/experiments/reports/2026-11-23-运行时归位.md).

The adopted service keeps fixed DP prefill coordination enabled. Variable coordination and per-step CSV tracing remain disabled. The configuration and rollback line are recorded in the [lab STATE](../dsv4flash-lab/experiments/STATE.md). The fixed-prefill parent runtime has a [per-file provenance audit](../dsv4flash-lab/experiments/reports/2026-11-22-采用runtime溯源.md). The heartbeat runtime derives from that overlay and changes the ordered checkpoint publisher hook and engine progress polling, as recorded in the [runtime build manifest](../dsv4flash-lab/experiments/derived/20261122-hb-d91fa75/runtime-build.json).

| Historical branch name | Current reference |
| --- | --- |
| `dsv4-opt` | `dsv4-0.32` |
| `dsv4-v034-adapt-20261119`, the former 0.34 exploration line | `archive/0.34-exploration-20261121` at `2565a9999`, including closed prototypes and fixed-prefill development originals |
| `dsv4-0.34-adopted` | Deleted. Its adopted snapshot is `adopted-2026-11-21-fixed-prefill`. |
| `dsv4-0.34-checkpoint-heartbeat`, later `exp/cache-checkpoint-heartbeat` | Deleted after adoption. Its snapshot is `adopted-2026-11-22-heartbeat`. |
| `dsv4-0.34-fixed-prefill-candidate` | Deleted after the verified test patch was integrated. Source commit `2b9b17151` is preserved by `archive/0.34-fixed-prefill-test-source` and integrated as `fdc1b9ccd`. |
| `dsv4-0.34-kv-diagnostic` | `archive/0.34-kv-diagnostic` at `25ef0ed0a` |

The KV sizing, allocator replay and SM120 workspace work is documented in the [KV capacity and steady-state report](../dsv4flash-lab/experiments/reports/2026-11-19-vLLM034-KV容量与稳态.md). Its overlays were generated from `d17df001b` and `25ef0ed0a` using the lab's `scripts/runtime/kv_diagnostic.py`.
