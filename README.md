# Jian (Thomas) Zhang

**LLM inference systems — low-bit KV caches, GPU kernels, and silent-failure testing for serving engines.**

I work on making LLM serving cheaper on the GPUs that are already deployed, and on catching the numerical bugs that make it silently wrong.

[![arXiv](https://img.shields.io/badge/arXiv-2611.30027-b31b1b)](https://arxiv.org/abs/2611.30027)
[![PyPI](https://img.shields.io/pypi/v/kv4-hopper)](https://pypi.org/project/kv4-hopper/)
[![Website](https://img.shields.io/badge/website-thomaszhang2661.github.io-blue)](https://thomaszhang2661.github.io)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-jian--zhang--thomas-0077B5)](https://www.linkedin.com/in/jian-zhang-thomas/)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--5969--4091-green)](https://orcid.org/0009-0004-5969-4091)

---

## Research

### Faster than FP8 without FP4 hardware: 4-bit KV-cache decoding on Hopper GPUs
[arXiv:2611.30027](https://arxiv.org/abs/2611.30027) · [kv4-hopper](https://github.com/thomaszhang2661/kv4-hopper) · `pip install kv4-hopper`

Hopper GPUs (H100, H200) serve a large share of today's LLM traffic but have no FP4 hardware, and the 4-bit KV caches shipped in vLLM decode *slower* than FP8 on them. I show this is a property of the kernels, not the format:

- **Diagnosis.** An instruction-issue budget (~7 thread instructions/byte on H200) explains why existing 4-bit kernels stall. Predictions written before the runs held on H100, A100, and RTX A5000.
- **Kernel.** A Hopper-native 4-bit decode kernel is **1.10–1.48× faster than the fastest FP8 kernels** (TensorRT-LLM XQA, FlashAttention-4 FP8) at all 11 tested shapes; an FP8-tensor-core variant reaches **1.22–1.76×**.
- **In vLLM.** Decode steps **1.12–1.64× faster** than FP8 at batch ≥ 8; **1.63× more tokens** in the same memory; **≥ 1.20× the sustained request rate** on Qwen3-32B in a pre-registered serving test.
- **Accuracy.** Losses above ~3.5 points vs. BF16 KV excluded on five models with repeated runs and paired tests.

### Silent failures in LLM serving engines *(in progress)*

Quantized KV caches, prefix caching, and engine fast paths can return wrong answers with HTTP 200 and no log warning. Building tests that catch these bugs and reproducing real ones across engines and GPUs.

---

## Open-source contributions

| Project | Contribution | Link |
|---|---|---|
| **vLLM** | RFC: Hopper 4-bit KV decode path | [#70766](https://github.com/vllm-project/vllm/issues/70766) |
| **vLLM** | Cache-path canary test for KV-cache regressions | [PR #70274](https://github.com/vllm-project/vllm/pull/70274) |
| **vLLM** | Data showing FP8 KV silently breaks Qwen2-family reasoning at layer 0 | [#41343](https://github.com/vllm-project/vllm/issues/41343), [#63081](https://github.com/vllm-project/vllm/pull/63081) |
| **vLLM** | UltraQuant scale constant is MSE-optimal before the power-of-two snap, not after; fixes cut KV-quantization KL by 40–56% | [#67176](https://github.com/vllm-project/vllm/issues/67176) |
| **FlashInfer** | Paged NVFP4 decode kernel for Hopper | [#10098](https://github.com/flashinfer-ai/flashinfer/issues/10098), [PR #10152](https://github.com/flashinfer-ai/flashinfer/pull/10152) |
| **BitDecoding** | Found that the Hopper K path decodes only 32 of 128 head dimensions; reproducer | [Issue #8](https://github.com/OpenBitSys/BitDecoding/issues/8) |

---

## Background

- **M.S. Computer Science**, Northeastern University (2026)
- **Ph.D., Condensed Matter Physics**, Institute of Physics, Chinese Academy of Sciences · B.S. Physics, Lanzhou University
  Numerical methods for correlated electrons (LDA+Gutzwiller); prior industry work in computer vision, OCR, and recommendation systems

---

<p align="center">
  <img src="https://github-readme-stats.vercel.app/api?username=thomaszhang2661&show_icons=true&hide_border=true&count_private=false&theme=default" height="150"/>
  &nbsp;
  <img src="https://github-readme-streak-stats.herokuapp.com/?user=thomaszhang2661&hide_border=true" height="150"/>
</p>
