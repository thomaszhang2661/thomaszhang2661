### Jian (Thomas) Zhang

LLM inference: low-bit KV caches, attention kernels on NVIDIA Hopper, and bugs where serving engines return wrong answers without an error.

- **Paper**: [Fast 4-bit KV-Cache Decoding on Hopper GPUs](https://arxiv.org/abs/2611.30027) (arXiv 2026) · code: [kv4-hopper](https://github.com/thomaszhang2661/kv4-hopper)
- **Kernel**: FlashInfer [#10152](https://github.com/flashinfer-ai/flashinfer/pull/10152), my SM90 decode kernel for the NVFP4 KV cache: 1.19–2.10× faster than FlashInfer's faster FP8 decode kernel on H200 (1.19–1.80× with XQA's PDL off)
- **Finding silent failures**
  - vLLM [#63081](https://github.com/vllm-project/vllm/pull/63081): data for this PR (by another author). FP8 KV drops R1-Distill-Qwen-7B on MATH-500 from 71.0% to 0.5%; keeping layer 0 in BF16 restores it
  - LMCache [#6701](https://github.com/LMCache/LMCache/pull/6701): showed this fix (by another author) must also cover the KV dtype; tested it end to end on H200
  - vLLM [#70274](https://github.com/vllm-project/vllm/pull/70274): my end-to-end test that catches the TurboQuant cached-KV bug on main
- **RFC**: vLLM [#70766](https://github.com/vllm-project/vllm/issues/70766), a fast Hopper path for 4-bit KV caches

More: [blog](https://thomaszhang2661.github.io) · [Google Scholar](https://scholar.google.com/citations?user=adMxr48AAAAJ) · [LinkedIn](https://www.linkedin.com/in/jian-zhang-thomas/)
