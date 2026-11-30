### Jian (Thomas) Zhang

I work on LLM inference: low-bit KV caches, attention kernels on NVIDIA Hopper, and finding cases where serving engines return wrong answers without an error.

**Paper.** Fast 4-bit KV-Cache Decoding on Hopper GPUs: Why Existing Kernels Are Slow and How to Fix Them. [arXiv:2611.30027](https://arxiv.org/abs/2611.30027) · code: [kv4-hopper](https://github.com/thomaszhang2661/kv4-hopper)

**Open source** (status as of 2026-11-30)
- FlashInfer [#10152](https://github.com/flashinfer-ai/flashinfer/pull/10152) (in review): SM90 decode kernel for the NVFP4 KV cache, 1.17–2.13× faster than FlashInfer's faster FP8 decode kernel (XQA / FA2) at six shapes on H200.
- vLLM [#63081](https://github.com/vllm-project/vllm/pull/63081): data for a startup warning on a large layer-0 key bias; FP8 KV drops R1-Distill-Qwen-7B on MATH-500 from 71.0% to 0.5%, layer 0 in BF16 restores 71.5%.
- vLLM [#70274](https://github.com/vllm-project/vllm/pull/70274): backend-independent cache-path test; catches the TurboQuant cached-KV bug on main (8/8 answers lost).
- LMCache [#6701](https://github.com/LMCache/LMCache/pull/6701): showed the cache-identity bug also covers the KV dtype (fp8 / int8 caches read across each other after a restart, no error); tested the fix on H200.
- vLLM [#70766](https://github.com/vllm-project/vllm/issues/70766) (RFC): a fast Hopper path for 4-bit KV caches.

Full list and posts: [thomaszhang2661.github.io](https://thomaszhang2661.github.io)
