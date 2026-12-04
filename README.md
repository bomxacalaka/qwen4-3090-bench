# Qwen4-35B-A3B on one RTX 3090

Serve text with the Qwen4-35B-A3B NVFP4 checkpoint on one 24 GB RTX 3090. The tuned vLLM profile keeps a **131,072-token context window** by pinning the model's n-gram table in host RAM and offloading only selected MoE down-projection weights.

## Benchmarks

At 128,000 input tokens, selective offload raised prompt processing from **2,723 to 4,159 input tok/s**, decode from **46.5 to 87.1 tok/s** (**1.87×**), and cut time to first token from **47.0 to 31.0 s**.

![Grouped bars comparing prompt processing and median decode speed](results/benchmark.png)

| Workload | Input tokens | Baseline encode | Tuned encode | Baseline decode | Tuned decode | TTFT baseline → tuned |
|---|---:|---:|---:|---:|---:|---:|
| Notes | 8,192 | 2,826 tok/s | **4,380 tok/s** | 46.9 tok/s | **89.0 tok/s** | 2.91 → 1.87 s |
| Source | 32,000 | 2,629 tok/s | **3,938 tok/s** | 46.8 tok/s | **88.0 tok/s** | 12.19 → 8.20 s |
| Notes | 64,000 | 2,755 tok/s | **4,253 tok/s** | 46.7 tok/s | **88.2 tok/s** | 23.25 → 15.11 s |
| Notes | 128,000 | 2,723 tok/s | **4,159 tok/s** | 46.5 tok/s | **87.1 tok/s** | 46.99 → 31.05 s |

Measured on one RTX 3090 24 GB (250 W cap, PCIe 4.0 ×16), with a Ryzen 5 7600X and 64 GB of system RAM. Encode is text prefill measured by the vLLM server in one instrumented request per row. Decode and time to first token (TTFT) are medians of three independent streaming requests with 256 output tokens, at concurrency one. [Methodology and raw runs](results/README.md)

### RAM and VRAM

| Peak sampled memory | Baseline | Selective offload |
|---|---:|---:|
| GPU VRAM (whole card) | 22.71 GiB | 22.79 GiB |
| Host RAM (anonymous + shared) | 24.22 GiB | 24.06 GiB |
| Container RAM charge (includes filesystem cache) | 32.00 GiB | 32.00 GiB |

Memory was sampled at approximately 1 Hz across the instrumented requests after the server was ready. [Memory measurements](results/README.md#runtime)

## Run the model

Use Linux, Docker with NVIDIA Container Toolkit, Python 3.10+, and the Hugging Face CLI. Allow space for the **42.50 GiB** checkpoint, the Docker image, and local caches. The tested machine had 64 GB of RAM. The service binds to loopback.

1. Download the exact checkpoint revision.

   ```bash
   hf download local-inference-lab/Qwen4-35B-A3B-NVFP4 \
     --revision 42496ec4a707b56858943534cf3cd5b5aab93f15 \
     --local-dir model

   # Optional integrity check for all seven weight shards.
   (cd model && sha256sum -c ../model-shards.sha256)
   ```

2. Start the tuned profile and wait for vLLM to finish loading.

   ```bash
   ./serve.sh selective model
   docker logs -f qwen4-3090-bench
   ```

   Docker pulls the pinned vLLM image on first use. Use `GPU_DEVICE` to select an NVIDIA GPU by index or UUID. The launcher enables vLLM's `--trust-remote-code` to load the tokenizer from the pinned model revision.

3. Call the OpenAI-compatible API.

   ```bash
   curl -fsS http://127.0.0.1:18949/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"model":"qwen4-nvfp4","messages":[{"role":"user","content":"Explain how PCIe lanes work."}],"max_tokens":128}'
   ```

Weights are distributed by the checkpoint publisher on Hugging Face. This repository contains the download instructions, SHA-256 sums, vLLM profiles, and benchmark code. [Base model](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Pinned NVFP4 checkpoint](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/tree/42496ec4a707b56858943534cf3cd5b5aab93f15)

## What improved decode

Both profiles use CUDA graphs for decode, FP8 main KV cache, a BF16 sparse indexer, 2,048-token prefill chunks, and the model's existing FP8 Engram table in pinned system RAM. The pinned allocation setting keeps the host allocator from rounding the roughly 19 GiB table to 32 GiB.

The baseline lets vLLM choose where to spend its 2 GiB CPU offload budget. The selective profile targets `w2_weight`, the routed experts' down-projection weights. Each token activates a subset of experts. Separate 512-token spot checks recorded roughly 19–21 GB/s of GPU PCIe receive traffic on the baseline and 8 GB/s with selective offload. [vLLM weight offload options](https://docs.vllm.ai/en/latest/configuration/engine_args/#offloadconfig)

Keeping all transformer weights on the 3090 exhausted the memory vLLM needed for its KV cache during a 16K startup test. Two-token multi-token prediction (MTP) fit with a higher CPU offload budget, but generated **73.9 tok/s at 128,000 input tokens** in a separate exploratory run. The released profile uses ordinary decode.

## Credits and inspiration

- Qwen built the base model. Local Inference Lab published the mixed-precision NVFP4 checkpoint produced with NVIDIA Model Optimizer. [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Checkpoint card](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4) · [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer)
- HyperQwen inspired the single-card constraints and the experiments with long-context KV cache and speculative decoding. The measured profiles use the pinned vLLM image directly. [HyperQwen](https://github.com/syv-ai/HyperQwen)
- vLLM provides the Engram implementation, CUDA graph execution, and selectable CPU weight offload used here. DeepSeek Engram supplies architectural background for conditional n-gram memory. [vLLM Engram](https://docs.vllm.ai/en/latest/features/engram/) · [DeepSeek Engram](https://github.com/deepseek-ai/Engram)
- Lightning-Ngram and vLLM Ngram Pager informed the investigation of RAM and SSD lookup tradeoffs. [Lightning-Ngram](https://github.com/Frank0415/lightning-ngram) · [vLLM Ngram Pager](https://github.com/monochromegane/vllm-ngram-pager)

The scripts are Apache-2.0 licensed. The checkpoint retains its upstream license. [Repository license](LICENSE) · [Checkpoint license](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/blob/42496ec4a707b56858943534cf3cd5b5aab93f15/LICENSE)
