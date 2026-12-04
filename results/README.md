# Benchmark methodology

The client sends one request at a time to the local OpenAI-compatible completions endpoint. Each profile gets a short warmup. Every measured prompt has an exact token count, a deterministic seed, and a different leading identifier for each trial. Each request uses greedy decoding and forces 256 output tokens so end-of-sequence behavior cannot change the workload.

- **TTFT** measures wall time from sending the request to receiving the first nonempty text event. It includes prompt ingestion and local API overhead.
- **Decode** divides the output token count minus one by the time between the first and last nonempty text events. These are client-side streaming measurements. A single stream event can represent multiple tokens.
- **Notes** uses generated field notes at 8,192, 64,000, and 128,000 input tokens. **Source** uses slices of Python 3.12.9's installed standard library at 32,000 tokens. Use the same Python patch version and standard-library files for the closest comparison. The runner checks prompt and output token totals reported by vLLM.
- The README reports the median of three requests per workload and context size. The JSONL files retain each trial. These figures describe single-user throughput for the supplied prompts.

## Runtime

| Component | Configuration |
|---|---|
| GPU | GeForce RTX 3090 24 GB, 250 W power cap, PCIe 4.0 ×16 |
| Host | AMD Ryzen 5 7600X, 64 GB system RAM |
| NVIDIA driver | 580.196.07 |
| Docker | 29.6.2 |
| vLLM | 0.1.dev26393+gf247de72b, build `f247de72ba79b767ef778ec3b8ae042f77f56c13` |
| OCI image digest | `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` |
| Model revision | `42496ec4a707b56858943534cf3cd5b5aab93f15` |

The profiles share the model, software, prompt sizes, output lengths, prefill chunk size, cache precision, and decode graph mode. The baseline uses `--cpu-offload-gb 2` and `--gpu-memory-utilization 0.96`. The selective profile uses `--cpu-offload-gb 2.125 --cpu-offload-params w2_weight` and `--gpu-memory-utilization 0.97`. These numbers compare the complete working profiles.

In a separate pre-release 128K run, the selective profile peaked at **22.8 GiB of GPU memory** (whole-card NVIDIA SMI reading) and **24.1 GiB of anonymous plus shared host memory** (Docker cgroup). Allow extra host RAM for the operating system, containers, and the filesystem cache. The seven checkpoint shards total **42.50 GiB**.

## Repeat the measurement

Start one profile at a time with [serve.sh](../serve.sh). Wait for health to succeed, then run both workloads. Stop that container before starting the other profile.

```bash
python3 benchmark.py --workload notes 8192 64000 128000
python3 benchmark.py --workload source 32000
docker stop qwen4-3090-bench
```

[Selective notes](selective-notes.jsonl) · [Selective source](selective-source.jsonl) · [Baseline notes](baseline-notes.jsonl) · [Baseline source](baseline-source.jsonl)

Run `python3 results/plot.py` with Matplotlib installed to regenerate the README chart from the raw runs.
