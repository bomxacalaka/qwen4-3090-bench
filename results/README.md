# Benchmark methodology

The client sends one request at a time to the local OpenAI-compatible completions endpoint. Each profile gets a short warmup. Every measured prompt has an exact token count, a deterministic seed, and a different leading identifier for each trial. Each request uses greedy decoding and forces 256 output tokens so end-of-sequence behavior cannot change the workload.

- **TTFT** measures wall time from sending the request to receiving the first nonempty text event. It includes prompt ingestion and local API overhead.
- **Encode / prefill** divides the number of uncached input tokens by the change in vLLM’s `request_prefill_time_seconds_sum` for one request. This measures text prompt processing on the server. The prefill files contain one additional 256-output-token trial per workload and profile.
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

The memory CSVs sample at roughly 1 Hz after each server is ready, through the instrumented notes and source runs. GPU memory is the whole-card NVIDIA SMI reading. Host RAM is anonymous plus shared memory within the Docker cgroup. The CSVs also include the total cgroup charge, which includes the checkpoint filesystem cache. The memory peaks in the README are the largest sampled values across the workload sweep. The seven checkpoint shards total **42.50 GiB**.

## Repeat the measurement

Start one profile at a time with [serve.sh](../serve.sh). Wait for health to succeed, then run both workloads. Stop that container before starting the other profile.

```bash
python3 benchmark.py --workload notes 8192 64000 128000
python3 benchmark.py --workload source 32000
```

For encode and memory, run the sampler in a second terminal during the measured requests. It reads the container’s cgroup v2 memory counters and accepts a GPU index or UUID as the second argument. Reserve the server for this benchmark so the counter changes correspond to one request.

```bash
./sample-memory.sh qwen4-3090-bench 0 > memory.csv
```

```bash
python3 benchmark.py --server-prefill --runs 1 --workload notes 8192 64000 128000
python3 benchmark.py --server-prefill --runs 1 --workload source 32000
docker stop qwen4-3090-bench
```

[Selective decode notes](selective-notes.jsonl) · [Selective decode source](selective-source.jsonl) · [Baseline decode notes](baseline-notes.jsonl) · [Baseline decode source](baseline-source.jsonl)

[Selective prefill notes](selective-prefill-notes.jsonl) · [Selective prefill source](selective-prefill-source.jsonl) · [Baseline prefill notes](baseline-prefill-notes.jsonl) · [Baseline prefill source](baseline-prefill-source.jsonl)

[Selective memory](selective-memory.csv) · [Baseline memory](baseline-memory.csv)

Run `python3 results/plot.py` with Matplotlib installed to regenerate the README chart from the raw runs.
