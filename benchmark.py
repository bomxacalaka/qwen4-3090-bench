#!/usr/bin/env python3
"""Measure prefill, streaming TTFT, and decode rate at concurrency one."""
import argparse
import json
import random
import statistics
import sysconfig
import time
import urllib.request
from pathlib import Path

TOPICS = (
    "woodland habitats", "coastal erosion", "ancient trade routes",
    "climate archives", "volcanic soils", "forest pollinators",
    "deep sea currents", "glacier movement", "desert rainfall",
)


class Client:
    def __init__(self, origin, model):
        self.origin = origin.rstrip("/")
        self.model = model

    def post(self, route, payload):
        request = urllib.request.Request(
            self.origin + route,
            data=json.dumps({"model": self.model, **payload}).encode(),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=300)

    def encode(self, prompt):
        with self.post("/tokenize", {"prompt": prompt, "add_special_tokens": False}) as response:
            return json.load(response)["tokens"]

    def prefill_counters(self):
        names = (
            "vllm:request_prefill_time_seconds_sum",
            "vllm:request_prefill_time_seconds_count",
            "vllm:prompt_tokens_cached_total",
        )
        counters = {name: 0.0 for name in names}
        seen = set()
        with urllib.request.urlopen(self.origin + "/metrics", timeout=10) as response:
            for raw in response:
                line = raw.decode()
                name = line.partition("{")[0].partition(" ")[0]
                if name in counters:
                    counters[name] += float(line.rsplit(maxsplit=1)[-1])
                    seen.add(name)
        if seen != set(names):
            raise RuntimeError("Missing vLLM prefill counters. Run one measured request at a time.")
        return tuple(counters[name] for name in names)

    def measure(self, prompt, output_tokens, server_prefill):
        if not server_prefill:
            return self.generate(prompt, output_tokens)
        before_s, before_count, before_cached = self.prefill_counters()
        result = self.generate(prompt, output_tokens)
        after_s, after_count, after_cached = self.prefill_counters()
        elapsed = after_s - before_s
        cached = after_cached - before_cached
        if after_count - before_count != 1 or elapsed <= 0 or not 0 <= cached < len(prompt):
            raise RuntimeError("Unexpected counter change. Reserve the server for this benchmark.")
        result.update(prefill_s=elapsed, prefill_tokens_s=(len(prompt) - cached) / elapsed,
                      cached_prompt_tokens=int(cached))
        return result

    def generate(self, prompt, output_tokens):
        started = time.perf_counter()
        first = last = usage = None
        with self.post("/v1/completions", {
            "prompt": prompt, "temperature": 0, "max_tokens": output_tokens,
            "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True},
        }) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                arrived = time.perf_counter()
                event = json.loads(line[6:])
                if event.get("error"):
                    raise RuntimeError(event["error"])
                if event.get("usage"):
                    usage = event["usage"]
                if event.get("choices") and event["choices"][0].get("text"):
                    last = arrived
                    if first is None:
                        first = arrived
        if first is None or last == first or usage is None:
            raise RuntimeError("Incomplete completion stream")
        if usage["completion_tokens"] != output_tokens or usage["prompt_tokens"] != len(prompt):
            raise RuntimeError(f"Unexpected token counts in stream: {usage}")
        return {
            "output_tokens": output_tokens,
            "ttft_s": first - started,
            "decode_tokens_s": (output_tokens - 1) / (last - first),
        }


def corpus(client, workload):
    if workload == "source":
        modules = sorted(Path(sysconfig.get_path("stdlib")).glob("*.py"))
        random.Random(123).shuffle(modules)
        source = "\n\n".join(path.read_text(encoding="utf-8") for path in modules[:55])
        tokens = []
        for offset in range(0, len(source), 100_000):
            tokens.extend(client.encode(source[offset:offset + 100_000]))
        suffix = client.encode("\n\nSummarize the Python code above, grouping its definitions by purpose.\n\n")
        return tokens, suffix
    paragraphs = [
        client.encode(
            f"Field note on {topic}. The team checked the instruments before leaving "
            "the station and recorded the date, location, temperature, and principal "
            f"observations. Later, they compared their notes on {topic} with the previous "
            "survey and documented any discrepancies for the next visit.\n\n"
        )
        for topic in TOPICS
    ]
    suffix = client.encode("Based on these field notes, write a detailed summary of the survey procedure.\n\n")
    return paragraphs, suffix


def build_prompt(client, workload, size, trial, content, suffix):
    seed = size * 17 + trial
    rng = random.Random(seed)
    prompt = client.encode(f"Notebook number {seed}.\n\n")
    body_size = size - len(prompt) - len(suffix)
    if body_size <= 0:
        raise ValueError("Prompt size is too small for the benchmark instructions")
    if workload == "source":
        if body_size > len(content):
            raise ValueError("The local standard library did not provide enough source tokens")
        offset = rng.randrange(len(content) - body_size + 1)
        prompt.extend(content[offset:offset + body_size])
    else:
        while len(prompt) < size - len(suffix):
            prompt.extend(rng.choice(content))
    return prompt[:size - len(suffix)] + suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="+")
    parser.add_argument("--url", default="http://127.0.0.1:18949")
    parser.add_argument("--model", default="qwen4-nvfp4")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--workload", choices=("notes", "source"), default="notes")
    parser.add_argument("--server-prefill", action="store_true",
                        help="Measure server prefill from vLLM counters on an isolated server")
    args = parser.parse_args()
    if args.runs < 1 or args.output_tokens < 2 or min(args.sizes) < 1:
        parser.error("Use at least one run, two output tokens, and positive prompt lengths")

    client = Client(args.url, args.model)
    content, suffix = corpus(client, args.workload)
    client.generate(client.encode("Write a short field guide to forest trails.\n\n"), 32)
    for size in args.sizes:
        runs = [
            client.measure(
                build_prompt(client, args.workload, size, trial, content, suffix),
                args.output_tokens,
                args.server_prefill,
            )
            for trial in range(args.runs)
        ]
        print(json.dumps({
            "workload": args.workload,
            "prompt_tokens": size,
            "runs": runs,
            "median_ttft_s": statistics.median(run["ttft_s"] for run in runs),
            "median_decode_tokens_s": statistics.median(run["decode_tokens_s"] for run in runs),
        }), flush=True)


if __name__ == "__main__":
    main()
