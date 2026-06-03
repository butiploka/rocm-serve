#!/usr/bin/env python3
"""ROCm Serve — Throughput and latency benchmarks."""

import argparse
import json
import time
import statistics
import requests


def benchmark_latency(base_url: str, model: str, prompt: str, max_tokens: int, n_requests: int):
    """Benchmark single-request latency."""
    print(f"\n{'='*50}")
    print(f"  Latency Benchmark — {n_requests} requests")
    print(f"{'='*50}\n")

    latencies = []
    token_counts = []

    for i in range(n_requests):
        t0 = time.time()
        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.7,
            },
        )
        latency = time.time() - t0

        if resp.status_code == 200:
            data = resp.json()
            tokens = data["usage"]["completion_tokens"]
            latencies.append(latency)
            token_counts.append(tokens)
            print(f"  [{i+1}/{n_requests}] {latency:.2f}s — {tokens} tokens — {tokens/latency:.1f} tok/s")
        else:
            print(f"  [{i+1}/{n_requests}] ERROR {resp.status_code}: {resp.text[:100]}")

    if latencies:
        print(f"\n{'='*50}")
        print(f"  Results")
        print(f"{'='*50}")
        print(f"  Requests:    {len(latencies)}/{n_requests}")
        print(f"  Latency p50: {statistics.median(latencies)*1000:.0f} ms")
        print(f"  Latency p95: {sorted(latencies)[int(len(latencies)*0.95)]*1000:.0f} ms")
        print(f"  Throughput:  {sum(token_counts)/sum(latencies):.1f} tokens/sec")
        print(f"  Avg tokens:  {statistics.mean(token_counts):.0f} per request")
        print()

        return {
            "requests": len(latencies),
            "latency_p50_ms": round(statistics.median(latencies) * 1000),
            "latency_p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95)] * 1000),
            "throughput_tok_s": round(sum(token_counts) / sum(latencies), 1),
            "avg_tokens": round(statistics.mean(token_counts)),
        }


def benchmark_concurrent(base_url: str, model: str, prompt: str, max_tokens: int, concurrency: int):
    """Benchmark concurrent requests."""
    import concurrent.futures

    print(f"\n{'='*50}")
    print(f"  Concurrency Benchmark — {concurrency} parallel")
    print(f"{'='*50}\n")

    def send_request(_):
        t0 = time.time()
        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
            },
        )
        latency = time.time() - t0
        if resp.status_code == 200:
            return latency, resp.json()["usage"]["completion_tokens"]
        return latency, 0

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(executor.map(send_request, range(concurrency)))
    total_time = time.time() - t0

    latencies = [r[0] for r in results]
    tokens = [r[1] for r in results]

    print(f"  Total time:   {total_time:.2f}s")
    print(f"  Total tokens: {sum(tokens)}")
    print(f"  Throughput:   {sum(tokens)/total_time:.1f} tokens/sec")
    print(f"  Avg latency:  {statistics.mean(latencies)*1000:.0f} ms")
    print()


def main():
    parser = argparse.ArgumentParser(description="ROCm Serve Benchmark")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", default="default")
    parser.add_argument("--prompt", default="Explain quantum computing in simple terms.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=0, help="Concurrent requests (0=skip)")
    parser.add_argument("--output", type=str, help="Save results to JSON file")
    args = parser.parse_args()

    # Health check
    try:
        health = requests.get(f"{args.url}/health", timeout=5)
        info = health.json()
        print(f"\n[Server] ROCm {info['rocm_version']} | GPU: {info['gpu']}")
    except Exception as e:
        print(f"[ERROR] Cannot reach server at {args.url}: {e}")
        return

    results = benchmark_latency(args.url, args.model, args.prompt, args.max_tokens, args.requests)

    if args.concurrency > 0:
        benchmark_concurrent(args.url, args.model, args.prompt, args.max_tokens, args.concurrency)

    if args.output and results:
        with open(args.output, "w") as f:
            json.dump({"benchmark": results, "server": info}, f, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
