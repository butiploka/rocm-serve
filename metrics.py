#!/usr/bin/env python3
"""Prometheus-compatible metrics for ROCm Serve."""

import time
from collections import deque


class MetricsCollector:
    """Collect and expose inference metrics."""

    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self.latencies: deque[float] = deque(maxlen=window_size)
        self.tokens_generated: deque[int] = deque(maxlen=window_size)
        self.total_requests = 0
        self.total_tokens = 0
        self.start_time = time.time()
        self.errors = 0

    def record_request(self, latency: float, tokens: tuple[int, int]):
        """Record a completed request."""
        self.latencies.append(latency)
        prompt_tokens, completion_tokens = tokens
        self.tokens_generated.append(completion_tokens)
        self.total_requests += 1
        self.total_tokens += completion_tokens

    def record_error(self):
        self.errors += 1

    def get_stats(self) -> dict:
        """Get current metrics summary."""
        latencies = list(self.latencies)
        tokens = list(self.tokens_generated)
        elapsed = time.time() - self.start_time

        return {
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "uptime_seconds": round(elapsed, 1),
            "requests_per_second": round(self.total_requests / max(elapsed, 1), 2),
            "tokens_per_second": round(self.total_tokens / max(elapsed, 1), 2),
            "latency_p50_ms": round(sorted(latencies)[len(latencies) // 2] * 1000, 1) if latencies else 0,
            "latency_p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95)] * 1000, 1) if latencies else 0,
            "latency_p99_ms": round(sorted(latencies)[int(len(latencies) * 0.99)] * 1000, 1) if latencies else 0,
            "errors": self.errors,
            "window_size": self.window_size,
        }

    def prometheus_format(self) -> str:
        """Export metrics in Prometheus text format."""
        stats = self.get_stats()
        lines = []
        for key, value in stats.items():
            metric_name = f"rocm_serve_{key}"
            lines.append(f"# TYPE {metric_name} gauge")
            lines.append(f"{metric_name} {value}")
        return "\n".join(lines)
