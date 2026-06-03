#!/usr/bin/env python3
"""Request batching and scheduling for ROCm Serve."""

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class PendingRequest:
    prompt: str
    max_tokens: int
    temperature: float
    top_p: float
    created_at: float = field(default_factory=time.time)
    future: asyncio.Future = field(default_factory=lambda: asyncio.get_event_loop().create_future())


class RequestScheduler:
    """Batching scheduler for efficient GPU utilization.

    Collects incoming requests and batches them for parallel generation
    when the GPU has spare capacity.
    """

    def __init__(self, max_batch_size: int = 8, max_wait_ms: int = 50):
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.queue: deque[PendingRequest] = deque()
        self.processing = False

    async def submit(self, prompt: str, max_tokens: int, temperature: float, top_p: float):
        """Submit a request and wait for the result."""
        req = PendingRequest(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        self.queue.append(req)

        # Trigger batch processing if not already running
        if not self.processing:
            asyncio.create_task(self._process_batch())

        return await req.future

    async def _process_batch(self):
        """Process queued requests in batches."""
        self.processing = True

        while self.queue:
            # Collect batch
            batch = []
            while self.queue and len(batch) < self.max_batch_size:
                batch.append(self.queue.popleft())

            if not batch:
                break

            # Wait a tiny bit for more requests to accumulate
            if len(batch) < self.max_batch_size and self.queue:
                await asyncio.sleep(self.max_wait_ms / 1000)
                while self.queue and len(batch) < self.max_batch_size:
                    batch.append(self.queue.popleft())

            # Process batch (placeholder — actual batched inference happens here)
            # In production, this would call model.generate with padded batch
            for req in batch:
                try:
                    # Placeholder: each request processed individually for now
                    # Real implementation would batch the forward passes
                    req.future.set_result(None)
                except Exception as e:
                    req.future.set_exception(e)

        self.processing = False

    def stats(self) -> dict:
        return {
            "queue_depth": len(self.queue),
            "max_batch_size": self.max_batch_size,
            "max_wait_ms": self.max_wait_ms,
            "processing": self.processing,
        }
