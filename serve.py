#!/usr/bin/env python3
"""ROCm Serve — Production LLM inference server for AMD GPUs."""

import argparse
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rocm_detect import detect_rocm
from model_loader import load_model, generate
from scheduler import RequestScheduler
from metrics import MetricsCollector


# ── Request / Response models ──────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = False

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[dict]
    usage: dict


# ── Global state ───────────────────────────────────────────────────────────

model = None
tokenizer = None
scheduler = None
metrics = None
model_name = ""
rocm_info = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    global model, tokenizer, scheduler, metrics, model_name, rocm_info
    rocm_info = detect_rocm()
    print(f"[ROCm Serve] ROCm {rocm_info['version']} | GPU: {rocm_info['gpu_name']} | VRAM: {rocm_info['vram_gb']}GB")
    scheduler = RequestScheduler()
    metrics = MetricsCollector()
    yield
    print("[ROCm Serve] Shutting down...")


app = FastAPI(title="ROCm Serve", version="0.1.0", lifespan=lifespan)


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "rocm_version": rocm_info.get("version", "unknown"),
        "gpu": rocm_info.get("gpu_name", "unknown"),
        "model_loaded": model is not None,
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": model_name or "none", "object": "model", "owned_by": "rocm-serve"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    global model, tokenizer, model_name

    if model is None:
        raise HTTPException(status_code=503, detail="No model loaded. Start with --model flag.")

    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    # Format prompt
    prompt = ""
    for msg in request.messages:
        prompt += f"<|{msg.role}|>\n{msg.content}\n"
    prompt += "<|assistant|>\n"

    if request.stream:
        return StreamingResponse(
            stream_generate(request_id, created, prompt, request),
            media_type="text/event-stream",
        )

    # Non-streaming
    t0 = time.time()
    output_text, tokens_used = await asyncio.get_event_loop().run_in_executor(
        None,
        lambda: generate(
            model, tokenizer, prompt,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        ),
    )
    latency = time.time() - t0

    metrics.record_request(latency, tokens_used)

    return ChatCompletionResponse(
        id=request_id,
        created=created,
        model=model_name,
        choices=[{"index": 0, "message": {"role": "assistant", "content": output_text}, "finish_reason": "stop"}],
        usage={"prompt_tokens": tokens_used[0], "completion_tokens": tokens_used[1], "total_tokens": sum(tokens_used)},
    )


async def stream_generate(request_id, created, prompt, request):
    """SSE streaming generator."""
    yield f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"

    # Simple word-level streaming (real impl would use TextIteratorStreamer)
    output_text, _ = await asyncio.get_event_loop().run_in_executor(
        None,
        lambda: generate(
            model, tokenizer, prompt,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        ),
    )

    for word in output_text.split():
        chunk = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}]}
        yield f"data: {json.dumps(chunk)}\n\n"

    yield f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model_name, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}])}\n\n"
    yield "data: [DONE]\n\n"


@app.get("/metrics")
async def get_metrics():
    return metrics.get_stats()


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ROCm Serve — LLM inference on AMD GPUs")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs for tensor parallelism")
    parser.add_argument("--quant", choices=["fp16", "bf16", "int8", "int4"], default="fp16")
    parser.add_argument("--max-model-len", type=int, default=4096)
    args = parser.parse_args()

    global model, tokenizer, model_name
    model_name = args.model
    print(f"[ROCm Serve] Loading model: {args.model} ({args.quant}) on {args.gpus} GPU(s)...")
    model, tokenizer = load_model(args.model, quant=args.quant, gpus=args.gpus, max_model_len=args.max_model_len)
    print(f"[ROCm Serve] Model loaded. Serving on port {args.port}...")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
