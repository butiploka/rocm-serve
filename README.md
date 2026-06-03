# ROCm Serve

Production-ready LLM inference server optimized for AMD GPUs with ROCm.

Drop-in replacement for vLLM/llama.cpp workflows — purpose-built for MI300X, MI250X, and RX 7900 series.

---

## Why

Most LLM serving stacks assume NVIDIA. ROCm Serve is built AMD-first:

- **Auto-detects ROCm version** and selects compatible PyTorch wheel
- **Native FP16/BF16 on MI300X** with automatic dtype selection
- **Multi-GPU tensor parallelism** via RCCL (ROCm's NCCL equivalent)
- **Memory-efficient serving** — KV cache management tuned for AMD VRAM topology
- **One-command setup** — ROCm install + dependencies in a single script

---

## Quick Start

```bash
# Install ROCm + dependencies
chmod +x scripts/setup.sh
./scripts/setup.sh

# Serve a model
python serve.py --model meta-llama/Llama-3-8B --port 8000

# Multi-GPU
python serve.py --model meta-llama/Llama-3-70B --gpus 2 --port 8000

# With quantization
python serve.py --model meta-llama/Llama-3-8B --quant int8 --port 8000
```

---

## API

OpenAI-compatible API:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3-8b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 256
  }'
```

---

## Supported Hardware

| GPU | Status | Notes |
|-----|--------|-------|
| MI300X | ✅ Full | Best perf, all dtypes |
| MI250X | ✅ Full | Multi-GPU recommended |
| MI210 | ✅ Tested | Single GPU workloads |
| RX 7900 XTX | ✅ Tested | Consumer GPU, FP16 |
| RX 7800 XT | ⚠️ Experimental | Limited VRAM |

---

## Supported Models

Any HuggingFace model compatible with `transformers`:
- Llama 3 / 3.1 (8B, 70B)
- Mistral 7B / Mixtral 8x7B
- Qwen 2.5
- DeepSeek V2/V3
- Phi-3
- Gemma 2

---

## Architecture

```
rocm-serve/
├── serve.py              # Main server (FastAPI + uvicorn)
├── rocm_detect.py        # ROCm version + GPU detection
├── model_loader.py       # Model loading with ROCm optimization
├── kv_cache.py           # AMD-optimized KV cache manager
├── scheduler.py          # Request batching + scheduling
├── metrics.py            # Prometheus metrics endpoint
├── scripts/
│   ├── setup.sh          # One-command ROCm + deps install
│   ├── benchmark.py      # Throughput/latency benchmarks
│   └── health_check.py   # GPU health + memory monitoring
└── configs/
    ├── mi300x.yaml       # Optimized settings for MI300X
    ├── mi250x.yaml       # Optimized settings for MI250X
    └── rx7900.yaml       # Consumer GPU settings
```

---

## Benchmarks

Measured on AMD Developer Cloud:

| Model | GPU | Tokens/sec | Latency (p50) |
|-------|-----|-----------|----------------|
| Llama 3 8B FP16 | MI300X | TBD | TBD |
| Llama 3 8B INT8 | MI300X | TBD | TBD |
| Llama 3 70B FP16 | 2x MI250X | TBD | TBD |

*Benchmarks will be populated after AMD Developer Cloud access.*

---

## Requirements

- Ubuntu 22.04 / 24.04
- ROCm 6.0+
- Python 3.10+
- 16GB+ VRAM (single GPU), 48GB+ for 70B models

---

## License

MIT
