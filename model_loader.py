#!/usr/bin/env python3
"""Model loading optimized for AMD ROCm GPUs."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
    "int4": "auto",
}


def load_model(model_id: str, quant: str = "fp16", gpus: int = 1, max_model_len: int = 4096):
    """Load a HuggingFace model optimized for ROCm.

    Args:
        model_id: HuggingFace model ID or local path
        quant: Quantization mode (fp16, bf16, int8, int4)
        gpus: Number of GPUs for tensor parallelism
        max_model_len: Maximum sequence length

    Returns:
        (model, tokenizer) tuple
    """
    dtype = DTYPE_MAP.get(quant, torch.float16)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Model loading kwargs
    load_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": dtype if dtype != "auto" else torch.float16,
        "device_map": "auto" if gpus == 1 else "balanced",
    }

    # INT8 quantization via bitsandbytes (ROCm-compatible)
    if quant == "int8":
        try:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        except ImportError:
            print("[WARN] bitsandbytes not available, falling back to FP16")
            load_kwargs["torch_dtype"] = torch.float16

    # INT4 quantization
    if quant == "int4":
        try:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        except ImportError:
            print("[WARN] bitsandbytes not available, falling back to FP16")
            load_kwargs["torch_dtype"] = torch.float16

    # Multi-GPU: use device_map="auto" for tensor parallelism
    if gpus > 1:
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()

    # Enable ROCm-optimized attention if available
    if hasattr(model.config, "use_flash_attention_2"):
        model.config.use_flash_attention_2 = True

    print(f"[Model] Loaded {model_id} | dtype={load_kwargs['torch_dtype']} | GPUs={gpus}")
    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7, top_p: float = 0.9):
    """Generate text from prompt.

    Returns:
        (output_text, (prompt_tokens, completion_tokens))
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=max(temperature, 0.01),
            top_p=top_p,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_tokens = outputs[0][prompt_len:]
    output_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return output_text, (prompt_len, len(new_tokens))
