#!/usr/bin/env python3
"""ROCm and AMD GPU auto-detection."""

import os
import subprocess
import re


def detect_rocm() -> dict:
    """Detect ROCm version, GPU model, VRAM, and compute capability."""
    info = {
        "version": "unknown",
        "gpu_name": "unknown",
        "vram_gb": 0,
        "compute_capability": "unknown",
        "rocm_path": os.environ.get("ROCM_PATH", "/opt/rocm"),
        "hip_version": "unknown",
    }

    # Detect ROCm version
    version_file = os.path.join(info["rocm_path"], ".info", "version")
    if os.path.exists(version_file):
        with open(version_file) as f:
            info["version"] = f.read().strip()
    else:
        try:
            result = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=10)
            match = re.search(r"HSA Runtime.*?(\d+\.\d+\.\d+)", result.stdout)
            if match:
                info["version"] = match.group(1)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    # Detect GPU via rocm-smi
    try:
        result = subprocess.run(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            import json
            data = json.loads(result.stdout)
            for card_id, card_data in data.items():
                if "Card" in card_id:
                    info["gpu_name"] = card_data.get("Card series", card_data.get("Card Series", "unknown"))
                    vram_total = card_data.get("VRAM Total Memory (B)", 0)
                    if isinstance(vram_total, str):
                        vram_total = int(vram_total)
                    info["vram_gb"] = round(vram_total / (1024**3), 1)
                    break
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        pass

    # Fallback: detect via torch
    if info["gpu_name"] == "unknown":
        try:
            import torch
            if torch.cuda.is_available():
                info["gpu_name"] = torch.cuda.get_device_name(0)
                info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_mem / (1024**3), 1)
        except Exception:
            pass

    # HIP version
    try:
        result = subprocess.run(["hipconfig", "--version"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            info["hip_version"] = result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return info


if __name__ == "__main__":
    import json
    info = detect_rocm()
    print(json.dumps(info, indent=2))
