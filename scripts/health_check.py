#!/usr/bin/env python3
"""ROCm Serve — GPU health and memory monitoring."""

import json
import subprocess
import sys


def check_rocm_smi():
    """Get GPU status via rocm-smi."""
    try:
        result = subprocess.run(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--showtemp", "--showpower", "--json"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception) as e:
        print(f"[WARN] rocm-smi failed: {e}")
    return None


def check_pytorch():
    """Verify PyTorch can access GPU."""
    try:
        import torch
        info = {
            "pytorch_version": torch.__version__,
            "hip_available": torch.cuda.is_available(),
            "hip_version": torch.version.hip if hasattr(torch.version, "hip") else "N/A",
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
        if info["gpu_count"] > 0:
            info["gpus"] = []
            for i in range(info["gpu_count"]):
                props = torch.cuda.get_device_properties(i)
                mem_allocated = torch.cuda.memory_allocated(i) / 1024**3
                mem_reserved = torch.cuda.memory_reserved(i) / 1024**3
                info["gpus"].append({
                    "id": i,
                    "name": torch.cuda.get_device_name(i),
                    "vram_total_gb": round(props.total_mem / 1024**3, 1),
                    "vram_used_gb": round(mem_allocated, 1),
                    "vram_reserved_gb": round(mem_reserved, 1),
                    "compute_capability": f"{props.major}.{props.minor}",
                })
        return info
    except ImportError:
        return {"error": "PyTorch not installed"}


def check_server(url: str = "http://localhost:8000"):
    """Check ROCm Serve server health."""
    try:
        import requests
        resp = requests.get(f"{url}/health", timeout=5)
        resp2 = requests.get(f"{url}/metrics", timeout=5)
        return {
            "health": resp.json(),
            "metrics": resp2.json(),
        }
    except Exception as e:
        return {"error": str(e)}


def main():
    print("=" * 50)
    print("  ROCm Serve — Health Check")
    print("=" * 50)

    # GPU info via rocm-smi
    print("
[GPU Status]")
    smi = check_rocm_smi()
    if smi:
        print(json.dumps(smi, indent=2))
    else:
        print("  rocm-smi not available")

    # PyTorch GPU access
    print("
[PyTorch]")
    torch_info = check_pytorch()
    print(json.dumps(torch_info, indent=2))

    # Server check
    print("
[Server]")
    server_info = check_server()
    print(json.dumps(server_info, indent=2))

    # Summary
    print("
" + "=" * 50)
    all_ok = True
    if not smi:
        print("⚠️  rocm-smi not available")
        all_ok = False
    if torch_info.get("gpu_count", 0) == 0:
        print("⚠️  No GPU detected by PyTorch")
        all_ok = False
    if "error" in server_info:
        print(f"⚠️  Server not running: {server_info['error']}")
    else:
        print("✅ Server is healthy")

    if all_ok:
        print("✅ All systems operational")
    print("=" * 50)


if __name__ == "__main__":
    main()
