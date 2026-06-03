#!/bin/bash
# ROCm Serve — One-command setup for AMD GPUs
set -e

echo "=========================================="
echo "  ROCm Serve — Setup Script"
echo "=========================================="

# Check if ROCm is installed
if ! command -v rocm-smi &> /dev/null; then
    echo "[INFO] ROCm not found. Installing ROCm 6.2..."
    
    # Add AMD GPU repository
    sudo apt-get update
    sudo apt-get install -y wget gnupg2
    
    wget -q -O - https://repo.radeon.com/rocm/rocm.gpg.key | sudo apt-key add -
    echo "deb [arch=amd64] https://repo.radeon.com/rocm/apt/6.2 jammy main" | sudo tee /etc/apt/sources.list.d/rocm.list
    
    sudo apt-get update
    sudo apt-get install -y rocm-hip-sdk rocm-hip-runtime rocm-dev
    
    # Add user to render and video groups
    sudo usermod -aG render,video $USER
    
    echo "[INFO] ROCm 6.2 installed. Please reboot and re-run this script."
    echo "  sudo reboot"
    exit 0
fi

echo "[OK] ROCm detected: $(rocm-smi --showproductname 2>/dev/null | head -5)"

# Check Python version
PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "[OK] Python $PYTHON_VERSION"

# Install Python dependencies
echo "[INFO] Installing Python dependencies..."
pip3 install --upgrade pip
pip3 install -r "$(dirname "$0")/../requirements.txt"

# Install ROCm-specific PyTorch if needed
if python3 -c "import torch; print(torch.version.hip)" 2>/dev/null | grep -q "None"; then
    echo "[INFO] Installing ROCm-compatible PyTorch..."
    pip3 install --force-reinstall torch --index-url https://download.pytorch.org/whl/rocm6.2
fi

# Verify GPU access
echo ""
echo "=========================================="
echo "  Verification"
echo "=========================================="
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'HIP available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
        props = torch.cuda.get_device_properties(i)
        print(f'    VRAM: {props.total_mem / 1024**3:.1f} GB')
else:
    print('[WARN] No GPU detected. Check ROCm installation.')
"

echo ""
echo "=========================================="
echo "  Setup complete!"
echo "=========================================="
echo ""
echo "Quick test:"
echo "  python3 serve.py --model meta-llama/Llama-3-8B --port 8000"
echo ""
echo "Benchmark:"
echo "  python3 scripts/benchmark.py --model meta-llama/Llama-3-8B"
echo ""
