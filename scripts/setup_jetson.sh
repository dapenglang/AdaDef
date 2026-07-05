#!/usr/bin/env bash
# setup_jetson.sh - Automated deployment script for NVIDIA Jetson AGX Orin
# Usage: bash scripts/setup_jetson.sh

set -euo pipefail

echo "============================================"
echo "  AdaDef Jetson AGX Orin Setup"
echo "============================================"

# 1. Check JetPack version
echo "[1/6] Checking JetPack installation..."
if command -v jtop &> /dev/null; then
    echo "  JetPack version: $(jtop | grep 'JetPack' || echo 'installed')"
else
    echo "  Installing JetPack SDK Manager components..."
    sudo apt-get update && sudo apt-get upgrade -y
fi

# 2. Install TensorRT
echo "[2/6] Setting up TensorRT..."
sudo apt-get install -y tensorrt python3-libnvinfer python3-libnvonnxparsers

# 3. Setup Python environment
echo "[3/6] Setting up Python environment..."
python3 -m venv ~/adadef-jetson-venv
source ~/adadef-jetson-venv/bin/activate
pip install --upgrade pip

# 4. Install PyTorch for JetPack 6 (ARM64 + CUDA)
echo "[4/6] Installing PyTorch (JetPack compatible)..."
# PyTorch for Jetson: use the NVIDIA wheel
pip install numpy
pip install --no-cache https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.1.0-cp310-cp310-linux_aarch64.whl

# 5. Install project dependencies
echo "[5/6] Installing project dependencies..."
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pip install -r "${PROJECT_ROOT}/requirements.txt"

# 6. Quantize and deploy model
echo "[6/6] Quantizing model to INT8..."
python3 -c "
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Load and quantize
model = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=4)
model.eval()

# Dynamic quantization
quantized = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
torch.jit.save(torch.jit.trace(quantized, torch.randint(0, 1000, (1, 128))), 'checkpoints/bert-int8-traced.pt')
print('INT8 quantized model saved to checkpoints/bert-int8-traced.pt')
"

echo ""
echo "============================================"
echo "  Jetson Setup Complete!"
echo "  To run inference: python scripts/export_onnx.py --target jetson"
echo "============================================"
