#!/usr/bin/env bash
# setup_raspberry.sh - Automated deployment script for Raspberry Pi 4
# Usage: bash scripts/setup_raspberry.sh

set -euo pipefail

echo "============================================"
echo "  AdaDef Raspberry Pi 4 Setup"
echo "============================================"

# 1. System update
echo "[1/5] Updating system packages..."
sudo apt-get update && sudo apt-get upgrade -y

# 2. Install ONNX Runtime (ARM64 optimized)
echo "[2/5] Installing ONNX Runtime..."
sudo apt-get install -y python3-pip libatlas-base-dev
pip3 install --upgrade pip
pip3 install onnxruntime

# 3. Install minimal Python dependencies
echo "[3/5] Installing minimal dependencies..."
pip3 install numpy pyyaml

# 4. Download quantized ONNX model
echo "[4/5] Downloading quantized ONNX model..."
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${PROJECT_ROOT}/checkpoints"

# If ONNX model not present, create a placeholder
if [ ! -f "${PROJECT_ROOT}/checkpoints/bert-base-uncased-quantized.onnx" ]; then
    echo "  Warning: ONNX model not found."
    echo "  Run 'python scripts/export_onnx.py --target raspberry' on a GPU machine first."
    echo "  Then copy the .onnx file to checkpoints/bert-base-uncased-quantized.onnx"
fi

# 5. Configure lightweight inference
echo "[5/5] Configuring lightweight inference..."
python3 -c "
import os, yaml

config = {
    'model_format': 'ONNX',
    'quantization': 'int8',
    'max_batch_size': 1,
    'inference_only': True,
    'max_seq_length': 64,
    'num_labels': 4,
}

os.makedirs('configs', exist_ok=True)
with open('configs/raspberry_config.yaml', 'w') as f:
    yaml.dump(config, f, default_flow_style=False)
print('Config saved to configs/raspberry_config.yaml')
"

echo ""
echo "============================================"
echo "  Raspberry Pi Setup Complete!"
echo "  CPU: $(lscpu | grep 'Model name' || echo 'BCM2711')"
echo "  RAM: $(free -h | grep Mem | awk '{print \$2}')"
echo "  To run inference: python3 -c \"import onnxruntime as ort; print(ort.get_device())\""
echo "============================================"
