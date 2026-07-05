#!/usr/bin/env bash
# setup_edge.sh - Automated deployment script for Edge Node
# Usage: bash scripts/setup_edge.sh

set -euo pipefail

echo "============================================"
echo "  AdaDef Edge Node Setup"
echo "============================================"

# 1. System update
echo "[1/6] Updating system packages..."
sudo apt-get update && sudo apt-get upgrade -y

# 2. Install NVIDIA drivers and CUDA
echo "[2/6] Installing NVIDIA drivers and CUDA 12.2..."
if ! command -v nvidia-smi &> /dev/null; then
    sudo apt-get install -y nvidia-driver-535
    wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    rm cuda-keyring_1.1-1_all.deb
    sudo apt-get update
    sudo apt-get -y install cuda-toolkit-12-2
else
    echo "  NVIDIA driver found: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
fi

# 3. Setup Python environment
echo "[3/6] Setting up Python environment..."
sudo apt-get install -y python3.10 python3.10-venv python3-pip
python3.10 -m venv ~/adadef-edge-venv
source ~/adadef-edge-venv/bin/activate
pip install --upgrade pip

# 4. Install PyTorch
echo "[4/6] Installing PyTorch..."
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

# 5. Install project dependencies
echo "[5/6] Installing project dependencies..."
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pip install -r "${PROJECT_ROOT}/requirements.txt"

# 6. Configure LoRA and download model
echo "[6/6] Configuring LoRA adapter..."
python3 -c "
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

base = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=4)
config = LoraConfig(r=16, lora_alpha=32, target_modules=['query', 'value', 'key', 'dense'],
                    lora_dropout=0.1, bias='none', task_type=TaskType.SEQ_CLS)
model = get_peft_model(base, config)
model.save_pretrained('checkpoints/aalora-initial')
AutoTokenizer.from_pretrained('bert-base-uncased').save_pretrained('checkpoints/aalora-initial')
print('LoRA model saved to checkpoints/aalora-initial')
"

echo ""
echo "============================================"
echo "  Edge Node Setup Complete!"
echo "  GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "  To start inference: python -m src.models.multi_exit_model"
echo "============================================"
