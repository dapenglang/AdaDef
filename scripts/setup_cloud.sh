#!/usr/bin/env bash
# setup_cloud.sh - Automated deployment script for Cloud Server
# Usage: bash scripts/setup_cloud.sh

set -euo pipefail

echo "============================================"
echo "  AdaDef Cloud Server Setup"
echo "============================================"

# 1. System update
echo "[1/7] Updating system packages..."
sudo apt-get update && sudo apt-get upgrade -y

# 2. Install CUDA 12.2
echo "[2/7] Installing CUDA 12.2..."
if ! command -v nvcc &> /dev/null; then
    wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    rm cuda-keyring_1.1-1_all.deb
    sudo apt-get update
    sudo apt-get -y install cuda-toolkit-12-2
    echo 'export PATH=/usr/local/cuda-12.2/bin:$PATH' >> ~/.bashrc
    echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
    source ~/.bashrc
else
    echo "  CUDA already installed: $(nvcc --version | tail -1)"
fi

# 3. Install Python 3.10 and dependencies
echo "[3/7] Setting up Python environment..."
sudo apt-get install -y python3.10 python3.10-venv python3-pip

python3.10 -m venv ~/adadef-venv
source ~/adadef-venv/bin/activate

pip install --upgrade pip setuptools wheel

# 4. Install PyTorch 2.1 with CUDA 12
echo "[4/7] Installing PyTorch..."
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

# 5. Install project dependencies
echo "[5/7] Installing project dependencies..."
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pip install -r "${PROJECT_ROOT}/requirements.txt"

# 6. Download model weights
echo "[6/7] Downloading BERT model weights..."
python3 -c "
from transformers import AutoModelForSequenceClassification, AutoTokenizer
model_name = 'bert-base-uncased'
AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=4).save_pretrained('checkpoints/bert-base-uncased')
AutoTokenizer.from_pretrained(model_name).save_pretrained('checkpoints/bert-base-uncased')
print('Model saved to checkpoints/bert-base-uncased')
"

# 7. Start federated aggregation server
echo "[7/7] Starting aggregation server..."
echo "  To start the server, run:"
echo "  cd ${PROJECT_ROOT} && python -m src.training.federated_trainer"

echo ""
echo "============================================"
echo "  Cloud Server Setup Complete!"
echo "  CUDA: $(nvcc --version 2>/dev/null | tail -1 || echo 'N/A')"
echo "  PyTorch: $(python3 -c 'import torch; print(torch.__version__)')"
echo "  GPU: $(python3 -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No GPU\")')"
echo "============================================"
