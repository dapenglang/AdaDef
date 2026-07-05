#!/usr/bin/env bash
# download_data.sh - Download datasets using Hugging Face datasets
# Usage: bash scripts/download_data.sh

set -euo pipefail

echo "============================================"
echo "  AdaDef Dataset Download"
echo "============================================"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data"
mkdir -p "${DATA_DIR}"

# Install datasets library if not present
pip install datasets tqdm 2>/dev/null || pip3 install datasets tqdm 2>/dev/null

# Download AG News
echo "[1/4] Downloading AG News..."
python3 -c "
from datasets import load_dataset
ds = load_dataset('ag_news')
ds.save_to_disk('${DATA_DIR}/ag_news')
print(f'  AG News: train={len(ds[\"train\"])}, test={len(ds[\"test\"])}')
"

# Download IMDB
echo "[2/4] Downloading IMDB..."
python3 -c "
from datasets import load_dataset
ds = load_dataset('imdb')
ds.save_to_disk('${DATA_DIR}/imdb')
print(f'  IMDB: train={len(ds[\"train\"])}, test={len(ds[\"test\"])}')
"

# Download SST-2
echo "[3/4] Downloading SST-2 (GLUE)..."
python3 -c "
from datasets import load_dataset
ds = load_dataset('glue', 'sst2')
ds.save_to_disk('${DATA_DIR}/sst2')
print(f'  SST-2: train={len(ds[\"train\"])}, validation={len(ds[\"validation\"])}')
"

# Download QNLI
echo "[4/4] Downloading QNLI (GLUE)..."
python3 -c "
from datasets import load_dataset
ds = load_dataset('glue', 'qnli')
ds.save_to_disk('${DATA_DIR}/qnli')
print(f'  QNLI: train={len(ds[\"train\"])}, validation={len(ds[\"validation\"])}')
"

echo ""
echo "============================================"
echo "  All datasets downloaded to ${DATA_DIR}/"
echo "============================================"
