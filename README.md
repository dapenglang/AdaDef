# AdaDef: Cloud-Edge Collaborative Adaptive Defense

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-green.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1.0-red.svg)](https://pytorch.org/)

Implementation of the AdaDef framework for cloud-edge collaborative adaptive defense against adversarial NLP attacks.

**Repository:** https://github.com/dapenglang/AdaDef

---

## Architecture Overview

AdaDef is a four-component cloud-edge defense framework:

| Component | Abbreviation | Role |
|-----------|-------------|------|
| C1 | **AA-LoRA** | Adversarial-Aware LoRA with federated Krum aggregation |
| C2 | **SDA-HI** | Security-Driven Adaptive Hierarchical Inference with multi-exit |
| C3 | **CECDS** | Cloud-Edge Collaborative Defense Scheduling via Stackelberg game |
| C4 | **TOMA** | Threat-Aware Online Model Adaptation via MAML + replay buffer |

---

## Project Structure

```
cecda-defense/
├── src/
│   ├── models/
│   │   ├── aalora.py              # C1: AA-LoRA (LoRA + PGD + Krum + Federated)
│   │   ├── multi_exit_model.py    # C2: SDA-HI (multi-exit + threat routing)
│   │   ├── cecds.py               # C3: CECDS (Stackelberg game scheduling)
│   │   ├── toma.py                # C4: TOMA (MAML + experience replay)
│   │   └── threat_detector.py      # OCSVM + sliding window detection
│   ├── attacks/
│   │   ├── textfooler.py          # TextFooler attack
│   │   ├── bert_attack.py         # BERT-Attack
│   │   ├── gcg_attack.py          # GCG (Greedy Coordinate Gradient)
│   │   └── pgd.py                 # PGD embedding-space attack
│   ├── training/
│   │   └── federated_trainer.py   # Federated training coordinator with Krum
│   ├── scheduling/
│   │   └── resource_monitor.py    # Resource monitoring + load balancing
│   ├── utils/
│   │   └── metrics.py             # Evaluation metrics
│   └── simulation_core.py         # Simulation engine
├── configs/
│   ├── system.yaml                # Global system configuration
│   └── devices/
│       ├── cloud_server.yaml      # NVIDIA A100 cloud server
│       ├── edge_node.yaml         # RTX 4090 edge node
│       ├── jetson_orin.yaml       # Jetson AGX Orin
│       ├── raspberry_pi4.yaml     # Raspberry Pi 4B
│       └── topology.yaml          # Network topology
├── scripts/
│   ├── setup_cloud.sh             # Cloud server deployment
│   ├── setup_edge.sh              # Edge node deployment
│   ├── setup_jetson.sh            # Jetson deployment
│   ├── setup_raspberry.sh         # Raspberry Pi deployment
│   ├── download_data.sh           # HuggingFace dataset download
│   ├── evaluate.py                # Unified evaluation script
│   └── export_onnx.py             # BERT+LoRA -> ONNX export
├── docker/
│   ├── Dockerfile.cloud           # Cloud server container
│   ├── Dockerfile.edge            # Edge node container
│   └── docker-compose.yaml        # Multi-container orchestration
├── requirements.txt
└── README.md
```

---

## Algorithm Implementation Details

### C1: AA-LoRA (Adversarial-Aware LoRA)

**LoRA Low-Rank Decomposition:**
```
Delta_W = B @ A,  B in R^{d_out x r}, A in R^{r x d_in}
```

**Triple Joint Loss:**
```
L_AA = l_task + lambda_adv * l_adv + lambda_reg * ||theta_L||^2
```

**Krum Aggregation:**
```
i* = argmin_i sum_j ||theta_L^(i) - theta_L^(j)||^2
```

### C2: SDA-HI (Security-Driven Adaptive Hierarchical Inference)

**Threat Confidence:**
```
tau(x) = sigma(W_tau * Pool(h^{k0}(x)) + b_tau)
```

**Multi-Exit Training Loss:**
```
L_SDA = sum_k w_k * l(f^{(k)}(x), y) + gamma * l_safety(tau, k*)
       + T^2 * KL(softmax(z^{(K)}/T) || softmax(z^{(k)}/T))
```

### C3: CECDS (Stackelberg Game Scheduling)

**Leader (Cloud) Utility:**
```
U_cloud(alpha, beta) = sum_i alpha_i * log(1 + C_i * beta_i) - eta * B + omega * alpha * beta
```

**Follower (Edge) Best Response:**
```
beta_i* = argmax [log(1 + C_i * beta_i) - c_i * beta_i^2 + omega * alpha_i * beta_i]
```

**Bandwidth Constraint:**
```
min T_total  s.t.  sum(bandwidth_i) <= B_max
```

### C4: TOMA (Threat-Aware Online Model Adaptation)

**MAML Inner/Outer Loop:**
```
theta'_i = theta - alpha * grad_theta l(f_theta, D_tr)
theta <- theta - beta * sum_i grad_theta l(f_{theta'_i}, D_val)
```

**TOMA Loss:**
```
L_TOMA = L_adv + lambda_replay * L_task(theta; M_sample) + lambda_reg * ||theta - theta_meta||^2
```

---

## Device Configuration

### Cloud Server (NVIDIA A100 x4)
- 4x NVIDIA A100 80GB GPUs
- 56-core Intel Xeon Gold 6348
- 512GB DDR4 RAM
- 8TB NVMe SSD
- Roles: federated aggregation, full inference, global OCSVM

### Edge Node (NVIDIA RTX 4090)
- 1x NVIDIA RTX 4090 24GB
- 24-core Intel Core i9-13900K
- 64GB DDR5 RAM
- Roles: local LoRA inference, early-exit, federated training

### Jetson AGX Orin (Field Deployment)
- NVIDIA Orin GPU (2048 CUDA cores, 64 Tensor cores)
- 32GB LPDDR5, 15-60W power modes
- INT8 quantized inference via TensorRT
- Roles: quantized LoRA, threat estimation

### Raspberry Pi 4B (IoT Endpoint)
- ARM Cortex-A72 quad-core 1.8GHz
- 8GB LPDDR4 RAM
- ONNX Runtime INT8 inference only
- Roles: input collection, lightweight inference, sample forwarding

---

## Deployment Guide

### Quick Start (Single Machine)

```bash
# Clone repository
git clone https://github.com/dapenglang/AdaDef.git
cd AdaDef

# Create virtual environment
python3 -m venv venv && source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download datasets
bash scripts/download_data.sh

# Run evaluation
python scripts/evaluate.py --all
```

### Cloud Server Deployment

```bash
bash scripts/setup_cloud.sh
```

Installs CUDA 12.2, PyTorch 2.1, downloads BERT weights, and prepares the federated aggregation server.

### Edge Node Deployment

```bash
bash scripts/setup_edge.sh
```

Configures LoRA adapters with r=16, alpha=32 on RTX 4090 with early-exit inference.

### Jetson AGX Orin Deployment

```bash
bash scripts/setup_jetson.sh
```

Installs JetPack 6, TensorRT, and deploys INT8 quantized model.

### Raspberry Pi Deployment

```bash
bash scripts/setup_raspberry.sh
```

Installs ONNX Runtime ARM build and downloads pre-quantized ONNX model.

### Docker Deployment

```bash
# Build and start all containers
cd docker
docker compose up --build

# Stop all containers
docker compose down
```

This starts:
- 1 cloud server (port 5000)
- 3 edge nodes (ports 5001-5003)
- 1 Prometheus monitor (port 9090)

---

## Datasets

| Dataset | Classes | Max Length | Task |
|---------|---------|------------|------|
| AG News | 4 | 128 | News classification |
| IMDB | 2 | 512 | Sentiment analysis |
| SST-2 | 2 | 64 | Sentiment classification |
| QNLI | 2 | 128 | Question answering NLI |

---

## Attacks Implemented

| Attack | Type | Description |
|--------|------|-------------|
| **PGD** | Embedding-space | Projected Gradient Descent in continuous embedding space |
| **TextFooler** | Word-level | Counter-fitted synonym replacement |
| **BERT-Attack** | Word-level | BERT-MLM guided token replacement |
| **GCG** | Suffix-level | Greedy Coordinate Gradient suffix optimization |

---

## Requirements

```
torch>=2.1.0
transformers>=4.36.0
peft>=0.7.0
scikit-learn>=1.3.0
numpy>=1.24.0
pyyaml>=6.0
datasets>=2.14.0
onnx>=1.14.0
onnxruntime>=1.16.0
```

---

## License

MIT License - see [LICENSE](LICENSE) for details.
