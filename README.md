# CECDA: Cloud-Edge Collaborative Defense Architecture

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Paper**: Cloud-Edge Collaborative Large Model Adaptive Defense Mechanism: Adversarial-Aware Parameter-Efficient Fine-Tuning and Hierarchical Inference
>
> Target Venue: CCF Transactions on Pervasive Computing and Interaction (CCF TPCI)

## Overview

CECDA is a comprehensive defense framework for large language models deployed across cloud-edge-end continua. It addresses four key challenges:

| Contribution | Module | Key Innovation |
|-------------|--------|----------------|
| **C1** | AA-LoRA | Adversarial-aware parameter-efficient fine-tuning with embedding-space PGD |
| **C2** | SDA-HI | Security-driven adaptive hierarchical inference with threat-aware exit selection |
| **C3** | CECDS | Stackelberg game-based cloud-edge collaborative resource scheduling |
| **C4** | TOMA | MAML-based online model adaptation with experience replay |

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/cecda-defense.git
cd cecda-defense

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Hardware Requirements

| Role | Minimum | Recommended |
|------|---------|-------------|
| Cloud Center | 1x A100 40GB | 4x A100 80GB |
| Edge Node | 1x RTX 3090 | 1x RTX 4090 |
| Terminal | Jetson Nano | Jetson AGX Orin |

## Quick Start

### 1. Configuration

Edit configuration files in `configs/`:

```bash
configs/
├── c1_aalora.yaml      # AA-LoRA training config
├── c2_sdahi.yaml       # SDA-HI inference config
├── c3_cecds.yaml       # CECDS scheduling config
├── c4_toma.yaml        # TOMA adaptation config
└── system.yaml         # Global system config
```

### 2. Data Preparation

```bash
python scripts/download_data.sh
```

Supported datasets: AG News, IMDB, GLUE (SST-2, QNLI), CNN/DailyMail.

### 3. Run Experiments

```bash
# Run all experiments
python experiments/run_all_experiments.py

# Or run individual blocks
python experiments/run_block1_main.py       # Robustness evaluation
python experiments/run_block2_ablation.py   # Ablation study
python experiments/run_block3_inference.py  # Inference efficiency
python experiments/run_block4_scheduling.py # Scheduling evaluation
python experiments/run_block5_adaptation.py # Online adaptation
python experiments/run_block6_edge_eval.py  # Edge device evaluation
python experiments/run_block7_generalization.py  # Attack generalization
```

Results (figures and tables) will be saved to `results/`.

## Project Structure

```
cecda-defense/
├── configs/              # YAML configuration files
├── src/
│   ├── models/           # Core model implementations
│   │   ├── aalora.py          # C1: AA-LoRA
│   │   ├── multi_exit_model.py # C2: Multi-exit + threat estimator
│   │   ├── cecds.py           # C3: Stackelberg scheduler
│   │   ├── toma.py            # C4: Meta-learner + replay buffer
│   │   └── threat_detector.py # Threat detection modules
│   ├── attacks/          # Attack implementations
│   ├── training/         # Training loops and federated aggregation
│   ├── scheduling/       # Resource monitoring and online scheduling
│   └── utils/            # Metrics, plotting, data utilities
├── experiments/          # Experiment scripts (7 blocks)
├── scripts/              # Setup and automation scripts
├── data/                 # Datasets (gitignored)
└── results/              # Outputs (gitignored)
```

## Key Algorithms

### C1: AA-LoRA

Adversarial training in continuous embedding space with LoRA parameter efficiency:

```
L_AA = E[l(f(x), y)] + lambda_adv * E[l(f(x_adv), y)] + lambda_reg * ||theta||^2
```

### C2: SDA-HI

Dynamic exit selection based on threat confidence:

```
k* = argmin_{k in K_safe} T(f^(k)(x))   if tau(x) >= tau_high
k* = argmax_k U(f^(k)(x)) - lambda*T(f^(k)(x))  if tau_low < tau(x) < tau_high
k* = argmin_k T(f^(k)(x))               if tau(x) <= tau_low
```

### C3: CECDS

Stackelberg game formulation for cloud-edge scheduling:

```
Leader:  alpha* = argmax U_cloud(alpha, {beta_i*(alpha_i)})
Follower: beta_i* = argmax U_i(beta_i, alpha_i)
```

### C4: TOMA

MAML-based fast adaptation with experience replay:

```
L_TOMA = L_adv(theta; D_new) + lambda_replay * L_task(theta; M_sample)
         + lambda_reg * ||theta - theta_meta||^2
```

## Citation

```bibtex
@article{cecda2025,
  title={Cloud-Edge Collaborative Large Model Adaptive Defense Mechanism:
         Adversarial-Aware Parameter-Efficient Fine-Tuning and Hierarchical Inference},
  journal={CCF Transactions on Pervasive Computing and Interaction},
  year={2025}
}
```

## License

MIT License
