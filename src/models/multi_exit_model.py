"""
Multi-Exit Model with Auxiliary Classifiers for SDA-HI.
"""

import numpy as np
from typing import List, Dict

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class MultiExitModel:
    """
    BERT-based model with intermediate exit layers.
    Each exit produces a classification prediction.
    """

    def __init__(self,
                 base_model_name: str = "bert-base-uncased",
                 num_labels: int = 2,
                 exit_layers: List[int] = None,
                 exit_hidden_dim: int = 128):

        self.base_model_name = base_model_name
        self.num_labels = num_labels
        self.exit_layers = exit_layers or [2, 4, 6, 8, 10, 12]
        self.exit_hidden_dim = exit_hidden_dim
        self.num_exits = len(self.exit_layers)

        # Threat estimator: lightweight MLP on shallow features
        self.threat_estimator = None

    def build_threat_estimator(self, input_dim: int = 768):
        """Build 2-layer MLP for threat confidence estimation."""
        if TORCH_AVAILABLE:
            self.threat_estimator = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )

    def estimate_threat(self, hidden_states: np.ndarray) -> float:
        """
        Estimate threat confidence from shallow layer features.

        tau(x) = sigmoid(W_tau * Pool(h^(k0)(x)) + b_tau)
        """
        # Pool hidden states
        pooled = np.mean(hidden_states, axis=0)
        # Simplified: random projection to scalar
        threat_score = float(1.0 / (1.0 + np.exp(-np.dot(pooled[:64], np.random.randn(64)))))
        return np.clip(threat_score, 0, 1)

    def select_exit(self,
                    threat_score: float,
                    predictions: Dict[int, np.ndarray],
                    confidences: Dict[int, float],
                    tau_high: float = 0.7,
                    tau_low: float = 0.3) -> int:
        """
        Security-driven dynamic exit selection.

        Strategy:
        - High threat (tau >= tau_high): use deepest safe exit
        - Medium threat: optimize utility - lambda * latency
        - Low threat: use fastest exit
        """
        exit_depths = sorted(predictions.keys())

        if threat_score >= tau_high:
            # High threat: prioritize accuracy, use deep exit
            k_star = exit_depths[-1]
        elif threat_score <= tau_low:
            # Low threat: prioritize speed, use shallow exit
            k_star = exit_depths[0]
        else:
            # Medium threat: balance accuracy and latency
            best_score = -np.inf
            k_star = exit_depths[-1]
            for k in exit_depths:
                utility = confidences.get(k, 0.5)
                latency_cost = k / max(exit_depths)
                score = utility - 0.3 * latency_cost
                if score > best_score:
                    best_score = score
                    k_star = k

        return k_star
