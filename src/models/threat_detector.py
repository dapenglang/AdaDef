"""
Lightweight threat detection modules.
"""

import numpy as np
from typing import List, Dict

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ShallowFeatureExtractor:
    """Extract features from early layers of transformer."""

    def __init__(self, layer_idx: int = 4):
        self.layer_idx = layer_idx

    def extract(self, hidden_states: List[np.ndarray]) -> np.ndarray:
        """Extract hidden state from specified layer."""
        if self.layer_idx < len(hidden_states):
            return hidden_states[self.layer_idx]
        return hidden_states[-1]


class ThreatClassifier:
    """Simple threat / normal classifier."""

    def __init__(self, input_dim: int = 768, hidden_dim: int = 128):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.weights1 = None
        self.weights2 = None
        self._init_weights()

    def _init_weights(self):
        np.random.seed(42)
        self.weights1 = np.random.randn(self.input_dim, self.hidden_dim) * 0.01
        self.weights2 = np.random.randn(self.hidden_dim, 1) * 0.01

    def forward(self, x: np.ndarray) -> float:
        """Forward pass returning threat probability."""
        h = np.maximum(0, np.dot(x, self.weights1))  # ReLU
        logit = np.dot(h, self.weights2)
        prob = 1.0 / (1.0 + np.exp(-logit[0]))
        return float(prob)

    def predict(self, x: np.ndarray) -> int:
        """Binary prediction: 0=normal, 1=threat."""
        prob = self.forward(x)
        return 1 if prob > 0.5 else 0
