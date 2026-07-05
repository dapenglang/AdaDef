"""
Threat Detection Module

Implements lightweight threat detection components for the AdaDef framework:
- One-Class SVM (OCSVM) anomaly detection with multiple kernel support
- Sliding window statistics: D_K = max_j ||phi(z_j) - mu||^2 - R^2
- Trigger condition: D_K > theta_trigger
- Multiple kernel functions (RBF, linear, polynomial)

Reference: "AdaDef: Cloud-Edge Collaborative Adaptive Defense"
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from enum import Enum

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

__all__ = [
    "KernelType",
    "OCSVMThreatDetector",
    "SlidingWindowDetector",
    "ShallowFeatureExtractor",
    "ThreatClassifier",
    "EnsembleThreatDetector",
]


class KernelType(Enum):
    """Supported kernel types for OCSVM."""
    RBF = "rbf"
    LINEAR = "linear"
    POLY = "poly"
    SIGMOID = "sigmoid"


class OCSVMThreatDetector:
    """
    One-Class SVM based threat detector.

    Implements anomaly detection using One-Class SVM on feature representations
    from shallow transformer layers. Supports multiple kernel functions.

    Training: Fit on normal (benign) samples only
    Detection: Predict +1 (normal) or -1 (threat/outlier)

    Kernels:
      - RBF:    K(x, y) = exp(-gamma * ||x - y||^2)
      - Linear: K(x, y) = x^T y
      - Poly:   K(x, y) = (gamma * x^T y + coef0)^degree
    """

    def __init__(
        self,
        feature_dim: int = 768,
        nu: float = 0.05,
        kernel: Union[str, KernelType] = KernelType.RBF,
        gamma: Union[str, float] = "scale",
        degree: int = 3,
        coef0: float = 0.0,
    ) -> None:
        """
        Args:
            feature_dim: Input feature dimension
            nu: Upper bound on fraction of margin errors (0, 1]
            kernel: Kernel type ('rbf', 'linear', 'poly', 'sigmoid')
            gamma: Kernel coefficient ('scale', 'auto', or float)
            degree: Degree for polynomial kernel
            coef0: Independent term in kernel function
        """
        self.feature_dim = feature_dim
        self.nu = nu
        self.kernel = KernelType(kernel) if isinstance(kernel, str) else kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.clf = None
        self.is_trained = False
        self.support_vectors_: Optional[np.ndarray] = None
        self.n_support_: int = 0

    def fit(self, normal_features: np.ndarray) -> Dict[str, float]:
        """
        Train OCSVM on normal (non-threat) features.

        Args:
            normal_features: Normal samples [n_samples, feature_dim]

        Returns:
            Training metrics dictionary
        """
        from sklearn.svm import OneClassSVM

        kernel_str = self.kernel.value
        self.clf = OneClassSVM(
            kernel=kernel_str,
            nu=self.nu,
            gamma=self.gamma,
            degree=self.degree,
            coef0=self.coef0,
        )
        self.clf.fit(normal_features)
        self.is_trained = True

        # Extract support vector info
        self.support_vectors_ = self.clf.support_vectors_
        self.n_support_ = len(self.clf.support_)

        return {
            "n_samples": normal_features.shape[0],
            "n_support_vectors": self.n_support_,
            "kernel": kernel_str,
        }

    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Predict labels: 1 for normal (inlier), -1 for threat (outlier).

        Args:
            features: [n_samples, feature_dim]

        Returns:
            Predictions: array of 1/-1
        """
        if self.clf is None or not self.is_trained:
            return np.ones(features.shape[0])
        return self.clf.predict(features)

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        """
        Compute signed distance to the separating hyperplane.

        Positive values indicate normal samples, negative values indicate threats.

        Args:
            features: [n_samples, feature_dim]

        Returns:
            Signed distances [n_samples]
        """
        if self.clf is None or not self.is_trained:
            return np.ones(features.shape[0])
        return self.clf.decision_function(features)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """
        Compute threat probability (0 = safe, 1 = threat).

        Maps decision function values to probabilities via sigmoid:
          p(threat) = sigmoid(-decision_function(x))

        Args:
            features: [n_samples, feature_dim]

        Returns:
            Threat probabilities [n_samples] in [0, 1]
        """
        distances = self.decision_function(features)
        # Sigmoid mapping: large negative distance -> high threat probability
        threat_probs = 1.0 / (1.0 + np.exp(distances))
        return threat_probs

    def is_threat(self, features: np.ndarray) -> bool:
        """
        Single sample threat check.

        Args:
            features: [feature_dim] or [1, feature_dim]

        Returns:
            True if the sample is classified as a threat
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        pred = self.predict(features)
        return bool(pred[0] == -1)

    def get_model_size(self) -> Dict[str, int]:
        """
        Get model size information for deployment planning.

        Returns:
            Dictionary with model dimensions
        """
        return {
            "feature_dim": self.feature_dim,
            "n_support_vectors": self.n_support_,
            "model_size_bytes": self.n_support_ * self.feature_dim * 4 if self.support_vectors_ is not None else 0,
        }


class SlidingWindowDetector:
    """
    Sliding window based threat detector with distance statistics.

    Computes detection statistic over a window of recent feature representations:
      D_K = max_j ||phi(z_j) - mu||^2 - R^2

    Triggers when D_K > theta_trigger.

    The statistic measures how far the most recent feature representations
    deviate from the normal distribution learned by OCSVM.
    """

    def __init__(
        self,
        window_size: int = 50,
        trigger_threshold: float = 0.15,
        min_samples: int = 10,
        feature_dim: int = 768,
        ocsvm_nu: float = 0.05,
        ocsvm_kernel: str = "rbf",
    ) -> None:
        """
        Args:
            window_size: Number of recent samples to keep in window
            trigger_threshold: Threshold theta_trigger for adaptation
            min_samples: Minimum samples needed before detection is active
            feature_dim: Feature dimension for OCSVM
            ocsvm_nu: OCSVM nu parameter
            ocsvm_kernel: OCSVM kernel function
        """
        self.window_size = window_size
        self.trigger_threshold = trigger_threshold
        self.min_samples = min_samples

        self.ocsvm = OCSVMThreatDetector(
            feature_dim=feature_dim,
            nu=ocsvm_nu,
            kernel=ocsvm_kernel,
        )

        self.feature_window: List[np.ndarray] = []
        self.distance_window: List[float] = []
        self.is_trained = False

    def train(self, normal_features: np.ndarray) -> None:
        """
        Train the underlying OCSVM on normal features.

        Args:
            normal_features: Normal samples [n_samples, feature_dim]
        """
        self.ocsvm.fit(normal_features)
        self.is_trained = True

    def update(self, features: np.ndarray) -> Dict[str, float]:
        """
        Process a new sample and compute detection statistics.

        D_K = max_j ||phi(z_j) - mu||^2 - R^2

        Args:
            features: Current sample features [feature_dim]

        Returns:
            Detection statistics dictionary
        """
        # Compute distance from decision boundary
        distance = float(abs(self.ocsvm.decision_function(features.reshape(1, -1))[0]))
        is_threat = self.ocsvm.is_threat(features)

        # Update sliding window
        self.feature_window.append(features.copy())
        self.distance_window.append(distance)

        # Trim window
        if len(self.feature_window) > self.window_size:
            self.feature_window.pop(0)
            self.distance_window.pop(0)

        # Compute window statistics
        D_K = max(self.distance_window) if self.distance_window else 0.0
        mean_dist = float(np.mean(self.distance_window)) if self.distance_window else 0.0
        threat_ratio = float(np.mean([1 if self.ocsvm.is_threat(f) else 0 for f in self.feature_window[-20:]]))

        should_trigger = D_K > self.trigger_threshold and len(self.distance_window) >= self.min_samples

        return {
            "distance": distance,
            "D_K": D_K,
            "mean_distance": mean_dist,
            "threat_ratio": threat_ratio,
            "window_size": len(self.feature_window),
            "is_threat": is_threat,
            "should_trigger": should_trigger,
        }

    def should_adapt(self) -> bool:
        """
        Check if adaptation should be triggered based on current window.

        Trigger condition: D_K > theta_trigger

        Returns:
            True if adaptation is needed
        """
        if len(self.distance_window) < self.min_samples:
            return False
        D_K = max(self.distance_window)
        return D_K > self.trigger_threshold

    def reset(self) -> None:
        """Clear the sliding window."""
        self.feature_window.clear()
        self.distance_window.clear()


class ShallowFeatureExtractor:
    """
    Extracts features from early layers of a transformer model.

    Used to obtain compact feature representations for threat detection
    without running the full model forward pass.
    """

    def __init__(self, layer_idx: int = 4, pool_strategy: str = "mean") -> None:
        """
        Args:
            layer_idx: Which transformer layer to extract from (0-indexed)
            pool_strategy: Pooling strategy ('mean', 'max', 'cls', 'first')
        """
        self.layer_idx = layer_idx
        self.pool_strategy = pool_strategy

    def extract(self, hidden_states: List[np.ndarray]) -> np.ndarray:
        """
        Extract and pool features from the specified layer.

        Args:
            hidden_states: List of hidden states, one per layer
                         Each is [batch, seq_len, hidden_dim]

        Returns:
            Pooled features [batch, hidden_dim]
        """
        if self.layer_idx >= len(hidden_states):
            h = hidden_states[-1]
        else:
            h = hidden_states[self.layer_idx]

        return self._pool(h)

    def _pool(self, hidden_states: np.ndarray) -> np.ndarray:
        """
        Pool sequence dimension.

        Args:
            hidden_states: [batch, seq_len, hidden_dim] or [seq_len, hidden_dim]

        Returns:
            Pooled features [batch, hidden_dim] or [hidden_dim]
        """
        if hidden_states.ndim == 3:
            if self.pool_strategy == "mean":
                return np.mean(hidden_states, axis=1)
            elif self.pool_strategy == "max":
                return np.max(hidden_states, axis=1)
            elif self.pool_strategy == "cls":
                return hidden_states[:, 0, :]
            elif self.pool_strategy == "first":
                return hidden_states[:, 0, :]
            else:
                return np.mean(hidden_states, axis=1)
        elif hidden_states.ndim == 2:
            return np.mean(hidden_states, axis=0)
        else:
            return hidden_states


class ThreatClassifier:
    """
    Two-layer neural threat classifier.

    Simple binary classifier: 0 = normal, 1 = threat.
    Implemented with numpy for lightweight deployment on edge devices.
    """

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 128,
        dropout_rate: float = 0.1,
    ) -> None:
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            dropout_rate: Dropout probability (for regularization)
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate
        self.weights1: Optional[np.ndarray] = None
        self.bias1: Optional[np.ndarray] = None
        self.weights2: Optional[np.ndarray] = None
        self.bias2: Optional[np.ndarray] = None
        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier initialization."""
        np.random.seed(42)
        self.weights1 = np.random.randn(self.input_dim, self.hidden_dim) * np.sqrt(2.0 / self.input_dim)
        self.bias1 = np.zeros(self.hidden_dim)
        self.weights2 = np.random.randn(self.hidden_dim, 1) * np.sqrt(2.0 / self.hidden_dim)
        self.bias2 = np.zeros(1)

    def forward(self, x: np.ndarray) -> float:
        """
        Forward pass returning threat probability.

        h = ReLU(W1 @ x + b1)
        p = sigmoid(W2 @ h + b2)

        Args:
            x: Input features [input_dim]

        Returns:
            Threat probability in [0, 1]
        """
        x = x.flatten()
        h = np.maximum(0, np.dot(x, self.weights1) + self.bias1)
        logit = float(np.dot(h, self.weights2) + self.bias2)
        prob = 1.0 / (1.0 + np.exp(-logit))
        return np.clip(prob, 0.0, 1.0)

    def predict(self, x: np.ndarray) -> int:
        """
        Binary prediction: 0 = normal, 1 = threat.

        Args:
            x: Input features [input_dim]

        Returns:
            0 or 1
        """
        prob = self.forward(x)
        return 1 if prob > 0.5 else 0

    def batch_predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Batch prediction.

        Args:
            X: Input features [batch, input_dim]

        Returns:
            predictions: [batch] of 0/1
            probabilities: [batch] in [0, 1]
        """
        probs = np.array([self.forward(x) for x in X])
        preds = (probs > 0.5).astype(int)
        return preds, probs


class EnsembleThreatDetector:
    """
    Ensemble threat detector combining OCSVM and neural classifier.

    Combines predictions from multiple detectors for improved robustness:
      p_ensemble = w1 * p_ocsvm + w2 * p_classifier

    Provides a more robust threat assessment than any single detector.
    """

    def __init__(
        self,
        feature_dim: int = 768,
        ocsvm_weight: float = 0.6,
        classifier_weight: float = 0.4,
        ocsvm_nu: float = 0.05,
        ocsvm_kernel: str = "rbf",
        classifier_hidden_dim: int = 128,
        trigger_threshold: float = 0.15,
    ) -> None:
        """
        Args:
            feature_dim: Input feature dimension
            ocsvm_weight: Weight for OCSVM prediction
            classifier_weight: Weight for neural classifier prediction
            ocsvm_nu: OCSVM nu parameter
            ocsvm_kernel: OCSVM kernel function
            classifier_hidden_dim: Hidden dimension for neural classifier
            trigger_threshold: Ensemble threshold for triggering adaptation
        """
        self.feature_dim = feature_dim
        self.ocsvm_weight = ocsvm_weight
        self.classifier_weight = classifier_weight
        self.trigger_threshold = trigger_threshold

        self.ocsvm = OCSVMThreatDetector(
            feature_dim=feature_dim,
            nu=ocsvm_nu,
            kernel=ocsvm_kernel,
        )
        self.classifier = ThreatClassifier(
            input_dim=feature_dim,
            hidden_dim=classifier_hidden_dim,
        )
        self.sliding_window = SlidingWindowDetector(
            feature_dim=feature_dim,
            trigger_threshold=trigger_threshold,
        )

    def train_ocsvm(self, normal_features: np.ndarray) -> None:
        """
        Train the OCSVM component on normal features.

        Args:
            normal_features: [n_samples, feature_dim]
        """
        self.ocsvm.fit(normal_features)
        self.sliding_window.train(normal_features)

    def detect(
        self,
        features: np.ndarray,
    ) -> Dict[str, float]:
        """
        Run ensemble threat detection.

        p_ensemble = w1 * p_ocsvm + w2 * p_classifier

        Args:
            features: [feature_dim] or [1, feature_dim]

        Returns:
            Detection result dictionary
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # OCSVM prediction
        ocsvm_prob = self.ocsvm.predict_proba(features)[0]
        ocsvm_label = self.ocsvm.is_threat(features)

        # Neural classifier prediction
        cls_prob = self.classifier.forward(features[0])
        cls_label = self.classifier.predict(features[0])

        # Ensemble prediction
        ensemble_prob = self.ocsvm_weight * ocsvm_prob + self.classifier_weight * cls_prob
        ensemble_label = 1 if ensemble_prob > self.trigger_threshold else 0

        # Update sliding window
        window_stats = self.sliding_window.update(features[0])

        return {
            "ocsvm_prob": float(ocsvm_prob),
            "ocsvm_label": int(ocsvm_label),
            "classifier_prob": float(cls_prob),
            "classifier_label": cls_label,
            "ensemble_prob": float(ensemble_prob),
            "ensemble_label": int(ensemble_label),
            "D_K": window_stats["D_K"],
            "should_trigger": window_stats["should_trigger"],
        }

    def is_threat(self, features: np.ndarray) -> bool:
        """
        Quick threat check using ensemble.

        Args:
            features: [feature_dim]

        Returns:
            True if ensemble predicts threat
        """
        result = self.detect(features)
        return result["ensemble_label"] == 1
