"""
C4: Threat-Aware Online Model Adaptation (TOMA)
Meta-learning based fast adaptation with experience replay.
"""

import numpy as np
from typing import List, Dict, Optional
from collections import deque

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ThreatDetector:
    """Lightweight threat detector using One-Class SVM on shallow features."""

    def __init__(self, feature_dim: int = 768, nu: float = 0.1):
        self.feature_dim = feature_dim
        self.nu = nu
        self.clf = None

    def fit(self, normal_features: np.ndarray):
        """Train OCSVM on normal (non-threat) features."""
        from sklearn.svm import OneClassSVM
        self.clf = OneClassSVM(kernel='rbf', nu=self.nu, gamma='scale')
        self.clf.fit(normal_features)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Returns 1 for inliers (normal), -1 for outliers (threats)."""
        if self.clf is None:
            return np.ones(len(features))
        return self.clf.predict(features)

    def is_threat(self, features: np.ndarray) -> bool:
        """Single sample threat check."""
        pred = self.predict(features.reshape(1, -1))
        return pred[0] == -1


class ExperienceReplayBuffer:
    """FIFO buffer for threat memory to prevent catastrophic forgetting."""

    def __init__(self, capacity: int = 500):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, sample: Dict):
        self.buffer.append(sample)

    def sample(self, batch_size: int = 32) -> List[Dict]:
        if len(self.buffer) < batch_size:
            return list(self.buffer)
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in indices]

    def __len__(self):
        return len(self.buffer)


class TOMAMetaLearner:
    """
    MAML-based meta-learner for fast online adaptation.
    """

    def __init__(self,
                 inner_lr: float = 0.01,
                 outer_lr: float = 1e-4,
                 inner_steps: int = 5):
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.inner_steps = inner_steps
        self.meta_params = None

    def meta_train_step(self, task_batch: List[Dict]) -> float:
        """
        One step of MAML meta-training.

        theta_meta = argmin_theta sum_task L(theta - alpha * grad L_task(theta))
        """
        meta_loss = 0.0
        for task in task_batch:
            support_x = task['support_x']
            support_y = task['support_y']
            query_x = task['query_x']
            query_y = task['query_y']

            # Inner loop: fast adaptation on support set
            adapted_params = self._inner_loop(support_x, support_y)

            # Outer loop: evaluate on query set
            loss = self._compute_loss(adapted_params, query_x, query_y)
            meta_loss += loss

        # Meta-update
        # In real implementation: meta_optimizer.step()
        return meta_loss / len(task_batch)

    def _inner_loop(self, x: np.ndarray, y: np.ndarray) -> Dict:
        """Perform inner loop adaptation."""
        # Placeholder for parameter adaptation
        return {}

    def _compute_loss(self, params: Dict, x: np.ndarray, y: np.ndarray) -> float:
        """Compute loss with given parameters."""
        return 0.0

    def online_adapt(self,
                     current_params: Dict,
                     new_threat_samples: List[Dict],
                     replay_buffer: ExperienceReplayBuffer,
                     adaptation_steps: int = 5,
                     lambda_replay: float = 0.3) -> Dict:
        """
        Online adaptation when new attack pattern detected.

        L_TOMA = L_adv(theta; D_new) + lambda_replay * L_task(theta; M_sample)
                    + lambda_reg * ||theta - theta_meta||^2
        """
        adapted = current_params.copy()

        for step in range(adaptation_steps):
            # Loss on new threat samples
            loss_new = 0.0
            for sample in new_threat_samples:
                loss_new += self._compute_loss(adapted, sample['x'], sample['y'])
            loss_new /= max(len(new_threat_samples), 1)

            # Replay loss
            replay_samples = replay_buffer.sample(min(32, len(replay_buffer)))
            loss_replay = 0.0
            for sample in replay_samples:
                loss_replay += self._compute_loss(adapted, sample['x'], sample['y'])
            loss_replay /= max(len(replay_samples), 1)

            # Combined loss
            total_loss = loss_new + lambda_replay * loss_replay

            # Gradient step (placeholder)
            # In real implementation: adapted -= lr * grad(total_loss)

        return adapted


class AdaptationTrigger:
    """Trigger online adaptation based on threat detection window."""

    def __init__(self, window_size: int = 20, threshold: float = 0.3):
        self.window_size = window_size
        self.threshold = threshold
        self.threat_history = deque(maxlen=window_size)

    def update(self, is_threat: bool):
        self.threat_history.append(1 if is_threat else 0)

    def should_adapt(self) -> bool:
        if len(self.threat_history) < self.window_size:
            return False
        threat_ratio = np.mean(self.threat_history)
        return threat_ratio > self.threshold

    def reset(self):
        self.threat_history.clear()
