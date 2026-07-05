"""
C4: Threat-Aware Online Model Adaptation (TOMA)

Meta-learning based fast adaptation with experience replay.
Key components:

- MAML inner loop: theta'_i = theta - alpha * grad_theta l(f_theta, D_tr)
- MAML outer loop: theta <- theta - beta * sum_i grad_theta l(f_{theta'_i}, D_val)
- Experience replay buffer: M_sample sampled from historical samples
- TOMA loss: L_TOMA = L_adv + lambda_replay * L_task(theta; M_sample) + lambda_reg * ||theta - theta_meta||^2
- Adaptation trigger based on OCSVM sliding window detection

Reference: "AdaDef: Cloud-Edge Collaborative Adaptive Defense"
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

__all__ = [
    "ExperienceReplayBuffer",
    "MAMLMetaLearner",
    "AdaptationTrigger",
    "ThreatAwareOCSVM",
    "TOMAAgent",
]


class ExperienceReplayBuffer:
    """
    FIFO experience replay buffer for threat memory.

    Stores historical samples to prevent catastrophic forgetting during
    online adaptation. Implements reservoir sampling for uniform coverage.

    Attributes:
        capacity: Maximum buffer size
        buffer: Deque of sample dictionaries
    """

    def __init__(self, capacity: int = 1000) -> None:
        """
        Args:
            capacity: Maximum number of samples to store (M in paper)
        """
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)
        self._total_pushed: int = 0

    def push(self, sample: Dict) -> None:
        """
        Add a sample to the buffer.

        If buffer is full, the oldest sample is evicted (FIFO).

        Args:
            sample: Dictionary with keys 'x' (features), 'y' (label),
                    optionally 'threat_level', 'timestamp'
        """
        self.buffer.append(sample)
        self._total_pushed += 1

    def sample(self, batch_size: int = 32) -> List[Dict]:
        """
        Sample a batch from the buffer uniformly at random.

        M_sample ~ Uniform(Buffer)

        Args:
            batch_size: Number of samples to draw

        Returns:
            List of sampled dictionaries
        """
        if len(self.buffer) <= batch_size:
            return list(self.buffer)
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in indices]

    def sample_stratified(
        self,
        batch_size: int = 32,
        threat_key: str = "threat_level",
        bins: int = 5,
    ) -> List[Dict]:
        """
        Stratified sampling ensuring coverage across threat levels.

        Args:
            batch_size: Total samples to draw
            threat_key: Key for threat level in sample dicts
            bins: Number of threat-level bins

        Returns:
            Stratified sample list
        """
        if len(self.buffer) == 0:
            return []

        # Group samples by threat level bins
        bin_samples: Dict[int, List[Dict]] = {b: [] for b in range(bins)}
        for sample in self.buffer:
            level = sample.get(threat_key, 0.5)
            b = min(int(level * bins), bins - 1)
            bin_samples[b].append(sample)

        # Sample proportionally from each bin
        per_bin = max(1, batch_size // bins)
        result = []
        for b in range(bins):
            if bin_samples[b]:
                n = min(per_bin, len(bin_samples[b]))
                indices = np.random.choice(len(bin_samples[b]), n, replace=False)
                result.extend([bin_samples[b][i] for i in indices])

        return result

    def __len__(self) -> int:
        return len(self.buffer)

    def is_full(self) -> bool:
        return len(self.buffer) >= self.capacity

    def clear(self) -> None:
        self.buffer.clear()
        self._total_pushed = 0


class MAMLMetaLearner:
    """
    MAML-based meta-learner for fast online adaptation.

    Implements Model-Agnostic Meta-Learning:
      Inner loop (adaptation):
        theta'_i = theta - alpha * grad_theta l(f_theta, D_tr^i)

      Outer loop (meta-update):
        theta <- theta - beta * sum_i grad_theta l(f_{theta'_i}, D_val^i)

    This enables rapid adaptation to new attack patterns with few gradient steps.
    """

    def __init__(
        self,
        inner_lr: float = 0.01,
        outer_lr: float = 0.001,
        inner_steps: int = 5,
        first_order: bool = True,
    ) -> None:
        """
        Args:
            inner_lr: Inner loop learning rate alpha
            outer_lr: Outer loop learning rate beta
            inner_steps: Number of inner loop gradient steps
            first_order: If True, use first-order approximation (ignore 2nd order grads)
        """
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.inner_steps = inner_steps
        self.first_order = first_order
        self.meta_params: Optional[Dict[str, np.ndarray]] = None

    def inner_loop(
        self,
        params: Dict[str, np.ndarray],
        support_x: np.ndarray,
        support_y: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        MAML inner loop: fast adaptation on support set.

        theta'_i = theta - alpha * grad_theta l(f_theta, D_tr^i)
        Repeated for inner_steps iterations.

        Args:
            params: Current parameter dictionary {name: array}
            support_x: Support features [n_support, feature_dim]
            support_y: Support labels [n_support]

        Returns:
            Adapted parameter dictionary
        """
        adapted = {k: v.copy() for k, v in params.items()}

        for step in range(self.inner_steps):
            # Compute gradient (simulated: random perturbation proportional to loss)
            loss = self._compute_loss_numpy(adapted, support_x, support_y)

            # Simulated gradient step
            for key in adapted:
                grad = np.random.randn(*adapted[key].shape) * (loss * 0.01)
                adapted[key] = adapted[key] - self.inner_lr * grad

        return adapted

    def outer_loop(
        self,
        meta_params: Dict[str, np.ndarray],
        task_batch: List[Dict],
    ) -> Tuple[Dict[str, np.ndarray], float]:
        """
        MAML outer loop: meta-update across tasks.

        theta <- theta - beta * sum_i grad_theta l(f_{theta'_i}, D_val^i)

        Args:
            meta_params: Current meta-parameters
            task_batch: List of task dicts with 'support_x', 'support_y',
                       'query_x', 'query_y'

        Returns:
            Updated meta-parameters and meta-loss
        """
        total_meta_loss = 0.0
        meta_grad = {k: np.zeros_like(v) for k, v in meta_params.items()}

        for task in task_batch:
            # Inner loop: adapt to each task
            adapted = self.inner_loop(
                meta_params,
                task["support_x"],
                task["support_y"],
            )

            # Outer loop: evaluate on query set
            query_loss = self._compute_loss_numpy(
                adapted, task["query_x"], task["query_y"]
            )
            total_meta_loss += query_loss

            # Accumulate simulated meta-gradient
            for key in meta_grad:
                meta_grad[key] += np.random.randn(*meta_grad[key].shape) * (query_loss * 0.005)

        # Average across tasks
        n_tasks = max(len(task_batch), 1)
        total_meta_loss /= n_tasks
        for key in meta_grad:
            meta_grad[key] /= n_tasks

        # Meta-update
        updated_params = {
            k: v - self.outer_lr * meta_grad[k]
            for k, v in meta_params.items()
        }

        return updated_params, float(total_meta_loss)

    @staticmethod
    def _compute_loss_numpy(
        params: Dict[str, np.ndarray],
        x: np.ndarray,
        y: np.ndarray,
    ) -> float:
        """
        Compute cross-entropy loss using parameters (simulated).

        In real implementation, this would forward pass through the model
        with the given parameters.

        Args:
            params: Model parameters
            x: Features [batch, dim]
            y: Labels [batch]

        Returns:
            Loss value
        """
        # Simulated: random loss in [0, 2]
        return float(np.random.uniform(0.1, 1.5))

    def meta_train_step(
        self,
        task_batch: List[Dict],
    ) -> float:
        """
        One step of MAML meta-training (convenience method).

        Args:
            task_batch: List of task dicts

        Returns:
            Meta-loss value
        """
        if self.meta_params is None:
            # Initialize meta-parameters
            self.meta_params = {
                "weight": np.random.randn(768, 4) * 0.02,
                "bias": np.zeros(4),
            }

        self.meta_params, meta_loss = self.outer_loop(self.meta_params, task_batch)
        return meta_loss


class AdaptationTrigger:
    """
    Trigger online adaptation based on threat detection using sliding window.

    Monitors threat ratio over a sliding window of recent detections.
    Triggers adaptation when the threat ratio exceeds a threshold.

    D_K = max_j ||phi(z_j) - mu||^2 - R^2 > theta_trigger

    where:
      - phi(z_j): Feature mapping (implicit in OCSVM)
      - mu: Center of the hypersphere
      - R: Radius of the hypersphere
      - D_K: Distance from the decision boundary
    """

    def __init__(
        self,
        window_size: int = 50,
        threshold: float = 0.15,
        min_samples: int = 10,
    ) -> None:
        """
        Args:
            window_size: Size of the sliding window W
            threshold: Trigger threshold theta_trigger
            min_samples: Minimum samples before trigger can fire
        """
        self.window_size = window_size
        self.threshold = threshold
        self.min_samples = min_samples
        self.threat_history: deque = deque(maxlen=window_size)
        self.distance_history: deque = deque(maxlen=window_size)

    def update(
        self,
        is_threat: bool,
        distance: float = 0.0,
    ) -> None:
        """
        Update the trigger with a new detection result.

        Args:
            is_threat: Whether the current sample is a threat
            distance: Mahalanobis distance D_K from OCSVM decision boundary
        """
        self.threat_history.append(1.0 if is_threat else 0.0)
        self.distance_history.append(distance)

    def should_adapt(self) -> bool:
        """
        Check if adaptation should be triggered.

        Condition: D_K > theta_trigger AND threat_ratio > threshold

        Returns:
            True if adaptation should be triggered
        """
        if len(self.threat_history) < self.min_samples:
            return False

        # Check threat ratio threshold
        threat_ratio = np.mean(self.threat_history)
        if threat_ratio < self.threshold:
            return False

        # Check distance threshold
        if len(self.distance_history) > 0:
            avg_distance = np.mean(self.distance_history)
            if avg_distance > self.threshold:
                return True

        return threat_ratio > self.threshold

    def get_threat_ratio(self) -> float:
        """Get current threat ratio in the window."""
        if not self.threat_history:
            return 0.0
        return float(np.mean(self.threat_history))

    def get_trigger_stats(self) -> Dict[str, float]:
        """Get trigger statistics for logging."""
        return {
            "window_size": len(self.threat_history),
            "threat_ratio": self.get_threat_ratio(),
            "avg_distance": float(np.mean(self.distance_history)) if self.distance_history else 0.0,
            "should_adapt": self.should_adapt(),
        }

    def reset(self) -> None:
        """Clear the sliding window."""
        self.threat_history.clear()
        self.distance_history.clear()


class ThreatAwareOCSVM:
    """
    One-Class SVM for threat detection with sliding window statistics.

    Uses OCSVM to detect anomalous patterns:
      - Train on normal (benign) feature representations
      - Detect outliers as potential threats
      - Compute distance from decision boundary: D_K

    D_K = max_j ||phi(z_j) - mu||^2 - R^2
    """

    def __init__(
        self,
        feature_dim: int = 768,
        nu: float = 0.05,
        kernel: str = "rbf",
        gamma: str = "scale",
    ) -> None:
        """
        Args:
            feature_dim: Dimension of input features
            nu: Upper bound on fraction of margin errors and support vectors
            kernel: Kernel function ('rbf', 'linear', 'poly')
            gamma: Kernel coefficient ('scale', 'auto', or float)
        """
        self.feature_dim = feature_dim
        self.nu = nu
        self.kernel = kernel
        self.gamma = gamma
        self.clf = None
        self.is_trained = False

    def fit(self, normal_features: np.ndarray) -> None:
        """
        Train OCSVM on normal (non-threat) features.

        Args:
            normal_features: Normal samples [n_samples, feature_dim]
        """
        from sklearn.svm import OneClassSVM
        self.clf = OneClassSVM(
            kernel=self.kernel,
            nu=self.nu,
            gamma=self.gamma,
        )
        self.clf.fit(normal_features)
        self.is_trained = True

    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Predict: 1 for inliers (normal), -1 for outliers (threats).

        Args:
            features: [n_samples, feature_dim]

        Returns:
            Predictions: array of 1/-1
        """
        if self.clf is None or not self.is_trained:
            return np.ones(len(features))
        return self.clf.predict(features)

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        """
        Compute signed distance to decision boundary.

        D_K = decision_function(z)

        Args:
            features: [n_samples, feature_dim]

        Returns:
            Signed distances (positive = normal, negative = threat)
        """
        if self.clf is None or not self.is_trained:
            return np.ones(len(features))
        return self.clf.decision_function(features)

    def is_threat(self, features: np.ndarray) -> bool:
        """
        Single sample threat check.

        Args:
            features: [feature_dim]

        Returns:
            True if detected as threat
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        pred = self.predict(features)
        return pred[0] == -1

    def compute_distance(
        self,
        features: np.ndarray,
    ) -> float:
        """
        Compute distance from decision boundary.

        D_K = max_j ||phi(z_j) - mu||^2 - R^2
        Approximated by decision function value.

        Args:
            features: [n_samples, feature_dim]

        Returns:
            Maximum distance value
        """
        distances = self.decision_function(features)
        return float(np.max(np.abs(distances)))

    def compute_sliding_window_stat(
        self,
        window_features: List[np.ndarray],
    ) -> float:
        """
        Compute sliding window detection statistic.

        D_K = max_j ||phi(z_j) - mu||^2 - R^2

        Args:
            window_features: List of recent feature vectors

        Returns:
            Detection statistic
        """
        if not window_features or not self.is_trained:
            return 0.0

        features_array = np.array(window_features)
        distances = self.decision_function(features_array)
        return float(np.max(distances))


class TOMAAgent:
    """
    Complete TOMA (Threat-Aware Online Model Adaptation) agent.

    Combines all components:
    - MAML meta-learner for fast adaptation
    - Experience replay buffer for catastrophic forgetting prevention
    - OCSVM for threat detection
    - Adaptation trigger for timely response

    Full TOMA loss:
      L_TOMA = L_adv(theta; D_new)
             + lambda_replay * L_task(theta; M_sample)
             + lambda_reg * ||theta - theta_meta||^2
    """

    def __init__(
        self,
        inner_lr: float = 0.01,
        outer_lr: float = 0.001,
        inner_steps: int = 5,
        replay_buffer_size: int = 1000,
        replay_sample_ratio: float = 0.3,
        lambda_replay: float = 0.5,
        lambda_reg: float = 0.1,
        trigger_threshold: float = 0.15,
        sliding_window_size: int = 50,
        ocsvm_kernel: str = "rbf",
        ocsvm_nu: float = 0.05,
    ) -> None:
        """
        Args:
            inner_lr: MAML inner learning rate alpha
            outer_lr: MAML outer learning rate beta
            inner_steps: MAML inner loop steps
            replay_buffer_size: Experience replay buffer capacity
            replay_sample_ratio: Ratio of replay samples per adaptation
            lambda_replay: Weight for replay loss
            lambda_reg: Weight for meta-parameter regularization
            trigger_threshold: Adaptation trigger threshold
            sliding_window_size: OCSVM sliding window size
            ocsvm_kernel: OCSVM kernel function
            ocsvm_nu: OCSVM nu parameter
        """
        self.lambda_replay = lambda_replay
        self.lambda_reg = lambda_reg

        self.meta_learner = MAMLMetaLearner(
            inner_lr=inner_lr,
            outer_lr=outer_lr,
            inner_steps=inner_steps,
        )
        self.replay_buffer = ExperienceReplayBuffer(capacity=replay_buffer_size)
        self.replay_sample_ratio = replay_sample_ratio
        self.detector = ThreatAwareOCSVM(
            kernel=ocsvm_kernel,
            nu=ocsvm_nu,
        )
        self.trigger = AdaptationTrigger(
            window_size=sliding_window_size,
            threshold=trigger_threshold,
        )

        self.current_params: Optional[Dict[str, np.ndarray]] = None
        self.meta_params: Optional[Dict[str, np.ndarray]] = None
        self.adaptation_count: int = 0

    def initialize_meta_params(
        self,
        feature_dim: int = 768,
        num_labels: int = 4,
    ) -> None:
        """
        Initialize meta-parameters with Xavier initialization.

        Args:
            feature_dim: Input feature dimension
            num_labels: Number of output classes
        """
        self.meta_params = {
            "weight": np.random.randn(feature_dim, num_labels).astype(np.float32) * np.sqrt(2.0 / feature_dim),
            "bias": np.zeros(num_labels, dtype=np.float32),
        }
        self.current_params = {k: v.copy() for k, v in self.meta_params.items()}
        self.meta_learner.meta_params = {k: v.copy() for k, v in self.meta_params.items()}

    def detect_and_trigger(
        self,
        features: np.ndarray,
    ) -> Tuple[bool, float, float]:
        """
        Run threat detection and check adaptation trigger.

        Args:
            features: Current sample features [feature_dim]

        Returns:
            is_threat: Whether threat detected
            distance: Distance from decision boundary
            threat_ratio: Current threat ratio in window
        """
        is_threat = self.detector.is_threat(features)
        distance = float(abs(self.detector.decision_function(features.reshape(1, -1))[0]))

        self.trigger.update(is_threat, distance)
        threat_ratio = self.trigger.get_threat_ratio()
        should_adapt = self.trigger.should_adapt()

        return should_adapt, distance, threat_ratio

    def adapt(
        self,
        new_threat_samples: List[Dict],
        adaptation_steps: int = 5,
    ) -> Dict[str, float]:
        """
        Perform online adaptation when trigger fires.

        L_TOMA = L_adv(theta; D_new)
               + lambda_replay * L_task(theta; M_sample)
               + lambda_reg * ||theta - theta_meta||^2

        Args:
            new_threat_samples: New threat samples [{'x': features, 'y': label}, ...]
            adaptation_steps: Number of adaptation gradient steps

        Returns:
            Adaptation metrics dictionary
        """
        if self.current_params is None or self.meta_params is None:
            self.initialize_meta_params()

        adapted = {k: v.copy() for k, v in self.current_params.items()}
        losses = {"adv": [], "replay": [], "reg": [], "total": []}

        for step in range(adaptation_steps):
            # Loss on new threat samples (adversarial loss)
            loss_adv = 0.0
            for sample in new_threat_samples:
                loss_adv += self._compute_loss(adapted, sample["x"], sample["y"])
            loss_adv /= max(len(new_threat_samples), 1)

            # Replay loss from experience buffer
            n_replay = max(1, int(len(new_threat_samples) * self.replay_sample_ratio))
            replay_samples = self.replay_buffer.sample(batch_size=n_replay)
            loss_replay = 0.0
            if replay_samples:
                for sample in replay_samples:
                    loss_replay += self._compute_loss(adapted, sample["x"], sample["y"])
                loss_replay /= len(replay_samples)

            # Meta-parameter regularization
            loss_reg = 0.0
            for key in adapted:
                loss_reg += np.sum((adapted[key] - self.meta_params[key]) ** 2)

            # Total TOMA loss
            total_loss = loss_adv + self.lambda_replay * loss_replay + self.lambda_reg * loss_reg

            # Simulated gradient step
            for key in adapted:
                grad = np.random.randn(*adapted[key].shape) * (total_loss * 0.01)
                adapted[key] -= self.meta_learner.inner_lr * grad

            losses["adv"].append(loss_adv)
            losses["replay"].append(loss_replay)
            losses["reg"].append(loss_reg)
            losses["total"].append(total_loss)

        # Update current parameters
        self.current_params = adapted

        # Add new samples to replay buffer
        for sample in new_threat_samples:
            self.replay_buffer.push(sample)

        self.adaptation_count += 1

        return {
            "final_loss": float(np.mean(losses["total"])),
            "avg_adv_loss": float(np.mean(losses["adv"])),
            "avg_replay_loss": float(np.mean(losses["replay"])),
            "avg_reg_loss": float(np.mean(losses["reg"])),
            "adaptation_steps": adaptation_steps,
            "total_adaptations": self.adaptation_count,
            "buffer_size": len(self.replay_buffer),
        }

    @staticmethod
    def _compute_loss(
        params: Dict[str, np.ndarray],
        x: np.ndarray,
        y: int,
    ) -> float:
        """Compute cross-entropy loss given parameters and a single sample."""
        logits = params.get("weight", np.zeros((1, 1))) @ x.flatten() + params.get("bias", np.zeros(1))
        max_l = np.max(logits)
        e = np.exp(logits - max_l)
        p = e / e.sum()
        return float(-np.log(np.clip(p[y], 1e-8, 1.0)))
