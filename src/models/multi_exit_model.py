"""
C2: Security-Driven Adaptive Hierarchical Inference (SDA-HI)

Implements threat-aware multi-exit inference with dynamic routing.
Key components:

- Threat confidence estimation: tau(x) = sigma(W_tau * Pool(h^{k0}(x)) + b_tau)
- Three-level exit strategy: High/Medium/Low threat routed to different exits
- Multi-exit joint training: L_SDA = sum_k w_k * l(f^{(k)}(x), y) + gamma * l_safety(tau, k*)
- Knowledge distillation: l_KD = T^2 * KL(softmax(z^{(K)}/T) || softmax(z^{(k)}/T))
- Average exit depth computation

Reference: "AdaDef: Cloud-Edge Collaborative Adaptive Defense"
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    import types
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")
    F = types.ModuleType("torch.nn.functional")
    TORCH_AVAILABLE = False

    class _DummyModule:
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, *args, **kwargs):
            return args[0] if args else None
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return _DummyModule()
    class _DummyParameter:
        def __init__(self, data=None, requires_grad=False):
            self.data = data if data is not None else np.zeros(1)
            self.requires_grad = requires_grad
        def to(self, *args, **kwargs): return self
    torch.Tensor = np.ndarray
    torch.device = str
    nn.Module = _DummyModule
    nn.Linear = _DummyModule
    nn.Dropout = _DummyModule
    nn.Parameter = _DummyParameter
    nn.ModuleDict = _DummyModule
    nn.Sequential = _DummyModule
    nn.ReLU = _DummyModule
    nn.Sigmoid = _DummyModule
    F.cross_entropy = lambda x, y: np.array(0.5)
    F.softmax = lambda x, dim=1: x
    F.kl_div = lambda x, y, reduction="batchmean": np.array(0.1)
    F.log_softmax = lambda x, dim=1: x

__all__ = [
    "ThreatEstimatorHead",
    "ExitClassifier",
    "MultiExitBERTModel",
    "SDAHITrainer",
    "KnowledgeDistillationLoss",
    "MultiExitInferenceRouter",
]


class ThreatEstimatorHead(nn.Module):
    """
    Threat confidence estimation head.

    Computes threat score from shallow layer features:
        tau(x) = sigma(W_tau * Pool(h^{k0}(x)) + b_tau)

    where Pool is mean pooling over sequence dimension, and k0 is a shallow
    layer (e.g., layer 4 in BERT-base) used for early threat assessment.
    """

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        """
        Args:
            input_dim: Dimension of pooled hidden states (BERT hidden size = 768)
            hidden_dim: Hidden layer dimension for MLP
            num_layers: Number of MLP layers (default: 2)
            dropout: Dropout probability
        """
        super().__init__()
        self.input_dim = input_dim

        layers: List[nn.Module] = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim

        # Final layer: single output (threat score)
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)
        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute threat confidence score.

        tau(x) = sigma(W_tau * Pool(h^{k0}(x)) + b_tau)

        Args:
            hidden_states: Hidden states from layer k0 [batch, seq_len, hidden_dim]
            attention_mask: Optional mask [batch, seq_len] for masking padding tokens

        Returns:
            threat_score: Threat confidence in [0, 1], shape [batch, 1]
        """
        if attention_mask is not None:
            # Masked mean pooling
            mask_expanded = attention_mask.unsqueeze(-1).float()  # [batch, seq_len, 1]
            pooled = torch.sum(hidden_states * mask_expanded, dim=1) / (
                mask_expanded.sum(dim=1) + 1e-8
            )
        else:
            # Simple mean pooling
            pooled = hidden_states.mean(dim=1)  # [batch, hidden_dim]

        logits = self.mlp(pooled)  # [batch, 1]
        threat_score = self.sigmoid(logits)
        return threat_score

    def forward_numpy(
        self,
        hidden_states: np.ndarray,
        attention_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        NumPy fallback for threat estimation.

        Args:
            hidden_states: [batch, seq_len, hidden_dim]
            attention_mask: Optional [batch, seq_len]

        Returns:
            threat_score: [batch]
        """
        if attention_mask is not None:
            mask_expanded = attention_mask.astype(np.float32).reshape(
                *attention_mask.shape, 1
            )
            pooled = np.sum(hidden_states * mask_expanded, axis=1) / (
                np.sum(mask_expanded, axis=1) + 1e-8
            )
        else:
            pooled = np.mean(hidden_states, axis=1)

        # Random projection simulation for numpy mode
        threat_score = 1.0 / (1.0 + np.exp(-np.sum(pooled[:, :64], axis=1, keepdims=True) * 0.01))
        return np.clip(threat_score, 0.0, 1.0)


class ExitClassifier(nn.Module):
    """
    Exit classifier head for a specific intermediate layer.

    Each exit produces a classification prediction:
        f^{(k)}(x) = W^{(k)} * h^{(k)} + b^{(k)}
    """

    def __init__(
        self,
        input_dim: int = 768,
        num_labels: int = 4,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        """
        Args:
            input_dim: Input dimension (BERT hidden size)
            num_labels: Number of output classes
            hidden_dim: Optional hidden layer before classifier (None = direct)
            dropout: Dropout probability
        """
        super().__init__()
        self.num_labels = num_labels

        if hidden_dim is not None:
            self.classifier = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_labels),
            )
        else:
            self.classifier = nn.Linear(input_dim, num_labels)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Classify from hidden states at exit layer k.

        Args:
            hidden_states: [batch, seq_len, hidden_dim] or [batch, hidden_dim] if pre-pooled
            attention_mask: Optional mask for pooling

        Returns:
            logits: [batch, num_labels]
        """
        if hidden_states.dim() == 3:
            if attention_mask is not None:
                mask_expanded = attention_mask.unsqueeze(-1).float()
                pooled = torch.sum(hidden_states * mask_expanded, dim=1) / (
                    mask_expanded.sum(dim=1) + 1e-8
                )
            else:
                pooled = hidden_states.mean(dim=1)
        else:
            pooled = hidden_states

        logits = self.classifier(pooled)
        return logits


class KnowledgeDistillationLoss(nn.Module):
    """
    Knowledge distillation loss between intermediate exit and final layer.

    l_KD = T^2 * KL(softmax(z^{(K)}/T) || softmax(z^{(k)}/T))

    where T is the temperature parameter, z^{(K)} are the final logits,
    and z^{(k)} are the intermediate exit logits.
    """

    def __init__(self, temperature: float = 4.0) -> None:
        """
        Args:
            temperature: Distillation temperature T (higher = softer probabilities)
        """
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        teacher_logits: torch.Tensor,
        student_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute KL divergence distillation loss.

        l_KD = T^2 * KL(p_T || p_S)
        where p_T = softmax(z^{(K)}/T), p_S = softmax(z^{(k)}/T)

        Args:
            teacher_logits: Final layer logits z^{(K)} [batch, num_classes]
            student_logits: Exit layer logits z^{(k)} [batch, num_classes]

        Returns:
            kd_loss: Scalar distillation loss
        """
        T = self.temperature

        # Softened probabilities
        p_teacher = F.softmax(teacher_logits / T, dim=1)
        log_p_student = F.log_softmax(student_logits / T, dim=1)

        # KL divergence: KL(p_teacher || p_student)
        kd_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean")

        # Scale by T^2 (standard KD scaling)
        return kd_loss * (T ** 2)

    @staticmethod
    def compute_numpy(
        teacher_logits: np.ndarray,
        student_logits: np.ndarray,
        temperature: float = 4.0,
    ) -> float:
        """
        NumPy fallback for knowledge distillation loss.

        Args:
            teacher_logits: [batch, num_classes]
            student_logits: [batch, num_classes]
            temperature: Distillation temperature

        Returns:
            kd_loss: Scalar loss value
        """
        T = temperature

        # Softmax
        def softmax(x: np.ndarray) -> np.ndarray:
            e = np.exp(x - np.max(x, axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)

        p_teacher = softmax(teacher_logits / T)
        p_student = softmax(student_logits / T)

        # KL divergence
        kl = np.sum(p_teacher * (np.log(p_teacher + 1e-8) - np.log(p_student + 1e-8)))
        return float(kl * (T ** 2) / teacher_logits.shape[0])


class MultiExitBERTModel(nn.Module):
    """
    BERT model with multiple exit classifiers at intermediate layers.

    Architecture:
        - Input -> Embedding -> Layer 1, ..., Layer 12 -> Final classifier
        - Exit classifiers at specified layers: [k1, k2, ..., kN]
        - Threat estimator head at a shallow layer k0

    Each exit k produces logits f^{(k)}(x), and the threat estimator
    produces tau(x) for dynamic routing decisions.
    """

    def __init__(
        self,
        base_model_name: str = "bert-base-uncased",
        num_labels: int = 4,
        exit_layers: Optional[List[int]] = None,
        threat_layer: int = 4,
        exit_hidden_dim: Optional[int] = None,
        distillation_temperature: float = 4.0,
    ) -> None:
        """
        Args:
            base_model_name: Pretrained model name
            num_labels: Number of classification labels
            exit_layers: Layers at which to place exit classifiers (default: [4, 8, 10, 12])
            threat_layer: Layer for threat estimation head (k0)
            exit_hidden_dim: Hidden dim for exit classifiers (None = direct projection)
            distillation_temperature: Temperature T for knowledge distillation
        """
        super().__init__()
        self.base_model_name = base_model_name
        self.num_labels = num_labels
        self.exit_layers = exit_layers or [4, 8, 10, 12]
        self.threat_layer = threat_layer
        self.num_exits = len(self.exit_layers)

        self.model = None
        self.exit_classifiers: Optional[nn.ModuleDict] = None
        self.threat_estimator: Optional[ThreatEstimatorHead] = None
        self.kd_loss_fn: Optional[KnowledgeDistillationLoss] = None

        if TORCH_AVAILABLE:
            self._build_model(exit_hidden_dim, distillation_temperature)

    def _build_model(
        self,
        exit_hidden_dim: Optional[int],
        distillation_temperature: float,
    ) -> None:
        """Build model with exit classifiers and threat estimator."""
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(self.base_model_name, output_hidden_states=True)

        # Exit classifiers at each exit layer
        hidden_size = self.model.config.hidden_size
        self.exit_classifiers = nn.ModuleDict({
            str(layer): ExitClassifier(
                input_dim=hidden_size,
                num_labels=self.num_labels,
                hidden_dim=exit_hidden_dim,
            )
            for layer in self.exit_layers
        })

        # Threat estimator at the threat layer
        self.threat_estimator = ThreatEstimatorHead(
            input_dim=hidden_size,
            hidden_dim=128,
        )

        # Knowledge distillation loss
        self.kd_loss_fn = KnowledgeDistillationLoss(temperature=distillation_temperature)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass producing logits at all exit layers and threat score.

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            labels: Optional [batch] for loss computation

        Returns:
            Dictionary containing:
                - 'exit_logits': Dict mapping layer -> logits
                - 'threat_score': [batch, 1]
                - 'loss': Combined training loss (if labels provided)
        """
        if self.model is None:
            raise RuntimeError("Model not initialized. Install PyTorch and transformers.")

        # Get hidden states from all layers
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        all_hidden = outputs.hidden_states  # tuple of [batch, seq_len, hidden_dim]

        # Compute exit logits and threat score
        exit_logits: Dict[str, torch.Tensor] = {}
        for layer in self.exit_layers:
            idx = min(layer, len(all_hidden) - 1)
            h = all_hidden[idx]
            exit_logits[str(layer)] = self.exit_classifiers[str(layer)](h, attention_mask)

        # Threat estimation from shallow layer
        threat_idx = min(self.threat_layer, len(all_hidden) - 1)
        threat_h = all_hidden[threat_idx]
        threat_score = self.threat_estimator(threat_h, attention_mask)

        result: Dict[str, torch.Tensor] = {
            "exit_logits": exit_logits,
            "threat_score": threat_score,
        }

        # Compute loss if labels provided
        if labels is not None:
            result["loss"] = self.compute_training_loss(exit_logits, threat_score, labels)

        return result

    def compute_training_loss(
        self,
        exit_logits: Dict[str, torch.Tensor],
        threat_score: torch.Tensor,
        labels: torch.Tensor,
        exit_weights: Optional[List[float]] = None,
        gamma: float = 0.5,
    ) -> torch.Tensor:
        """
        Compute the SDA-HI multi-exit training loss.

        L_SDA = sum_k w_k * l(f^{(k)}(x), y) + gamma * l_safety(tau, k*)

        where:
          - w_k: Weight for exit k (deeper exits get higher weight)
          - l(f^{(k)}(x), y): Cross-entropy at exit k
          - l_safety(tau, k*): Safety loss ensuring threat score aligns with exit selection
          - gamma: Weight for safety loss

        Additionally adds knowledge distillation:
          l_KD = T^2 * KL(softmax(z^{(K)}/T) || softmax(z^{(k)}/T))

        Args:
            exit_logits: Dictionary mapping layer -> logits [batch, num_classes]
            threat_score: [batch, 1]
            labels: [batch]
            exit_weights: Weight for each exit (default: linearly increasing with depth)
            gamma: Safety loss weight

        Returns:
            total_loss: Combined loss scalar
        """
        if exit_weights is None:
            n = len(self.exit_layers)
            exit_weights = [(i + 1) / n for i in range(n)]

        # Multi-exit classification loss
        loss_classification = torch.tensor(0.0, device=labels.device)
        kd_loss = torch.tensor(0.0, device=labels.device)
        final_logits = None

        for i, layer_key in enumerate(sorted(exit_logits.keys())):
            logits = exit_logits[layer_key]
            loss_classification += exit_weights[i] * F.cross_entropy(logits, labels)

            # Knowledge distillation from final exit to earlier exits
            if final_logits is not None and self.kd_loss_fn is not None:
                kd_loss += self.kd_loss_fn(final_logits, logits)
            final_logits = logits

        # Safety loss: encourage high threat -> deep exit
        # Simple proxy: if threat > 0.5, loss should encourage deeper exit accuracy
        safety_loss = torch.tensor(0.0, device=labels.device)
        if final_logits is not None:
            # Penalize when threat is high but shallow exit is wrong
            high_threat_mask = (threat_score.squeeze() > 0.5).float()
            shallow_logits = exit_logits[str(self.exit_layers[0])]
            shallow_correct = (torch.argmax(shallow_logits, dim=1) == labels).float()
            safety_loss = gamma * torch.mean(high_threat_mask * (1.0 - shallow_correct))

        total_loss = loss_classification + kd_loss + safety_loss
        return total_loss


class MultiExitInferenceRouter:
    """
    Security-driven dynamic exit selection.

    Three-level routing strategy based on threat confidence tau(x):
      - High threat (tau >= tau_high): Route to deepest safe exit for maximum accuracy
      - Medium threat (tau_low < tau < tau_high): Balance accuracy vs. latency
      - Low threat (tau <= tau_low): Route to shallowest exit for minimum latency
    """

    def __init__(
        self,
        exit_layers: List[int],
        tau_high: float = 0.7,
        tau_low: float = 0.3,
        latency_weights: Optional[List[float]] = None,
        accuracy_weights: Optional[List[float]] = None,
    ) -> None:
        """
        Args:
            exit_layers: Available exit layers [k1, k2, ..., kN] (ascending)
            tau_high: High threat threshold (default: 0.7)
            tau_low: Low threat threshold (default: 0.3)
            latency_weights: Latency cost for each exit (default: proportional to layer depth)
            accuracy_weights: Expected accuracy for each exit (default: proportional to depth)
        """
        self.exit_layers = sorted(exit_layers)
        self.tau_high = tau_high
        self.tau_low = tau_low
        self.n_exits = len(self.exit_layers)

        # Default: latency proportional to layer number, accuracy increases with depth
        max_layer = max(self.exit_layers)
        self.latency_weights = latency_weights or [
            layer / max_layer for layer in self.exit_layers
        ]
        self.accuracy_weights = accuracy_weights or [
            0.5 + 0.5 * (i + 1) / self.n_exits for i in range(self.n_exits)
        ]

    def select_exit(
        self,
        threat_score: float,
        confidences: Optional[Dict[int, float]] = None,
    ) -> int:
        """
        Select the optimal exit layer based on threat level.

        Routing rules:
          k* = argmin_k T(f^{(k)}(x))           if tau(x) >= tau_high (High threat)
          k* = argmax_k U(f^{(k)}(x)) - lambda*T(f^{(k)}(x))  if tau_low < tau < tau_high
          k* = argmin_k T(f^{(k)}(x))            if tau(x) <= tau_low (Low threat)

        Args:
            threat_score: Threat confidence tau(x) in [0, 1]
            confidences: Optional dict mapping exit layer -> confidence score

        Returns:
            k_star: Selected exit layer index
        """
        if threat_score >= self.tau_high:
            # High threat: prioritize safety, use deepest exit
            return self.exit_layers[-1]

        elif threat_score <= self.tau_low:
            # Low threat: prioritize speed, use shallowest exit
            return self.exit_layers[0]

        else:
            # Medium threat: balance accuracy and latency
            # k* = argmax_k U(f^{(k)}(x)) - lambda * T(f^{(k)}(x))
            lambda_tradeoff = 0.3
            best_score = -np.inf
            best_exit = self.exit_layers[-1]

            for i, layer in enumerate(self.exit_layers):
                utility = confidences.get(layer, self.accuracy_weights[i]) if confidences else self.accuracy_weights[i]
                latency_cost = self.latency_weights[i]
                score = utility - lambda_tradeoff * latency_cost
                if score > best_score:
                    best_score = score
                    best_exit = layer

            return best_exit

    def compute_average_exit_depth(
        self,
        threat_scores: List[float],
        confidences_list: Optional[List[Dict[int, float]]] = None,
    ) -> float:
        """
        Compute the average exit depth across a batch of samples.

        avg_depth = (1/N) * sum_i depth(k*(x_i))

        where depth(k) is the layer index of exit k, and k* is the selected exit.

        Args:
            threat_scores: List of N threat confidence scores
            confidences_list: Optional list of confidence dicts

        Returns:
            Average exit depth (in layer units)
        """
        if not threat_scores:
            return 0.0

        total_depth = 0.0
        for i, tau in enumerate(threat_scores):
            conf = confidences_list[i] if confidences_list and i < len(confidences_list) else None
            k_star = self.select_exit(tau, conf)
            total_depth += k_star

        return total_depth / len(threat_scores)

    def batch_select_exits(
        self,
        threat_scores: np.ndarray,
        exit_confidences: Optional[Dict[int, np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Vectorized exit selection for a batch.

        Args:
            threat_scores: [batch_size] array of threat scores
            exit_confidences: Optional dict mapping exit -> [batch_size] confidence array

        Returns:
            selected_exits: [batch_size] array of selected exit layers
        """
        batch_size = len(threat_scores)
        selected = np.zeros(batch_size, dtype=np.int32)

        for i in range(batch_size):
            tau = float(threat_scores[i])
            conf_dict = None
            if exit_confidences is not None:
                conf_dict = {k: float(exit_confidences[k][i]) for k in exit_confidences}
            selected[i] = self.select_exit(tau, conf_dict)

        return selected

    def compute_exit_distribution(
        self,
        threat_scores: List[float],
    ) -> Dict[int, int]:
        """
        Compute the distribution of exits selected across samples.

        Args:
            threat_scores: List of threat confidence scores

        Returns:
            Dictionary mapping exit layer -> count of samples routed there
        """
        distribution = {layer: 0 for layer in self.exit_layers}
        for tau in threat_scores:
            k_star = self.select_exit(tau)
            distribution[k_star] = distribution.get(k_star, 0) + 1
        return distribution


class SDAHITrainer:
    """
    Trainer for the SDA-HI (Security-Driven Adaptive Hierarchical Inference) model.

    Implements the complete training loop including:
    - Multi-exit joint training loss
    - Knowledge distillation from final to intermediate exits
    - Threat estimator supervision
    - Exit depth statistics
    """

    def __init__(
        self,
        base_model_name: str = "bert-base-uncased",
        num_labels: int = 4,
        exit_layers: Optional[List[int]] = None,
        threat_layer: int = 4,
        tau_high: float = 0.7,
        tau_low: float = 0.3,
        exit_weights: Optional[List[float]] = None,
        safety_loss_weight: float = 0.5,
        distillation_temperature: float = 4.0,
        learning_rate: float = 2e-4,
    ) -> None:
        """
        Args:
            base_model_name: Pretrained model name
            num_labels: Number of classification labels
            exit_layers: Exit layer positions (default: [4, 8, 10, 12])
            threat_layer: Layer for threat estimation (k0)
            tau_high: High threat threshold
            tau_low: Low threat threshold
            exit_weights: Weights for exit losses (default: linearly increasing)
            safety_loss_weight: gamma for safety loss
            distillation_temperature: T for knowledge distillation
            learning_rate: Learning rate
        """
        self.exit_layers = exit_layers or [4, 8, 10, 12]
        self.tau_high = tau_high
        self.tau_low = tau_low
        self.exit_weights = exit_weights or [
            (i + 1) / len(self.exit_layers) for i in range(len(self.exit_layers))
        ]
        self.safety_loss_weight = safety_loss_weight

        self.model: Optional[MultiExitBERTModel] = None
        self.router: Optional[MultiExitInferenceRouter] = None

        if TORCH_AVAILABLE:
            self.model = MultiExitBERTModel(
                base_model_name=base_model_name,
                num_labels=num_labels,
                exit_layers=self.exit_layers,
                threat_layer=threat_layer,
                distillation_temperature=distillation_temperature,
            )
            self.router = MultiExitInferenceRouter(
                exit_layers=self.exit_layers,
                tau_high=tau_high,
                tau_low=tau_low,
            )

    def compute_training_loss_numpy(
        self,
        exit_logits: Dict[str, np.ndarray],
        threat_scores: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        """
        Compute SDA-HI training loss using numpy.

        L_SDA = sum_k w_k * l(f^{(k)}(x), y) + gamma * l_safety(tau, k*)

        Args:
            exit_logits: Dict mapping layer -> [batch, num_classes] logits
            threat_scores: [batch] threat scores
            labels: [batch] ground truth labels

        Returns:
            Total loss value
        """
        loss_cls = 0.0
        kd_loss = 0.0
        final_logits = None

        for i, layer_key in enumerate(sorted(exit_logits.keys())):
            logits = exit_logits[layer_key]
            loss_cls += self.exit_weights[i] * self._ce_numpy(logits, labels)

            if final_logits is not None:
                kd_loss += KnowledgeDistillationLoss.compute_numpy(
                    final_logits, logits, temperature=4.0
                )
            final_logits = logits

        # Safety loss
        high_threat_mask = (threat_scores > self.tau_high).astype(np.float32)
        shallow_logits = exit_logits[str(self.exit_layers[0])]
        shallow_correct = (np.argmax(shallow_logits, axis=1) == labels).astype(np.float32)
        safety_loss = self.safety_loss_weight * np.mean(high_threat_mask * (1.0 - shallow_correct))

        return float(loss_cls + kd_loss + safety_loss)

    @staticmethod
    def _ce_numpy(logits: np.ndarray, labels: np.ndarray) -> float:
        """Cross-entropy using numpy."""
        max_l = np.max(logits, axis=1, keepdims=True)
        e = np.exp(logits - max_l)
        p = e / e.sum(axis=1, keepdims=True)
        n = logits.shape[0]
        return float(-np.mean(np.log(np.clip(p[np.arange(n), labels], 1e-8, 1.0))))

    def get_avg_exit_depth(
        self,
        threat_scores: List[float],
    ) -> float:
        """Compute average exit depth across samples."""
        if self.router is None:
            return float(max(self.exit_layers))
        return self.router.compute_average_exit_depth(threat_scores)
