"""
C1: Adversarial-Aware LoRA (AA-LoRA)
Implements adversarial training with parameter-efficient fine-tuning.
"""

import numpy as np
from typing import Dict, Tuple, Optional

try:
    import torch
    import torch.nn as nn
    from transformers import AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class AALoRATrainer:
    """
    Adversarial-Aware LoRA Trainer.

    Combines LoRA parameter-efficient fine-tuning with adversarial
    regularization in the continuous embedding space (CAT-style).
    """

    def __init__(self,
                 base_model_name: str = "bert-base-uncased",
                 num_labels: int = 4,
                 lora_r: int = 16,
                 lora_alpha: int = 32,
                 target_modules: list = None,
                 epsilon: float = 0.1,
                 pgd_steps: int = 5,
                 lambda_adv: float = 1.0,
                 lambda_reg: float = 0.01):

        self.base_model_name = base_model_name
        self.num_labels = num_labels
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.target_modules = target_modules or ["query", "value"]
        self.epsilon = epsilon
        self.pgd_steps = pgd_steps
        self.lambda_adv = lambda_adv
        self.lambda_reg = lambda_reg

        self.model = None
        if TORCH_AVAILABLE:
            self._build_model()

    def _build_model(self):
        """Initialize base model with LoRA adapters."""
        base = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_name, num_labels=self.num_labels
        )
        config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="SEQ_CLS"
        )
        self.model = get_peft_model(base, config)
        self.model.print_trainable_parameters()

    def generate_adversarial_embedding(self,
                                       embeddings: np.ndarray,
                                       labels: np.ndarray,
                                       step_size: float = None) -> np.ndarray:
        """
        Generate adversarial perturbation in embedding space using PGD.

        Args:
            embeddings: Input embeddings [batch, seq_len, hidden_dim]
            labels: Ground truth labels
            step_size: PGD step size (default: epsilon / 4)

        Returns:
            Adversarially perturbed embeddings
        """
        if step_size is None:
            step_size = self.epsilon / 4

        delta = np.zeros_like(embeddings)

        for _ in range(self.pgd_steps):
            # In real implementation: compute gradient w.r.t. embedding
            # delta += step_size * sign(grad)
            # delta = clip(delta, -epsilon, epsilon)
            pass

        # Placeholder: add uniform random perturbation within epsilon ball
        delta = np.random.uniform(-self.epsilon, self.epsilon, embeddings.shape)
        adv_embeddings = embeddings + delta
        return adv_embeddings

    def compute_loss(self,
                     logits_clean: np.ndarray,
                     logits_adv: np.ndarray,
                     labels: np.ndarray) -> float:
        """
        Compute joint loss: task loss + adversarial loss + parameter regularization.

        L_AA = E[l(f(x), y)] + lambda_adv * E[l(f(x_adv), y)] + lambda_reg * ||theta||^2
        """
        # Cross-entropy for clean samples
        ce_clean = self._cross_entropy(logits_clean, labels)
        # Cross-entropy for adversarial samples
        ce_adv = self._cross_entropy(logits_adv, labels)
        # LoRA parameter regularization
        reg = 0.0
        if TORCH_AVAILABLE and self.model is not None:
            for param in self.model.parameters():
                if param.requires_grad:
                    reg += float(torch.sum(param ** 2))

        total_loss = ce_clean + self.lambda_adv * ce_adv + self.lambda_reg * reg
        return float(total_loss)

    @staticmethod
    def _cross_entropy(logits: np.ndarray, labels: np.ndarray) -> float:
        """Numerically stable cross-entropy."""
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        n = logits.shape[0]
        ce = -np.log(np.clip(probs[np.arange(n), labels], 1e-8, 1.0))
        return float(np.mean(ce))

    def krum_aggregate(self, updates: list) -> np.ndarray:
        """
        Krum aggregation for federated learning.
        Selects the update closest to the majority of other updates.

        Args:
            updates: List of parameter updates from N nodes

        Returns:
            Aggregated update
        """
        n = len(updates)
        f = int((n - 1) / 2)  # Byzantine tolerance

        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(updates[i] - updates[j])
                distances[i, j] = d
                distances[j, i] = d

        scores = []
        for i in range(n):
            sorted_dists = np.sort(distances[i])
            score = np.sum(sorted_dists[1:n - f])  # exclude self + f largest
            scores.append(score)

        best_idx = int(np.argmin(scores))
        return updates[best_idx]
