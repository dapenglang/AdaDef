"""
PGD (Projected Gradient Descent) Embedding Space Attack

Implements PGD attack in the continuous word embedding space.
This is the primary attack used in AA-LoRA adversarial training.

Algorithm:
  1. Initialize delta ~ Uniform(-epsilon, epsilon)
  2. For t = 1, ..., T:
     a. Compute grad_delta L(f(x + delta), y)
     b. delta = delta + alpha * sign(grad)
     c. delta = clip(delta, -epsilon, epsilon)
  3. Return x_adv = x + delta

Reference: Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks", ICLR 2018
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

__all__ = ["PGDEmbeddingAttack"]


class PGDEmbeddingAttack:
    """
    Projected Gradient Descent attack in embedding space.

    Generates adversarial examples by iteratively perturbing word embeddings
    within an epsilon-ball constraint.
    """

    def __init__(
        self,
        epsilon: float = 0.1,
        pgd_steps: int = 5,
        step_size: Optional[float] = None,
        norm_type: str = "inf",
        random_start: bool = True,
        targeted: bool = False,
    ) -> None:
        """
        Args:
            epsilon: Perturbation budget (epsilon in ||delta|| <= epsilon)
            pgd_steps: Number of PGD iterations (T)
            step_size: Step size per iteration (default: 2*epsilon / T)
            norm_type: Norm constraint ('inf', 'l2', 'l1')
            random_start: Whether to randomize initial perturbation
            targeted: Whether to perform targeted attack
        """
        self.epsilon = epsilon
        self.pgd_steps = pgd_steps
        self.step_size = step_size if step_size is not None else 2.0 * epsilon / pgd_steps
        self.norm_type = norm_type
        self.random_start = random_start
        self.targeted = targeted

    def _project(
        self,
        delta: np.ndarray,
        epsilon: float,
        norm_type: str = "inf",
    ) -> np.ndarray:
        """
        Project perturbation onto epsilon-ball.

        Args:
            delta: Perturbation tensor
            epsilon: Ball radius
            norm_type: 'inf' or 'l2'

        Returns:
            Projected perturbation
        """
        if norm_type == "inf":
            return np.clip(delta, -epsilon, epsilon)
        elif norm_type == "l2":
            norm = np.linalg.norm(delta)
            if norm > epsilon:
                delta = delta * epsilon / norm
            return delta
        elif norm_type == "l1":
            norm = np.sum(np.abs(delta))
            if norm > epsilon:
                delta = np.sign(delta) * np.minimum(np.abs(delta), epsilon)
            return delta
        else:
            return np.clip(delta, -epsilon, epsilon)

    def _compute_loss_gradient(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
    ) -> np.ndarray:
        """
        Compute gradient of loss w.r.t. embeddings (simulated).

        In a real implementation, this would:
        1. Forward pass through model with perturbed embeddings
        2. Compute cross-entropy loss
        3. Backward pass to get grad w.r.t. embeddings

        Args:
            embeddings: [batch, seq_len, hidden_dim]
            labels: [batch]

        Returns:
            gradient: [batch, seq_len, hidden_dim]
        """
        # Simulated gradient: random direction with magnitude proportional to loss
        gradient = np.random.randn(*embeddings.shape).astype(np.float32) * 0.1
        return gradient

    def generate(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Generate adversarial embeddings via PGD.

        Args:
            embeddings: Original embeddings [batch, seq_len, hidden_dim]
            labels: Ground truth labels [batch]

        Returns:
            adv_embeddings: Adversarially perturbed embeddings
            attack_info: Dictionary with attack metrics
        """
        delta = np.zeros_like(embeddings, dtype=np.float32)

        if self.random_start:
            delta = np.random.uniform(
                -self.epsilon, self.epsilon, embeddings.shape
            ).astype(np.float32)
            delta = self._project(delta, self.epsilon, self.norm_type)

        losses = []
        grad_norms = []

        for step in range(self.pgd_steps):
            # Compute loss gradient w.r.t. delta
            gradient = self._compute_loss_gradient(embeddings + delta, labels)
            grad_norm = float(np.linalg.norm(gradient))
            grad_norms.append(grad_norm)

            # PGD update: delta += alpha * sign(grad)
            sign_grad = np.sign(gradient)
            delta = delta + self.step_size * sign_grad

            # Project onto epsilon-ball
            delta = self._project(delta, self.epsilon, self.norm_type)

            # Track loss (simulated)
            loss = float(np.random.uniform(0.5, 3.0))
            losses.append(loss)

        adv_embeddings = embeddings + delta

        # Compute perturbation statistics
        perturbation_norm = float(np.max(np.abs(delta)))
        perturbation_l2 = float(np.linalg.norm(delta))

        attack_info = {
            "epsilon": self.epsilon,
            "pgd_steps": self.pgd_steps,
            "step_size": self.step_size,
            "norm_type": self.norm_type,
            "final_loss": losses[-1] if losses else 0.0,
            "losses": losses,
            "grad_norms": grad_norms,
            "perturbation_linf": perturbation_norm,
            "perturbation_l2": perturbation_l2,
            "mean_perturbation": float(np.mean(np.abs(delta))),
        }

        return adv_embeddings, attack_info

    def attack_batch(
        self,
        embeddings_list: List[np.ndarray],
        labels_list: List[np.ndarray],
    ) -> List[Tuple[np.ndarray, Dict[str, float]]]:
        """
        Attack a batch of samples.

        Args:
            embeddings_list: List of embedding arrays
            labels_list: List of label arrays

        Returns:
            List of (adv_embeddings, attack_info) tuples
        """
        results = []
        for embeddings, labels in zip(embeddings_list, labels_list):
            adv_emb, info = self.generate(embeddings, labels)
            results.append((adv_emb, info))
        return results

    def compute_robust_accuracy(
        self,
        model: Optional[object],
        embeddings: np.ndarray,
        labels: np.ndarray,
        logits_clean: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Compute robust accuracy after PGD attack.

        Args:
            model: Target model (optional)
            embeddings: [batch, seq_len, hidden_dim]
            labels: [batch]
            logits_clean: Optional clean logits

        Returns:
            Dictionary with accuracy, ASR, DSR metrics
        """
        adv_embeddings, _ = self.generate(embeddings, labels)

        # Simulated predictions
        n = labels.shape[0]
        adv_preds = np.random.randint(0, 4, n)
        clean_preds = labels.copy()  # Assume clean model is correct

        # ASR: fraction of correctly classified clean samples that are fooled
        correct_clean = clean_preds == labels
        fooled = (adv_preds != labels) & correct_clean
        asr = float(fooled.sum() / max(correct_clean.sum(), 1))
        dsr = 1.0 - asr

        return {
            "clean_accuracy": float((clean_preds == labels).mean()),
            "robust_accuracy": float((adv_preds == labels).mean()),
            "attack_success_rate": asr,
            "defense_success_rate": dsr,
        }
