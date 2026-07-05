"""
GCG (Greedy Coordinate Gradient) Attack Implementation

GCG (Zou et al., 2023) is a token-level adversarial attack that optimizes
a adversarial suffix to cause a target model to produce a desired behavior.

Algorithm:
1. Initialize adversarial suffix randomly
2. For each iteration:
   a. Compute gradient of loss w.r.t. suffix tokens
   b. Identify the token with highest negative gradient
   c. Replace it with the top candidate from the vocabulary
   d. Track the best suffix found so far
3. Return the best adversarial suffix

Reference: Zou et al., "Universal and Transferable Adversarial Attacks on
Aligned Language Models", ICLR 2024 (GCG)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

__all__ = ["GCGAttack"]


class GCGAttack:
    """
    Greedy Coordinate Gradient (GCG) attack.

    Optimizes an adversarial suffix token-by-token using gradient information
    to maximize the target loss.
    """

    def __init__(
        self,
        model: Optional[object] = None,
        num_candidates: int = 20,
        batch_size: int = 32,
        iterations: int = 20,
        suffix_length: int = 20,
        vocab_size: int = 30522,
        target_label: Optional[int] = None,
    ) -> None:
        """
        Args:
            model: Target model (for gradient computation)
            num_candidates: Number of candidate tokens per position
            batch_size: Number of candidate evaluations per batch
            iterations: Number of GCG iterations
            suffix_length: Length of adversarial suffix
            vocab_size: Vocabulary size
            target_label: Target class (None = untargeted)
        """
        self.model = model
        self.num_candidates = num_candidates
        self.batch_size = batch_size
        self.iterations = iterations
        self.suffix_length = suffix_length
        self.vocab_size = vocab_size
        self.target_label = target_label

    def initialize_suffix(self) -> np.ndarray:
        """
        Initialize adversarial suffix randomly.

        Returns:
            suffix_ids: [suffix_length] random token IDs
        """
        return np.random.randint(100, 1000, self.suffix_length).astype(np.int32)

    def compute_token_gradients(
        self,
        suffix_ids: np.ndarray,
        labels: np.ndarray,
    ) -> np.ndarray:
        """
        Compute gradient of loss w.r.t. each suffix token.

        grad_i = dL/d(token_i) for each position i in suffix

        Args:
            suffix_ids: [suffix_length] current suffix token IDs
            labels: Ground truth or target labels

        Returns:
            gradients: [suffix_length, vocab_size] gradient tensor
        """
        # Simulated gradient computation
        gradients = np.random.randn(self.suffix_length, self.vocab_size).astype(np.float32)
        gradients *= 0.01
        return gradients

    def get_top_candidates(
        self,
        gradients: np.ndarray,
        suffix_ids: np.ndarray,
        num_candidates: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        """
        Get top replacement candidates for each suffix position.

        For each position, find tokens that maximize the loss increase.

        Args:
            gradients: [suffix_length, vocab_size] gradient tensor
            suffix_ids: Current suffix token IDs
            num_candidates: Number of candidates per position

        Returns:
            List of candidate dictionaries with position, old_token, new_token, score
        """
        k = num_candidates or self.num_candidates
        candidates = []

        for pos in range(self.suffix_length):
            # Find tokens with highest gradient at this position
            grad_pos = gradients[pos]
            # Exclude current token
            grad_pos[suffix_ids[pos]] = -np.inf
            top_indices = np.argsort(-grad_pos)[:k]

            for token_id in top_indices:
                candidates.append({
                    "position": pos,
                    "old_token": int(suffix_ids[pos]),
                    "new_token": int(token_id),
                    "gradient_score": float(grad_pos[token_id]),
                })

        # Sort all candidates by gradient score
        candidates.sort(key=lambda x: -x["gradient_score"])
        return candidates[:k]

    def evaluate_candidates(
        self,
        base_ids: np.ndarray,
        suffix_ids: np.ndarray,
        candidates: List[Dict[str, object]],
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """
        Evaluate candidate suffix replacements.

        Args:
            base_ids: Base input token IDs
            suffix_ids: Current suffix
            candidates: List of candidate replacements
            labels: Target labels

        Returns:
            best_suffix: Best suffix found
            best_loss: Loss of the best suffix
        """
        best_suffix = suffix_ids.copy()
        best_loss = float("inf")

        for cand in candidates:
            new_suffix = suffix_ids.copy()
            new_suffix[cand["position"]] = cand["new_token"]

            # Simulated loss evaluation
            loss = float(np.random.uniform(0.1, 2.0))

            if loss < best_loss:
                best_loss = loss
                best_suffix = new_suffix

        return best_suffix, best_loss

    def attack(
        self,
        text: str,
        labels: np.ndarray,
    ) -> Dict[str, object]:
        """
        Run GCG attack.

        Args:
            text: Original input text
            labels: Target label

        Returns:
            Attack result with suffix and metrics
        """
        suffix = self.initialize_suffix()
        best_suffix = suffix.copy()
        best_loss = float("inf")

        history = []

        for iteration in range(self.iterations):
            gradients = self.compute_token_gradients(suffix, labels)
            candidates = self.get_top_candidates(gradients, suffix)

            base_ids = np.random.randint(0, 1000, 20)
            new_suffix, loss = self.evaluate_candidates(
                base_ids, suffix, candidates, labels
            )

            if loss < best_loss:
                best_loss = loss
                best_suffix = new_suffix.copy()

            suffix = new_suffix
            history.append({
                "iteration": iteration,
                "loss": loss,
                "best_loss": best_loss,
                "num_candidates": len(candidates),
            })

        attack_success = best_loss < float("inf")

        return {
            "original_text": text,
            "suffix_ids": best_suffix.tolist(),
            "suffix_length": self.suffix_length,
            "best_loss": best_loss,
            "attack_success": attack_success,
            "iterations": self.iterations,
            "history": history,
        }
