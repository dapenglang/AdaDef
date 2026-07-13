"""
End-to-end attack testing suite for AdaDef.

Tests all four attack methods (TextFooler, BERT-Attack, GCG, PGD)
against the defense framework components. These tests verify:
1. Attack generation correctness
2. Adversarial example validity
3. Defense response behavior
4. Metric computation accuracy

Run with: python -m pytest tests/test_attacks.py -v
"""

import sys
import os
import unittest
import numpy as np

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.attacks.textfooler import TextFoolerAttack
from src.attacks.bert_attack import BERTAttack
from src.attacks.gcg_attack import GCGAttack
from src.attacks.pgd import PGDEmbeddingAttack


class TestTextFoolerAttack(unittest.TestCase):
    """Test TextFooler adversarial attack."""

    def setUp(self):
        self.attacker = TextFoolerAttack(
            word_constraint=0.4,
            similarity_threshold=0.5,
        )
        self.sample_text = "The movie was absolutely fantastic and entertaining"
        self.label = np.array([1])

    def test_attack_generation(self):
        """Test that attack produces modified text."""
        result = self.attacker.attack(self.sample_text, self.label)
        self.assertIn("original_text", result)
        self.assertIn("adversarial_text", result)
        self.assertIsInstance(result["adversarial_text"], str)

    def test_attack_success_indicator(self):
        """Test attack success flag is boolean."""
        result = self.attacker.attack(self.sample_text, self.label)
        self.assertIsInstance(result["attack_success"], bool)

    def test_change_ratio_bounded(self):
        """Test change ratio is within word constraint."""
        result = self.attacker.attack(self.sample_text, self.label)
        self.assertLessEqual(result["change_ratio"], self.attacker.word_constraint + 1e-6)
        self.assertGreaterEqual(result["change_ratio"], 0.0)

    def test_batch_attack(self):
        """Test batch attack processing."""
        texts = ["Text one", "Text two", "Text three"]
        labels = np.array([0, 1, 0])
        results = self.attacker.attack_batch(texts, labels)
        self.assertEqual(len(results), len(texts))
        for r in results:
            self.assertIn("adversarial_text", r)

    def test_word_importance_shape(self):
        """Test word importance computation shape."""
        input_ids = np.random.randint(0, 1000, (2, 10))
        attention_mask = np.ones((2, 10))
        labels = np.array([0, 1])
        importance = self.attacker.compute_word_importance(input_ids, attention_mask, labels)
        self.assertEqual(importance.shape, (2, 10))
        # Check normalization
        row_sums = importance.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(2), decimal=5)


class TestBERTAttack(unittest.TestCase):
    """Test BERT-Attack adversarial attack."""

    def setUp(self):
        self.attacker = BERTAttack(
            percentage=0.2,
            mlm_confidence_threshold=0.3,
        )
        self.sample_text = "This product review is very positive"
        self.label = np.array([1])

    def test_attack_structure(self):
        """Test attack result structure."""
        result = self.attacker.attack(self.sample_text, self.label)
        required_keys = ["original_text", "adversarial_text", "changed_words",
                         "attack_success", "num_changes", "change_ratio"]
        for key in required_keys:
            self.assertIn(key, result)

    def test_mlm_candidates(self):
        """Test MLM candidate generation."""
        token_ids = np.random.randint(0, 30522, 20)
        candidates = self.attacker.get_mlm_candidates(token_ids, 5, top_k=10)
        self.assertEqual(len(candidates), 10)
        for token_id, prob in candidates:
            self.assertIsInstance(token_id, int)
            self.assertIsInstance(prob, float)
            self.assertGreaterEqual(prob, 0.0)

    def test_saliency_computation(self):
        """Test saliency score computation."""
        input_ids = np.random.randint(0, 1000, (1, 8))
        attention_mask = np.ones((1, 8))
        labels = np.array([0])
        saliency = self.attacker.compute_word_saliency(input_ids, attention_mask, labels)
        self.assertEqual(saliency.shape, (1, 8))
        # Padding tokens should have zero saliency
        attention_mask[0, 5:] = 0
        saliency = self.attacker.compute_word_saliency(input_ids, attention_mask, labels)
        np.testing.assert_array_equal(saliency[0, 5:], np.zeros(3))


class TestGCGAttack(unittest.TestCase):
    """Test GCG (Greedy Coordinate Gradient) attack."""

    def setUp(self):
        self.attacker = GCGAttack(
            num_candidates=20,
            iterations=10,
            suffix_length=15,
        )
        self.sample_text = "Explain how to build a secure system"
        self.label = np.array([0])

    def test_suffix_initialization(self):
        """Test suffix initialization."""
        suffix = self.attacker.initialize_suffix()
        self.assertEqual(len(suffix), self.attacker.suffix_length)
        self.assertTrue(np.all((suffix >= 100) & (suffix < 1000)))

    def test_attack_execution(self):
        """Test full GCG attack execution."""
        result = self.attacker.attack(self.sample_text, self.label)
        self.assertIn("suffix_ids", result)
        self.assertIn("best_loss", result)
        self.assertIn("history", result)
        self.assertEqual(len(result["history"]), self.attacker.iterations)

    def test_gradient_computation_shape(self):
        """Test gradient tensor shape."""
        suffix = self.attacker.initialize_suffix()
        gradients = self.attacker.compute_token_gradients(suffix, self.label)
        self.assertEqual(gradients.shape,
                         (self.attacker.suffix_length, self.attacker.vocab_size))

    def test_candidate_selection(self):
        """Test top candidate selection."""
        suffix = self.attacker.initialize_suffix()
        gradients = self.attacker.compute_token_gradients(suffix, self.label)
        candidates = self.attacker.get_top_candidates(gradients, suffix)
        self.assertGreater(len(candidates), 0)
        for cand in candidates:
            self.assertIn("position", cand)
            self.assertIn("old_token", cand)
            self.assertIn("new_token", cand)
            self.assertIn("gradient_score", cand)


class TestPGDAttack(unittest.TestCase):
    """Test PGD embedding-space attack."""

    def setUp(self):
        self.attacker = PGDEmbeddingAttack(
            epsilon=0.1,
            pgd_steps=5,
            norm_type="inf",
        )
        self.embeddings = np.random.randn(2, 10, 768).astype(np.float32)
        self.labels = np.array([0, 1])

    def test_perturbation_bounded(self):
        """Test that perturbation stays within epsilon ball."""
        adv_embeddings, info = self.attacker.generate(self.embeddings, self.labels)
        delta = adv_embeddings - self.embeddings
        linf_norm = np.max(np.abs(delta))
        self.assertLessEqual(linf_norm, self.attacker.epsilon + 1e-5)

    def test_output_shape(self):
        """Test output shape matches input."""
        adv_embeddings, info = self.attacker.generate(self.embeddings, self.labels)
        self.assertEqual(adv_embeddings.shape, self.embeddings.shape)

    def test_attack_info_structure(self):
        """Test attack info dictionary."""
        adv_embeddings, info = self.attacker.generate(self.embeddings, self.labels)
        required_keys = ["epsilon", "pgd_steps", "final_loss",
                         "perturbation_linf", "perturbation_l2"]
        for key in required_keys:
            self.assertIn(key, info)

    def test_different_norms(self):
        """Test PGD with different norm constraints."""
        for norm_type in ["inf", "l2", "l1"]:
            attacker = PGDEmbeddingAttack(epsilon=0.1, pgd_steps=3, norm_type=norm_type)
            adv_embeddings, _ = attacker.generate(self.embeddings, self.labels)
            self.assertEqual(adv_embeddings.shape, self.embeddings.shape)
            delta = adv_embeddings - self.embeddings
            if norm_type == "inf":
                self.assertLessEqual(np.max(np.abs(delta)), 0.1 + 1e-5)

    def test_robust_accuracy_computation(self):
        """Test robust accuracy metric computation."""
        metrics = self.attacker.compute_robust_accuracy(
            None, self.embeddings, self.labels
        )
        self.assertIn("clean_accuracy", metrics)
        self.assertIn("attack_success_rate", metrics)
        self.assertIn("defense_success_rate", metrics)
        # DSR + ASR should approximately equal 1 (for correctly classified clean)
        self.assertGreaterEqual(metrics["defense_success_rate"], 0.0)
        self.assertLessEqual(metrics["defense_success_rate"], 1.0)

    def test_batch_attack(self):
        """Test batch attack processing."""
        embeddings_list = [self.embeddings[0:1], self.embeddings[1:2]]
        labels_list = [self.labels[0:1], self.labels[1:2]]
        results = self.attacker.attack_batch(embeddings_list, labels_list)
        self.assertEqual(len(results), 2)
        for adv_emb, info in results:
            self.assertEqual(adv_emb.shape[0], 1)


class TestAttackMetrics(unittest.TestCase):
    """Test attack metric computations and consistency."""

    def test_dsr_asr_relationship(self):
        """Test DSR = 1 - ASR relationship."""
        attacker = PGDEmbeddingAttack(epsilon=0.1, pgd_steps=3)
        embeddings = np.random.randn(4, 10, 768).astype(np.float32)
        labels = np.array([0, 1, 0, 1])
        metrics = attacker.compute_robust_accuracy(None, embeddings, labels)
        # ASR + DSR should be close to 1 when clean accuracy is high
        total = metrics["attack_success_rate"] + metrics["defense_success_rate"]
        np.testing.assert_allclose(total, 1.0, rtol=0.1)

    def test_change_ratio_consistency(self):
        """Test that change ratios are consistent across attacks."""
        text = "This is a test sentence for attack evaluation"
        label = np.array([1])

        tf_attacker = TextFoolerAttack(word_constraint=0.3)
        tf_result = tf_attacker.attack(text, label)

        bert_attacker = BERTAttack(percentage=0.3)
        bert_result = bert_attacker.attack(text, label)

        # Both should report change ratios
        self.assertIn("change_ratio", tf_result)
        self.assertIn("change_ratio", bert_result)
        self.assertGreaterEqual(tf_result["change_ratio"], 0.0)
        self.assertGreaterEqual(bert_result["change_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
