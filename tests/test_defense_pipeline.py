"""
End-to-end defense pipeline testing for AdaDef.

Tests the complete defense workflow:
1. AA-LoRA model initialization and training step
2. SDA-HI multi-exit inference and routing
3. CECDS scheduling and resource allocation
4. TOMA threat detection and adaptation
5. Full integration across components

Run with: python -m pytest tests/test_defense_pipeline.py -v
"""

import sys
import os
import unittest
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.models.aalora import (
    LoRALinear, AALoRAModel, PGDEmbeddingAttacker,
    KrumAggregator, AALoRATrainer, FederatedAALoRA
)
from src.models.multi_exit_model import (
    ThreatEstimatorHead, ExitClassifier, MultiExitBERTModel,
    MultiExitInferenceRouter, SDAHITrainer
)
from src.models.cecds import (
    StackelbergScheduler, BandwidthConstrainedScheduler, CECDSOptimizer
)
from src.models.toma import (
    ExperienceReplayBuffer, MAMLMetaLearner, AdaptationTrigger,
    ThreatAwareOCSVM, TOMAAgent
)
from src.models.threat_detector import (
    OCSVMThreatDetector, SlidingWindowDetector
)


class TestAALoRAComponent(unittest.TestCase):
    """Test AA-LoRA (C1) components."""

    def test_lora_linear_shape(self):
        """Test LoRA linear layer output shape."""
        layer = LoRALinear(in_features=768, out_features=4, rank=16)
        x = np.random.randn(2, 768).astype(np.float32)
        out = layer.forward(x)
        self.assertEqual(out.shape, (2, 4))

    def test_lora_param_norm(self):
        """Test LoRA parameter norm computation."""
        layer = LoRALinear(in_features=128, out_features=4, rank=8)
        norm = layer.lora_param_norm()
        self.assertIsInstance(norm, (float, np.floating))
        self.assertGreaterEqual(norm, 0.0)

    def test_pgd_attacker_bounds(self):
        """Test PGD perturbation stays bounded."""
        attacker = PGDEmbeddingAttacker(epsilon=0.1, pgd_steps=3)
        embeddings = np.random.randn(2, 10, 768).astype(np.float32)
        labels = np.array([0, 1])
        adv = attacker.generate(None, embeddings, labels)
        delta = adv - embeddings
        self.assertLessEqual(np.max(np.abs(delta)), 0.1 + 1e-5)

    def test_krum_aggregation(self):
        """Test Krum aggregation selects one update."""
        krum = KrumAggregator(num_clients=5, byzantine_tolerance=1)
        updates = [np.random.randn(100) for _ in range(5)]
        aggregated = krum.aggregate(updates)
        self.assertEqual(aggregated.shape, (100,))
        # Krum should select one of the existing updates
        is_existing = any(np.allclose(aggregated, u) for u in updates)
        self.assertTrue(is_existing)

    def test_krum_multi_select(self):
        """Test Multi-Krum aggregation."""
        krum = KrumAggregator(num_clients=5, byzantine_tolerance=1)
        updates = [np.random.randn(100) for _ in range(5)]
        aggregated = krum.multi_krum(updates, m=2)
        self.assertEqual(aggregated.shape, (100,))

    def test_federated_round(self):
        """Test federated training round execution."""
        fed = FederatedAALoRA(num_clients=3, local_epochs=1)
        client_data = [np.random.randn(50, 768) for _ in range(3)]
        client_labels = [np.random.randint(0, 4, 50) for _ in range(3)]
        result = fed.simulate_round(client_data, client_labels)
        self.assertIn("aggregated_norm", result)
        self.assertIn("client_losses", result)


class TestSDAHIComponent(unittest.TestCase):
    """Test SDA-HI (C2) components."""

    def test_threat_estimator_shape(self):
        """Test threat estimator output shape."""
        head = ThreatEstimatorHead(input_dim=768, hidden_dim=64, num_layers=2)
        hidden_states = np.random.randn(4, 20, 768).astype(np.float32)
        attention_mask = np.ones((4, 20))
        scores = head.forward_numpy(hidden_states, attention_mask)
        self.assertEqual(scores.shape, (4, 1))
        self.assertTrue(np.all((scores >= 0) & (scores <= 1)))

    def test_exit_classifier_shape(self):
        """Test exit classifier output shape."""
        classifier = ExitClassifier(input_dim=768, num_labels=4)
        hidden_states = np.random.randn(2, 20, 768).astype(np.float32)
        logits = classifier.forward(hidden_states)
        self.assertEqual(logits.shape, (2, 4))

    def test_router_low_threat(self):
        """Test router selects shallow exit for low threat."""
        router = MultiExitInferenceRouter(exit_layers=[4, 8, 12])
        k_star = router.select_exit(threat_score=0.1)
        self.assertEqual(k_star, 4)

    def test_router_high_threat(self):
        """Test router selects deep exit for high threat."""
        router = MultiExitInferenceRouter(exit_layers=[4, 8, 12])
        k_star = router.select_exit(threat_score=0.9)
        self.assertEqual(k_star, 12)

    def test_router_medium_threat(self):
        """Test router selects intermediate exit for medium threat."""
        router = MultiExitInferenceRouter(exit_layers=[4, 8, 12])
        k_star = router.select_exit(threat_score=0.5)
        self.assertIn(k_star, [4, 8, 12])

    def test_average_exit_depth(self):
        """Test average exit depth computation."""
        router = MultiExitInferenceRouter(exit_layers=[4, 8, 12])
        threat_scores = [0.1, 0.9, 0.5, 0.2]
        avg_depth = router.compute_average_exit_depth(threat_scores)
        self.assertGreaterEqual(avg_depth, 4.0)
        self.assertLessEqual(avg_depth, 12.0)

    def test_exit_distribution(self):
        """Test exit distribution computation."""
        router = MultiExitInferenceRouter(exit_layers=[4, 8, 12])
        threat_scores = [0.1, 0.1, 0.9, 0.9, 0.5]
        dist = router.compute_exit_distribution(threat_scores)
        self.assertEqual(sum(dist.values()), 5)
        self.assertIn(4, dist)
        self.assertIn(8, dist)
        self.assertIn(12, dist)


class TestCECDSComponent(unittest.TestCase):
    """Test CECDS (C3) components."""

    def test_stackelberg_spne(self):
        """Test SPNE computation returns valid allocations."""
        scheduler = StackelbergScheduler(num_nodes=3)
        alpha, beta, utility = scheduler.solve_spne(max_iter=10)
        self.assertEqual(len(alpha), 3)
        self.assertEqual(len(beta), 3)
        # Alpha should sum to 1 (simplex constraint)
        np.testing.assert_almost_equal(np.sum(alpha), 1.0, decimal=5)
        # All values should be non-negative
        self.assertTrue(np.all(alpha >= 0))
        self.assertTrue(np.all(beta >= 0))

    def test_follower_best_response(self):
        """Test follower best response is non-negative."""
        scheduler = StackelbergScheduler(num_nodes=3)
        alpha = np.array([0.3, 0.4, 0.3])
        beta = scheduler.follower_best_response(alpha)
        self.assertEqual(len(beta), 3)
        self.assertTrue(np.all(beta >= 0))

    def test_online_scheduling(self):
        """Test online scheduling update."""
        scheduler = StackelbergScheduler(num_nodes=3)
        alpha_prev = np.ones(3) / 3
        alpha_new, beta_new = scheduler.schedule_online(
            current_threat_level=0.7,
            current_loads=np.array([0.3, 0.5, 0.2]),
            alpha_prev=alpha_prev,
        )
        self.assertEqual(len(alpha_new), 3)
        np.testing.assert_almost_equal(np.sum(alpha_new), 1.0, decimal=5)

    def test_bandwidth_optimizer(self):
        """Test bandwidth-constrained optimization."""
        optimizer = BandwidthConstrainedScheduler(num_nodes=3, bandwidth_budget=50.0)
        result = optimizer.optimize_allocation(threat_levels=np.array([0.3, 0.5, 0.2]))
        self.assertIn("offload_ratios", result)
        self.assertIn("bandwidth_allocation", result)
        self.assertIn("total_latency", result)
        # Bandwidth constraint should be satisfied
        total_bw = np.sum(result["bandwidth_allocation"])
        self.assertLessEqual(total_bw, 50.0 + 1e-3)

    def test_cecds_optimizer_lifecycle(self):
        """Test full CECDS optimizer lifecycle."""
        optimizer = CECDSOptimizer(num_nodes=3, bandwidth_budget=100.0)
        alpha, beta = optimizer.initialize()
        self.assertEqual(len(alpha), 3)
        self.assertEqual(len(beta), 3)

        update = optimizer.update(threat_level=0.6, node_loads=np.array([0.4, 0.5, 0.3]))
        self.assertIn("alpha", update)
        self.assertIn("beta", update)

        bw_result = optimizer.optimize_bandwidth(threat_levels=np.array([0.5, 0.5, 0.5]))
        self.assertIn("bandwidth_allocation", bw_result)


class TestTOMAComponent(unittest.TestCase):
    """Test TOMA (C4) components."""

    def test_replay_buffer(self):
        """Test experience replay buffer operations."""
        buffer = ExperienceReplayBuffer(capacity=100)
        for i in range(150):
            buffer.push({"x": np.random.randn(10), "y": i % 4, "threat_level": 0.3})
        self.assertEqual(len(buffer), 100)  # Should not exceed capacity
        samples = buffer.sample(batch_size=32)
        self.assertEqual(len(samples), 32)

    def test_replay_buffer_stratified(self):
        """Test stratified sampling."""
        buffer = ExperienceReplayBuffer(capacity=200)
        for i in range(200):
            buffer.push({"x": np.random.randn(10), "y": i % 4,
                        "threat_level": (i % 10) / 10.0})
        samples = buffer.sample_stratified(batch_size=20, bins=5)
        self.assertGreaterEqual(len(samples), 5)

    def test_maml_inner_loop(self):
        """Test MAML inner loop adaptation."""
        maml = MAMLMetaLearner(inner_lr=0.01, inner_steps=3)
        params = {"weight": np.random.randn(10, 4) * 0.1}
        support_x = np.random.randn(20, 10)
        support_y = np.random.randint(0, 4, 20)
        adapted = maml.inner_loop(params, support_x, support_y)
        self.assertIn("weight", adapted)
        self.assertEqual(adapted["weight"].shape, (10, 4))

    def test_adaptation_trigger(self):
        """Test adaptation trigger firing."""
        trigger = AdaptationTrigger(window_size=20, threshold=0.15, min_samples=10)
        # Fill window with benign samples
        for _ in range(20):
            trigger.update(is_threat=False, distance=0.05)
        self.assertFalse(trigger.should_adapt())

        # Now fill with threats
        trigger.reset()
        for _ in range(20):
            trigger.update(is_threat=True, distance=0.3)
        self.assertTrue(trigger.should_adapt())

    def test_ocsvm_detector(self):
        """Test OCSVM threat detector."""
        detector = ThreatAwareOCSVM(feature_dim=10, nu=0.1)
        # Train on normal data
        normal_features = np.random.randn(100, 10)
        detector.fit(normal_features)
        self.assertTrue(detector.is_trained)
        # Predict on normal should be mostly 1
        preds = detector.predict(normal_features)
        normal_ratio = np.mean(preds == 1)
        self.assertGreater(normal_ratio, 0.8)

    def test_toma_agent_adaptation(self):
        """Test TOMA agent adaptation workflow."""
        agent = TOMAAgent(inner_lr=0.01, replay_buffer_size=50)
        agent.initialize_meta_params(feature_dim=10, num_labels=4)

        # Simulate threat detection
        features = np.random.randn(10)
        should_adapt, distance, threat_ratio = agent.detect_and_trigger(features)
        self.assertIsInstance(should_adapt, bool)
        self.assertIsInstance(distance, float)

        # Simulate adaptation
        new_samples = [
            {"x": np.random.randn(10), "y": 1},
            {"x": np.random.randn(10), "y": 2},
        ]
        metrics = agent.adapt(new_samples, adaptation_steps=3)
        self.assertIn("final_loss", metrics)
        self.assertIn("adaptation_steps", metrics)


class TestIntegrationWorkflow(unittest.TestCase):
    """Test integrated workflow across components."""

    def test_threat_to_routing_pipeline(self):
        """Test threat detection -> exit routing pipeline."""
        # Step 1: Detect threat with OCSVM
        detector = ThreatAwareOCSVM(feature_dim=768, nu=0.1)
        normal_data = np.random.randn(50, 768)
        detector.fit(normal_data)

        # Step 2: Get threat score
        test_features = np.random.randn(1, 768)
        is_threat = detector.is_threat(test_features[0])
        distance = detector.compute_distance(test_features)
        threat_score = 0.8 if is_threat else 0.2

        # Step 3: Route through SDA-HI
        router = MultiExitInferenceRouter(exit_layers=[4, 8, 12])
        k_star = router.select_exit(threat_score)

        # Verify routing makes sense
        if threat_score > 0.7:
            self.assertEqual(k_star, 12)
        elif threat_score < 0.3:
            self.assertEqual(k_star, 4)

    def test_federated_with_krum(self):
        """Test federated training with Krum aggregation."""
        # Simulate 5 clients, 1 Byzantine
        trainer = FederatedAALoRA(num_clients=5, byzantine_tolerance=1)
        updates = [np.random.randn(100) * 0.01 for _ in range(5)]
        # Make one update an outlier (Byzantine)
        updates[2] = np.random.randn(100) * 2.0
        aggregated = trainer.krum_aggregate(updates)
        # Krum should reject the outlier
        outlier_norm = np.linalg.norm(updates[2])
        agg_norm = np.linalg.norm(aggregated)
        self.assertLess(agg_norm, outlier_norm)

    def test_scheduling_under_load(self):
        """Test CECDS scheduling under varying load."""
        optimizer = CECDSOptimizer(num_nodes=3, bandwidth_budget=100.0)
        optimizer.initialize()

        # Simulate increasing threat
        for threat_level in [0.1, 0.3, 0.5, 0.7, 0.9]:
            result = optimizer.update(
                threat_level=threat_level,
                node_loads=np.array([0.3, 0.4, 0.3])
            )
            self.assertIn("alpha", result)
            np.testing.assert_almost_equal(np.sum(result["alpha"]), 1.0, decimal=5)


if __name__ == "__main__":
    unittest.main()
