"""
Federated training and aggregation testing suite.

Tests the complete federated learning pipeline:
1. Client state management
2. Local training simulation
3. Krum and Multi-Krum aggregation
4. Byzantine fault tolerance
5. Round history tracking

Run with: python -m pytest tests/test_federated_training.py -v
"""

import sys
import os
import unittest
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.training.federated_trainer import FederatedConfig, ClientState, FederatedTrainer


class TestFederatedConfig(unittest.TestCase):
    """Test federated configuration dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = FederatedConfig()
        self.assertEqual(config.num_clients, 3)
        self.assertEqual(config.rounds, 50)
        self.assertEqual(config.local_epochs, 3)
        self.assertEqual(config.krum_f, 1)
        self.assertEqual(config.min_participants, 3)

    def test_custom_config(self):
        """Test custom configuration values."""
        config = FederatedConfig(
            num_clients=10,
            rounds=100,
            krum_f=2,
            learning_rate=1e-3,
        )
        self.assertEqual(config.num_clients, 10)
        self.assertEqual(config.rounds, 100)
        self.assertEqual(config.krum_f, 2)
        self.assertEqual(config.learning_rate, 1e-3)


class TestClientState(unittest.TestCase):
    """Test client state management."""

    def test_initial_state(self):
        """Test initial client state."""
        client = ClientState(client_id="test_client")
        self.assertEqual(client.client_id, "test_client")
        self.assertTrue(client.is_active)
        self.assertFalse(client.is_byzantine)
        self.assertEqual(client.local_round, 0)
        self.assertEqual(client.num_samples, 0)

    def test_state_updates(self):
        """Test client state updates."""
        client = ClientState(client_id="c1", num_samples=1000)
        client.local_round = 5
        client.last_update_norm = 0.5
        client.training_loss = 0.3
        self.assertEqual(client.local_round, 5)
        self.assertEqual(client.last_update_norm, 0.5)
        self.assertEqual(client.training_loss, 0.3)


class TestKrumAggregation(unittest.TestCase):
    """Test Krum aggregation algorithm."""

    def setUp(self):
        self.config = FederatedConfig(num_clients=5, krum_f=1)
        self.trainer = FederatedTrainer(config=self.config)

    def test_krum_selects_nearest(self):
        """Test Krum selects update closest to majority."""
        # Create 4 similar updates and 1 outlier
        base = np.ones(10) * 0.5
        updates = [
            base + np.random.randn(10) * 0.01,
            base + np.random.randn(10) * 0.01,
            base + np.random.randn(10) * 0.01,
            base + np.random.randn(10) * 0.01,
            np.random.randn(10) * 5.0,  # Outlier
        ]
        aggregated = self.trainer.krum_aggregate(updates)
        # Aggregated should be close to base, not outlier
        dist_to_base = np.linalg.norm(aggregated - base)
        dist_to_outlier = np.linalg.norm(aggregated - updates[4])
        self.assertLess(dist_to_base, dist_to_outlier)

    def test_krum_with_fewer_updates(self):
        """Test Krum falls back to mean with insufficient updates."""
        updates = [np.random.randn(10) for _ in range(2)]
        # With only 2 updates and f=1, need 2*1+1=3, so fallback to mean
        aggregated = self.trainer.krum_aggregate(updates)
        expected_mean = np.mean(updates, axis=0)
        np.testing.assert_array_almost_equal(aggregated, expected_mean)

    def test_multi_krum_average(self):
        """Test Multi-Krum averages top-m selections."""
        updates = [np.random.randn(10) * 0.1 for _ in range(5)]
        # Make one an outlier
        updates[4] = np.random.randn(10) * 5.0
        aggregated = self.trainer.multi_krum_aggregate(updates, m=2)
        self.assertEqual(aggregated.shape, (10,))

    def test_krum_tolerance_assertion(self):
        """Test Krum validates Byzantine tolerance."""
        with self.assertRaises(AssertionError):
            # 3 clients with f=2 requires n >= 2*f+1 = 5
            updates = [np.random.randn(10) for _ in range(3)]
            trainer = FederatedTrainer(config=FederatedConfig(num_clients=3, krum_f=2))
            trainer.krum_aggregate(updates)


class TestFederatedTrainingLoop(unittest.TestCase):
    """Test complete federated training loop."""

    def setUp(self):
        self.config = FederatedConfig(num_clients=5, rounds=10, krum_f=1)
        self.trainer = FederatedTrainer(config=self.config)

    def test_client_initialization(self):
        """Test client initialization."""
        self.assertEqual(len(self.trainer.clients), 5)
        for i, client in enumerate(self.trainer.clients):
            self.assertEqual(client.client_id, f"client_{i}")
            self.assertTrue(client.is_active)
            self.assertGreater(client.num_samples, 0)

    def test_single_round(self):
        """Test single federated round execution."""
        result = self.trainer.run_round(round_num=0)
        self.assertEqual(result["round"], 0)
        self.assertIn("active_clients", result)
        self.assertIn("avg_loss", result)
        self.assertIn("aggregated_norm", result)
        self.assertGreaterEqual(result["num_participants"], 1)

    def test_byzantine_client_handling(self):
        """Test training with Byzantine clients."""
        self.trainer.mark_byzantine("client_2")
        result = self.trainer.run_round(round_num=0)
        # Byzantine client's update should be filtered by Krum
        self.assertIn("avg_loss", result)

    def test_client_deactivation(self):
        """Test deactivating clients."""
        self.trainer.set_client_active("client_0", False)
        result = self.trainer.run_round(round_num=0)
        self.assertNotIn("client_0", result["active_clients"])
        self.assertLess(result["num_participants"], 5)

    def test_full_training(self):
        """Test complete federated training run."""
        result = self.trainer.run_federated_training(num_rounds=5)
        self.assertEqual(result["total_rounds"], 5)
        self.assertIn("loss_history", result)
        self.assertEqual(len(result["loss_history"]), 5)
        self.assertIn("elapsed_time", result)
        self.assertGreaterEqual(result["elapsed_time"], 0.0)

    def test_round_history_tracking(self):
        """Test round history is properly tracked."""
        for i in range(3):
            self.trainer.run_round(round_num=i)
        self.assertEqual(len(self.trainer.round_history), 3)
        for i, rh in enumerate(self.trainer.round_history):
            self.assertEqual(rh["round"], i)

    def test_global_params_evolution(self):
        """Test global parameters evolve across rounds."""
        initial_norm = np.linalg.norm(self.trainer.global_params) if self.trainer.global_params is not None else 0
        for i in range(5):
            self.trainer.run_round(round_num=i)
        final_norm = np.linalg.norm(self.trainer.global_params)
        # Parameters should have been updated
        self.assertNotEqual(initial_norm, final_norm)


class TestByzantineRobustness(unittest.TestCase):
    """Test Byzantine fault tolerance properties."""

    def test_krum_with_half_byzantine(self):
        """Test Krum with maximum tolerable Byzantine clients."""
        config = FederatedConfig(num_clients=7, krum_f=2)
        trainer = FederatedTrainer(config=config)
        # Mark 2 clients as Byzantine (tolerable for n=7, f=2)
        trainer.mark_byzantine("client_0")
        trainer.mark_byzantine("client_1")

        result = trainer.run_round(round_num=0)
        self.assertIn("avg_loss", result)
        # Loss should be reasonable (not poisoned)
        self.assertLess(result["avg_loss"], 50.0)

    def test_krum_exceed_tolerance(self):
        """Test behavior when Byzantine clients exceed tolerance."""
        config = FederatedConfig(num_clients=5, krum_f=1)
        trainer = FederatedTrainer(config=config)
        # Mark 2 as Byzantine (exceeds f=1 tolerance)
        trainer.mark_byzantine("client_0")
        trainer.mark_byzantine("client_1")

        # Krum can still run but may struggle
        result = trainer.run_round(round_num=0)
        self.assertIn("avg_loss", result)

    def test_aggregation_with_all_honest(self):
        """Test aggregation with all honest clients."""
        config = FederatedConfig(num_clients=5, krum_f=1)
        trainer = FederatedTrainer(config=config)
        # All honest - Krum should select reasonable update
        updates = [np.random.randn(100) * 0.01 for _ in range(5)]
        aggregated = trainer.krum_aggregate(updates)
        # Should be close to the cluster center
        mean_update = np.mean(updates, axis=0)
        dist_to_mean = np.linalg.norm(aggregated - mean_update)
        # Krum selection should not be too far from mean
        max_dist = max(np.linalg.norm(u - mean_update) for u in updates)
        self.assertLessEqual(dist_to_mean, max_dist + 1e-5)


if __name__ == "__main__":
    unittest.main()
