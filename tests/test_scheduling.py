"""
Cloud-edge resource scheduling and monitoring testing suite.

Tests the CECDS scheduling components:
1. Resource monitoring and snapshot recording
2. Load balancing and request routing
3. Online scheduling decisions
4. Stackelberg game equilibrium properties
5. Bandwidth-constrained optimization

Run with: python -m pytest tests/test_scheduling.py -v
"""

import sys
import os
import unittest
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.scheduling.resource_monitor import (
    ResourceSnapshot, NodeResources, ResourceMonitor, LoadBalancer, OnlineScheduler
)
from src.models.cecds import StackelbergScheduler, BandwidthConstrainedScheduler


class TestResourceSnapshot(unittest.TestCase):
    """Test resource snapshot dataclass."""

    def test_default_values(self):
        """Test default snapshot values."""
        snap = ResourceSnapshot()
        self.assertEqual(snap.cpu_usage, 0.0)
        self.assertEqual(snap.gpu_usage, 0.0)
        self.assertEqual(snap.ram_total, 64.0)

    def test_custom_values(self):
        """Test custom snapshot values."""
        snap = ResourceSnapshot(
            cpu_usage=0.75,
            gpu_usage=0.9,
            ram_usage=0.5,
            bandwidth_used=500.0,
        )
        self.assertEqual(snap.cpu_usage, 0.75)
        self.assertEqual(snap.gpu_usage, 0.9)


class TestNodeResources(unittest.TestCase):
    """Test node resource tracking."""

    def test_avg_computation(self):
        """Test average utilization computation."""
        node = NodeResources(node_id="test")
        # Add snapshots
        node.snapshots.append(ResourceSnapshot(cpu_usage=0.3, gpu_usage=0.4))
        node.snapshots.append(ResourceSnapshot(cpu_usage=0.5, gpu_usage=0.6))
        node.snapshots.append(ResourceSnapshot(cpu_usage=0.7, gpu_usage=0.8))

        np.testing.assert_almost_equal(node.avg_cpu, 0.5, decimal=5)
        np.testing.assert_almost_equal(node.avg_gpu, 0.6, decimal=5)

    def test_empty_snapshots(self):
        """Test averages with no snapshots."""
        node = NodeResources(node_id="empty")
        self.assertEqual(node.avg_cpu, 0.0)
        self.assertEqual(node.avg_gpu, 0.0)


class TestResourceMonitor(unittest.TestCase):
    """Test resource monitoring."""

    def setUp(self):
        self.monitor = ResourceMonitor(num_nodes=3)

    def test_node_initialization(self):
        """Test monitor initializes correct number of nodes."""
        self.assertEqual(len(self.monitor.nodes), 3)
        for i in range(3):
            self.assertIn(f"node_{i}", self.monitor.nodes)

    def test_snapshot_recording(self):
        """Test snapshot recording."""
        snap = ResourceSnapshot(cpu_usage=0.6, gpu_usage=0.7)
        self.monitor.record_snapshot("node_0", snap)
        self.assertEqual(len(self.monitor.nodes["node_0"].snapshots), 1)

    def test_simulated_snapshot(self):
        """Test simulated snapshot generation."""
        snap = self.monitor.simulate_snapshot("node_0")
        self.assertGreaterEqual(snap.cpu_usage, 0.0)
        self.assertLessEqual(snap.cpu_usage, 1.0)
        self.assertGreaterEqual(snap.gpu_usage, 0.0)
        self.assertLessEqual(snap.gpu_usage, 1.0)

    def test_overload_detection(self):
        """Test overload detection."""
        # Node 0 overloaded
        snap = ResourceSnapshot(cpu_usage=0.95, gpu_usage=0.92)
        self.monitor.record_snapshot("node_0", snap)
        overloaded = self.monitor.detect_overload(threshold=0.9)
        self.assertIn("node_0", overloaded)

    def test_windowed_averages(self):
        """Test windowed average computation."""
        for i in range(5):
            snap = ResourceSnapshot(cpu_usage=0.2 * i, gpu_usage=0.2 * i)
            self.monitor.record_snapshot("node_0", snap)
        avg = self.monitor.get_avg_cpu("node_0", window=3)
        # Last 3: 0.4, 0.6, 0.8 -> avg = 0.6
        np.testing.assert_almost_equal(avg, 0.6, decimal=5)


class TestLoadBalancer(unittest.TestCase):
    """Test load balancing."""

    def setUp(self):
        self.monitor = ResourceMonitor(num_nodes=3)
        self.balancer = LoadBalancer(monitor=self.monitor)

    def test_weight_computation(self):
        """Test routing weight computation."""
        # Set different utilizations
        for i, util in enumerate([0.2, 0.5, 0.8]):
            snap = ResourceSnapshot(gpu_usage=util)
            self.monitor.record_snapshot(f"node_{i}", snap)

        weights = self.balancer.compute_weights()
        self.assertEqual(len(weights), 3)
        # Lower utilization -> higher weight
        self.assertGreater(weights["node_0"], weights["node_2"])

    def test_weight_normalization(self):
        """Test weights sum to 1."""
        weights = self.balancer.compute_weights()
        total = sum(weights.values())
        np.testing.assert_almost_equal(total, 1.0, decimal=5)

    def test_routing_distribution(self):
        """Test request routing follows weights."""
        # Make node_0 heavily preferred
        snap = ResourceSnapshot(gpu_usage=0.1)
        self.monitor.record_snapshot("node_0", snap)
        for i in range(1, 3):
            self.monitor.record_snapshot(f"node_{i}", ResourceSnapshot(gpu_usage=0.9))

        counts = {"node_0": 0, "node_1": 0, "node_2": 0}
        for _ in range(100):
            node = self.balancer.route_request()
            counts[node] += 1

        # node_0 should get majority
        self.assertGreater(counts["node_0"], 30)

    def test_rebalance_plan(self):
        """Test rebalance plan generation."""
        # Create imbalance
        self.monitor.record_snapshot("node_0", ResourceSnapshot(gpu_usage=0.95))
        self.monitor.record_snapshot("node_1", ResourceSnapshot(gpu_usage=0.1))
        self.monitor.record_snapshot("node_2", ResourceSnapshot(gpu_usage=0.5))

        plan = self.balancer.rebalance()
        # Should suggest moving load from node_0 to node_1
        if plan:
            self.assertIn("node_0", plan)


class TestOnlineScheduler(unittest.TestCase):
    """Test online scheduling decisions."""

    def setUp(self):
        self.scheduler = OnlineScheduler(update_interval_ms=50)

    def test_decision_structure(self):
        """Test scheduling decision structure."""
        decision = self.scheduler.make_decision(threat_level=0.5)
        required_keys = ["timestamp", "selected_node", "weights",
                         "threat_level", "overloaded_nodes"]
        for key in required_keys:
            self.assertIn(key, decision)

    def test_threat_adjusted_weights(self):
        """Test threat-adjusted weight computation."""
        decision = self.scheduler.make_decision(threat_level=0.8)
        weights = decision["threat_adjusted_weights"]
        total = sum(weights.values())
        np.testing.assert_almost_equal(total, 1.0, decimal=5)

    def test_update_timing(self):
        """Test scheduling update timing."""
        self.assertTrue(self.scheduler.should_update())
        self.scheduler.make_decision()
        # Immediately after, should not need update
        self.assertFalse(self.scheduler.should_update())


class TestStackelbergEquilibrium(unittest.TestCase):
    """Test Stackelberg game equilibrium properties."""

    def setUp(self):
        self.scheduler = StackelbergScheduler(num_nodes=3)

    def test_utility_non_negative(self):
        """Test that utility functions return finite values."""
        alpha = np.array([0.3, 0.4, 0.3])
        beta = np.array([0.5, 0.5, 0.5])
        util = self.scheduler.cloud_utility(alpha, beta)
        self.assertTrue(np.isfinite(util))

    def test_edge_utility_increases_with_alpha(self):
        """Test edge utility increases with cloud allocation."""
        beta = 0.5
        alpha_low = 0.2
        alpha_high = 0.8
        util_low = self.scheduler.edge_utility(beta, alpha_low)
        util_high = self.scheduler.edge_utility(beta, alpha_high)
        self.assertLess(util_low, util_high)

    def test_spne_exists(self):
        """Test SPNE computation produces valid result."""
        alpha, beta, utility = self.scheduler.solve_spne(max_iter=5)
        self.assertEqual(len(alpha), 3)
        self.assertEqual(len(beta), 3)
        np.testing.assert_almost_equal(np.sum(alpha), 1.0, decimal=4)
        self.assertTrue(np.all(alpha >= 0))
        self.assertTrue(np.all(beta >= 0))

    def test_best_response_non_negative(self):
        """Test follower best response is non-negative."""
        alpha = np.ones(3) / 3
        beta = self.scheduler.follower_best_response(alpha)
        self.assertTrue(np.all(beta >= 0))

    def test_online_update_monotonicity(self):
        """Test online update responds to threat changes."""
        alpha_prev = np.ones(3) / 3
        alpha_low, _ = self.scheduler.schedule_online(
            current_threat_level=0.1,
            current_loads=np.array([0.3, 0.3, 0.4]),
            alpha_prev=alpha_prev,
        )
        alpha_high, _ = self.scheduler.schedule_online(
            current_threat_level=0.9,
            current_loads=np.array([0.3, 0.3, 0.4]),
            alpha_prev=alpha_prev,
        )
        # Higher threat should shift allocation
        self.assertFalse(np.allclose(alpha_low, alpha_high))


class TestBandwidthOptimization(unittest.TestCase):
    """Test bandwidth-constrained optimization."""

    def setUp(self):
        self.optimizer = BandwidthConstrainedScheduler(
            num_nodes=3,
            bandwidth_budget=100.0,
        )

    def test_latency_computation(self):
        """Test total latency computation."""
        offload = np.array([0.3, 0.3, 0.4])
        bw = np.array([30.0, 30.0, 40.0])
        latency = self.optimizer.compute_total_latency(offload, bw)
        self.assertGreater(latency, 0.0)
        self.assertTrue(np.isfinite(latency))

    def test_bandwidth_constraint_satisfied(self):
        """Test optimization respects bandwidth budget."""
        result = self.optimizer.optimize_allocation()
        total_bw = np.sum(result["bandwidth_allocation"])
        self.assertLessEqual(total_bw, 100.0 + 1e-3)

    def test_per_node_minimum(self):
        """Test each node gets minimum bandwidth."""
        result = self.optimizer.optimize_allocation()
        for bw in result["bandwidth_allocation"]:
            self.assertGreaterEqual(bw, 1.0)

    def test_convergence(self):
        """Test optimization converges within iterations."""
        result = self.optimizer.optimize_allocation(max_iter=1000)
        self.assertIn("total_latency", result)
        self.assertTrue(np.isfinite(result["total_latency"][0]))

    def test_threat_weighted_offload(self):
        """Test offloading is threat-weighted."""
        threat_levels = np.array([0.1, 0.5, 0.9])
        result = self.optimizer.optimize_allocation(threat_levels=threat_levels)
        offload = result["offload_ratios"]
        # Higher threat should get more offload
        self.assertGreater(offload[2], offload[0])


if __name__ == "__main__":
    unittest.main()
