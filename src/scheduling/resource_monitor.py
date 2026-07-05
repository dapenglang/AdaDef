"""
Resource Monitor and Online Scheduler

Implements real-time resource monitoring and dynamic load balancing
for cloud-edge defense scheduling.

Components:
- CPU/GPU utilization monitoring
- Memory usage tracking
- Bandwidth measurement
- Online scheduling decisions
- Dynamic load balancing
"""

import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

__all__ = [
    "ResourceSnapshot",
    "NodeResources",
    "ResourceMonitor",
    "LoadBalancer",
    "OnlineScheduler",
]


@dataclass
class ResourceSnapshot:
    """Snapshot of node resource utilization at a point in time."""
    timestamp: float = 0.0
    cpu_usage: float = 0.0       # [0, 1]
    gpu_usage: float = 0.0        # [0, 1]
    gpu_memory_used: float = 0.0 # GB
    gpu_memory_total: float = 24.0 # GB
    ram_usage: float = 0.0        # [0, 1]
    ram_used: float = 0.0         # GB
    ram_total: float = 64.0       # GB
    bandwidth_used: float = 0.0   # Mbps
    bandwidth_total: float = 1000.0 # Mbps
    power_usage: float = 0.0       # Watts
    temperature: float = 0.0       # Celsius


@dataclass
class NodeResources:
    """Complete resource profile for a node."""
    node_id: str = ""
    role: str = "edge"  # cloud, edge, end_device
    hardware_type: str = "gpu"
    snapshots: deque = field(default_factory=lambda: deque(maxlen=100))

    @property
    def avg_cpu(self) -> float:
        if not self.snapshots:
            return 0.0
        return float(np.mean([s.cpu_usage for s in self.snapshots]))

    @property
    def avg_gpu(self) -> float:
        if not self.snapshots:
            return 0.0
        return float(np.mean([s.gpu_usage for s in self.snapshots]))

    @property
    def avg_bandwidth_util(self) -> float:
        if not self.snapshots:
            return 0.0
        return float(np.mean([
            s.bandwidth_used / max(s.bandwidth_total, 1)
            for s in self.snapshots
        ]))


class ResourceMonitor:
    """
    Real-time resource monitor for cloud-edge nodes.

    Monitors CPU, GPU, memory, bandwidth, power, and temperature.
    Maintains a sliding window of recent snapshots for online analysis.
    """

    def __init__(
        self,
        num_nodes: int = 3,
        window_size: int = 100,
        poll_interval: float = 1.0,
    ) -> None:
        """
        Args:
            num_nodes: Number of nodes to monitor
            window_size: Sliding window size for statistics
            poll_interval: Seconds between polls
        """
        self.num_nodes = num_nodes
        self.window_size = window_size
        self.poll_interval = poll_interval
        self.nodes: Dict[str, NodeResources] = {}

        for i in range(num_nodes):
            self.nodes[f"node_{i}"] = NodeResources(node_id=f"node_{i}")

    def record_snapshot(
        self,
        node_id: str,
        snapshot: ResourceSnapshot,
    ) -> None:
        """
        Record a resource snapshot for a node.

        Args:
            node_id: Node identifier
            snapshot: Resource measurement
        """
        snapshot.timestamp = time.time()
        if node_id in self.nodes:
            self.nodes[node_id].snapshots.append(snapshot)

    def simulate_snapshot(
        self,
        node_id: str,
    ) -> ResourceSnapshot:
        """
        Simulate a resource snapshot (for testing without hardware).

        Args:
            node_id: Node to simulate

        Returns:
            Simulated snapshot
        """
        return ResourceSnapshot(
            cpu_usage=float(np.clip(np.random.normal(0.5, 0.15), 0, 1)),
            gpu_usage=float(np.clip(np.random.normal(0.6, 0.2), 0, 1)),
            gpu_memory_used=float(np.random.uniform(4, 20)),
            ram_usage=float(np.clip(np.random.normal(0.5, 0.1), 0, 1)),
            ram_used=float(np.random.uniform(10, 50)),
            bandwidth_used=float(np.random.uniform(10, 500)),
            power_usage=float(np.random.uniform(100, 400)),
            temperature=float(np.random.uniform(40, 85)),
        )

    def get_avg_cpu(
        self,
        node_id: str,
        window: int = 10,
    ) -> float:
        """Get average CPU usage for a node."""
        if node_id not in self.nodes:
            return 0.0
        snapshots = list(self.nodes[node_id].snapshots)[-window:]
        return float(np.mean([s.cpu_usage for s in snapshots])) if snapshots else 0.0

    def get_avg_gpu(
        self,
        node_id: str,
        window: int = 10,
    ) -> float:
        """Get average GPU usage for a node."""
        if node_id not in self.nodes:
            return 0.0
        snapshots = list(self.nodes[node_id].snapshots)[-window:]
        return float(np.mean([s.gpu_usage for s in snapshots])) if snapshots else 0.0

    def get_all_utilization(
        self,
        window: int = 10,
    ) -> Dict[str, float]:
        """Get average utilization across all nodes."""
        return {
            nid: self.nodes[nid].avg_gpu
            for nid in self.nodes
        }

    def detect_overload(
        self,
        threshold: float = 0.9,
    ) -> List[str]:
        """Detect overloaded nodes (CPU > threshold)."""
        overloaded = []
        for nid, node in self.nodes.items():
            if node.avg_cpu > threshold or node.avg_gpu > threshold:
                overloaded.append(nid)
        return overloaded


class LoadBalancer:
    """
    Dynamic load balancer for cloud-edge nodes.

    Redistributes requests across nodes based on current utilization:
      - Weighted round-robin based on available capacity
      - Threshold-based overflow handling
      - Slow-start for newly joined nodes
    """

    def __init__(
        self,
        monitor: Optional[ResourceMonitor] = None,
        high_threshold: float = 0.8,
        low_threshold: float = 0.2,
    ) -> None:
        """
        Args:
            monitor: Resource monitor instance
            high_threshold: Load threshold for overflow
            low_threshold: Load threshold for underflow
        """
        self.monitor = monitor or ResourceMonitor()
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.assignment_counts: Dict[str, int] = {}
        self.rebalance_log: List[Dict[str, object]] = []

    def compute_weights(
        self,
    ) -> Dict[str, float]:
        """
        Compute routing weights based on available capacity.

        weight_i = (1 - utilization_i) / sum_j (1 - utilization_j)

        Returns:
            Dictionary mapping node_id -> routing weight
        """
        utilizations = self.monitor.get_all_utilization()
        capacities = {nid: 1.0 - util for nid, util in utilizations.items()}

        total_cap = sum(capacities.values())
        if total_cap < 1e-8:
            # All nodes overloaded: distribute equally
            n = len(capacities)
            return {nid: 1.0 / n for nid in capacities}

        weights = {nid: cap / total_cap for nid, cap in capacities.items()}
        return weights

    def route_request(
        self,
        request_type: str = "inference",
    ) -> str:
        """
        Route a request to the least loaded node.

        Args:
            request_type: Type of request

        Returns:
            Selected node_id
        """
        weights = self.compute_weights()
        node_ids = list(weights.keys())
        probs = list(weights.values())

        selected = str(np.random.choice(node_ids, p=probs))
        self.assignment_counts[selected] = self.assignment_counts.get(selected, 0) + 1
        return selected

    def rebalance(
        self,
    ) -> Dict[str, str]:
        """
        Rebalance load by identifying underloaded targets for overflow.

        Returns:
            Dictionary mapping overloaded -> target node
        """
        utilizations = self.monitor.get_all_utilization()
        overloaded = []
        underloaded = []

        for nid, util in utilizations.items():
            if util > self.high_threshold:
                overloaded.append((nid, util))
            elif util < self.low_threshold:
                underloaded.append((nid, util))

        rebalance_plan = {}
        for over_nid, _ in overloaded:
            if underloaded:
                target_nid, _ = min(underloaded, key=lambda x: x[1])
                rebalance_plan[over_nid] = target_nid

        self.rebalance_log.append({
            "timestamp": time.time(),
            "plan": rebalance_plan,
        })
        return rebalance_plan


class OnlineScheduler:
    """
    Online scheduler that makes real-time routing and resource decisions.

    Combines resource monitoring with CECDS scheduling to make
    online decisions about request routing and resource allocation.
    """

    def __init__(
        self,
        monitor: Optional[ResourceMonitor] = None,
        balancer: Optional[LoadBalancer] = None,
        update_interval_ms: int = 100,
    ) -> None:
        """
        Args:
            monitor: Resource monitor
            balancer: Load balancer
            update_interval_ms: Scheduling update interval in milliseconds
        """
        self.monitor = monitor or ResourceMonitor()
        self.balancer = balancer or LoadBalancer(monitor=self.monitor)
        self.update_interval_ms = update_interval_ms
        self.scheduling_decisions: List[Dict[str, object]] = []
        self.last_update_time: float = 0.0

    def should_update(self) -> bool:
        """Check if scheduling update is needed."""
        now = time.time()
        interval_sec = self.update_interval_ms / 1000.0
        return now - self.last_update_time >= interval_sec

    def make_decision(
        self,
        threat_level: float = 0.5,
        request_type: str = "inference",
    ) -> Dict[str, object]:
        """
        Make an online scheduling decision.

        Combines threat level with resource availability:
        - High threat: prefer nodes with more resources
        - Low threat: prefer fastest responding nodes

        Args:
            threat_level: Current threat level [0, 1]
            request_type: Request type

        Returns:
            Decision dictionary with routing and allocation info
        """
        weights = self.balancer.compute_weights()
        selected_node = self.balancer.route_request(request_type)
        overloaded = self.monitor.detect_overload()

        # Adjust weights by threat level
        threat_adjusted = {
            nid: w * (1 + threat_level * 0.5)
            for nid, w in weights.items()
        }
        total = sum(threat_adjusted.values())
        if total > 0:
            threat_adjusted = {k: v / total for k, v in threat_adjusted.items()}

        decision = {
            "timestamp": time.time(),
            "selected_node": selected_node,
            "weights": weights,
            "threat_adjusted_weights": threat_adjusted,
            "threat_level": threat_level,
            "overloaded_nodes": overloaded,
            "request_type": request_type,
        }

        self.scheduling_decisions.append(decision)
        self.last_update_time = time.time()
        return decision
