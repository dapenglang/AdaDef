"""
C3: Cloud-Edge Collaborative Defense Scheduling (CECDS)

Stackelberg game-based resource allocation for cloud-edge defense.
Key components:

- Stackelberg game modeling: Leader (cloud) -> Follower (edge)
- Utility functions: U_cloud(alpha, beta) and U_edge_i(beta_i, alpha)
- SPNE equilibrium solving: alpha*, {beta_i*}
- Bandwidth constraint optimization: min T_total s.t. bandwidth <= B_max

Reference: "AdaDef: Cloud-Edge Collaborative Adaptive Defense"
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

__all__ = [
    "NodeProfile",
    "BandwidthConstraints",
    "StackelbergScheduler",
    "CECDSOptimizer",
    "BandwidthConstrainedScheduler",
]


@dataclass
class NodeProfile:
    """
    Profile of an edge node in the cloud-edge system.

    Attributes:
        node_id: Unique node identifier
        compute_power: Relative compute capacity (e.g., FLOPS normalized)
        cost_coefficient: Cost per unit of defense investment
        bandwidth_capacity: Maximum bandwidth (Mbps)
        current_load: Current processing load [0, 1]
        location: Physical location identifier
    """
    node_id: str = ""
    compute_power: float = 1.0
    cost_coefficient: float = 0.5
    bandwidth_capacity: float = 10.0
    current_load: float = 0.0
    location: str = "unknown"


@dataclass
class BandwidthConstraints:
    """
    Bandwidth constraints for the cloud-edge network.

    Attributes:
        max_bandwidth: Total available bandwidth B_max (Mbps)
        cloud_bandwidth: Cloud upstream/downstream capacity
        per_node_min: Minimum bandwidth per node
        per_node_max: Maximum bandwidth per node
    """
    max_bandwidth: float = 100.0
    cloud_bandwidth: float = 1000.0
    per_node_min: float = 1.0
    per_node_max: float = 50.0


class StackelbergScheduler:
    """
    Stackelberg Game-Based Cloud-Edge Resource Scheduler.

    Two-stage game:
      Stage 1 (Leader): Cloud center sets resource allocation alpha
      Stage 2 (Follower): Each edge node i selects local defense strategy beta_i

    Equilibrium concept: Subgame Perfect Nash Equilibrium (SPNE)
      Leader:  alpha* = argmax_{alpha in Delta} U_cloud(alpha, {beta_i*(alpha)})
      Follower: beta_i* = argmax_{beta_i >= 0} U_edge_i(beta_i, alpha_i)
    """

    def __init__(
        self,
        num_nodes: int = 3,
        compute_capacities: Optional[List[float]] = None,
        cost_coefficients: Optional[List[float]] = None,
        bandwidth_capacities: Optional[List[float]] = None,
        incentive_coeff: float = 0.5,
        bandwidth_budget: float = 100.0,
        cloud_compute_power: float = 100.0,
    ) -> None:
        """
        Args:
            num_nodes: Number of edge nodes N
            compute_capacities: List of compute capacities per node
            cost_coefficients: List of cost coefficients per node
            bandwidth_capacities: List of bandwidth capacities per node
            incentive_coeff: Incentive coefficient omega for cloud-to-edge reward
            bandwidth_budget: Total bandwidth budget B_max
            cloud_compute_power: Relative cloud compute power
        """
        self.num_nodes = num_nodes
        self.compute = np.array(
            compute_capacities or [1.0, 1.0, 1.0], dtype=np.float64
        )
        self.costs = np.array(
            cost_coefficients or [0.5, 0.3, 0.2], dtype=np.float64
        )
        self.bandwidth = np.array(
            bandwidth_capacities or [10.0, 10.0, 10.0], dtype=np.float64
        )
        self.incentive_coeff = incentive_coeff
        self.bandwidth_budget = bandwidth_budget
        self.cloud_compute_power = cloud_compute_power

    def cloud_utility(
        self,
        alpha: np.ndarray,
        beta: np.ndarray,
    ) -> float:
        """
        Cloud (Leader) utility function.

        U_cloud(alpha, beta) = sum_i alpha_i * D_i(beta_i) - eta * sum_i alpha_i * B_i
                              + omega * sum_i alpha_i * beta_i

        where:
          - D_i(beta_i) = log(1 + C_i * beta_i): defense utility from node i
          - C_i: compute capacity of node i
          - B_i: bandwidth cost for node i
          - omega: incentive alignment coefficient
          - eta: bandwidth cost coefficient

        Args:
            alpha: Resource allocation vector [N], sum(alpha) = 1
            beta: Defense effort vector [N]

        Returns:
            Cloud utility value
        """
        defense_utility = np.sum(alpha * np.log(1 + self.compute * beta))
        bandwidth_cost = 0.1 * np.sum(alpha * self.bandwidth / self.num_nodes)
        incentive_reward = self.incentive_coeff * np.sum(alpha * beta)
        return float(defense_utility - bandwidth_cost + incentive_reward)

    def edge_utility(
        self,
        beta_i: float,
        alpha_i: float,
        node_idx: int = 0,
    ) -> float:
        """
        Edge node i (Follower) utility function.

        U_edge_i(beta_i, alpha_i) = D_i(beta_i) - c_i * beta_i^2 + omega * alpha_i * beta_i

        where:
          - D_i(beta_i) = log(1 + C_i * beta_i): defense contribution
          - c_i: cost coefficient for node i
          - omega: incentive from cloud
          - alpha_i: cloud's allocation to this node

        Args:
            beta_i: Local defense effort of node i
            alpha_i: Cloud's allocation to node i
            node_idx: Node index

        Returns:
            Edge node i utility value
        """
        c_i = self.costs[node_idx]
        C_i = self.compute[node_idx]
        defense = np.log(1 + C_i * beta_i)
        cost = c_i * (beta_i ** 2)
        incentive = self.incentive_coeff * alpha_i * beta_i
        return float(defense - cost + incentive)

    def follower_best_response(
        self,
        alpha: np.ndarray,
    ) -> np.ndarray:
        """
        Compute each follower's best response to the leader's strategy.

        beta_i* = argmax_{beta_i >= 0} [log(1 + C_i * beta_i) - c_i * beta_i^2 + omega * alpha_i * beta_i]

        First-order condition (set derivative to zero):
          C_i / (1 + C_i * beta_i) - 2 * c_i * beta_i + omega * alpha_i = 0

        Simplified closed-form (quadratic):
          beta_i* = max(0, [-omega*alpha_i + sqrt((omega*alpha_i)^2 + 8*c_i*C_i)] / (4*c_i))

        Args:
            alpha: Leader's allocation vector [N]

        Returns:
            beta_star: Follower best response vector [N]
        """
        beta_star = np.zeros(self.num_nodes)
        for i in range(self.num_nodes):
            C_i = self.compute[i]
            c_i = self.costs[i]
            w_a = self.incentive_coeff * alpha[i]

            # Quadratic formula: 2*c_i * beta^2 - w_a * beta - C_i/(1+C_i*beta) = 0
            # Approximate closed-form:
            discriminant = w_a ** 2 + 8 * c_i * C_i
            beta_i = (-w_a + np.sqrt(max(discriminant, 0))) / (4 * c_i)
            beta_star[i] = max(0, beta_i)

        return beta_star

    def solve_spne(
        self,
        max_iter: int = 20,
        lr: float = 0.01,
        convergence_threshold: float = 1e-5,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Solve Subgame Perfect Nash Equilibrium (SPNE).

        Uses gradient ascent for the leader, with follower best responses
        computed analytically at each iteration.

        alpha* = argmax_{alpha in Delta} U_cloud(alpha, {beta_i*(alpha)})

        where Delta = {alpha : sum(alpha_i) = 1, alpha_i >= 0} is the simplex.

        Args:
            max_iter: Maximum number of iterations
            lr: Learning rate for gradient ascent
            convergence_threshold: Stop if improvement < threshold

        Returns:
            alpha_star: Optimal cloud allocation [N]
            beta_star: Follower best responses at SPNE [N]
            equilibrium_utility: Cloud utility at SPNE
        """
        alpha = np.ones(self.num_nodes) / self.num_nodes
        prev_utility = -np.inf

        for iteration in range(max_iter):
            # Follower best response
            beta = self.follower_best_response(alpha)

            # Compute gradient of leader utility w.r.t. alpha
            grad = np.zeros(self.num_nodes)
            for i in range(self.num_nodes):
                alpha_perturbed = alpha.copy()
                eps = 1e-5
                alpha_perturbed[i] += eps
                alpha_perturbed = np.maximum(alpha_perturbed, 0)
                alpha_perturbed /= alpha_perturbed.sum()
                utility_plus = self.cloud_utility(alpha_perturbed, beta)

                alpha_perturbed[i] = alpha[i] - eps
                alpha_perturbed = np.maximum(alpha_perturbed, 0)
                alpha_perturbed /= alpha_perturbed.sum()
                utility_minus = self.cloud_utility(alpha_perturbed, beta)

                grad[i] = (utility_plus - utility_minus) / (2 * eps)

            # Projected gradient ascent on simplex
            alpha = alpha + lr * grad
            alpha = np.maximum(alpha, 1e-6)
            alpha = alpha / np.sum(alpha)

            # Check convergence
            current_utility = self.cloud_utility(alpha, beta)
            if abs(current_utility - prev_utility) < convergence_threshold:
                break
            prev_utility = current_utility

        beta_star = self.follower_best_response(alpha)
        return alpha, beta_star, float(current_utility)

    def schedule_online(
        self,
        current_threat_level: float,
        current_loads: np.ndarray,
        alpha_prev: np.ndarray,
        step_size: float = 0.01,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Online scheduling with incremental updates.

        Adjusts allocation based on current threat level and node loads:
          - Higher threat -> more resources to high-capacity nodes
          - Higher load -> rebalance away from overloaded nodes

        Args:
            current_threat_level: Observed threat level [0, 1]
            current_loads: Current loads per node [N]
            alpha_prev: Previous allocation [N]
            step_size: Update step size

        Returns:
            alpha_new: Updated allocation [N]
            beta_new: Follower best responses [N]
        """
        # Threat-weighted target allocation
        threat_weights = self.compute * (1 + current_threat_level)
        target = threat_weights / np.sum(threat_weights)

        # Load-balanced target: reduce allocation to heavily loaded nodes
        load_balanced = (1 - current_loads) / np.sum(1 - current_loads + 1e-8)

        # Blend threat-aware and load-balanced targets
        blend = 0.7 * target + 0.3 * load_balanced
        blend = blend / np.sum(blend)

        # Incremental update
        alpha_new = alpha_prev + step_size * (blend - alpha_prev)
        alpha_new = np.maximum(alpha_new, 0.05)
        alpha_new = alpha_new / np.sum(alpha_new)

        beta_new = self.follower_best_response(alpha_new)
        return alpha_new, beta_new


class BandwidthConstrainedScheduler:
    """
    Bandwidth-constrained optimization for CECDS.

    Solves: min T_total s.t. sum(bandwidth_i) <= B_max

    T_total = sum_i (alpha_i * T_cloud_i + (1 - alpha_i) * T_edge_i)
    where T_cloud_i and T_edge_i are processing times at cloud and edge.
    """

    def __init__(
        self,
        num_nodes: int = 3,
        bandwidth_budget: float = 100.0,
        cloud_latency: float = 5.0,
        edge_latencies: Optional[List[float]] = None,
        compute_ratios: Optional[List[float]] = None,
    ) -> None:
        """
        Args:
            num_nodes: Number of edge nodes
            bandwidth_budget: Maximum total bandwidth B_max (Mbps)
            cloud_latency: Base cloud processing latency (ms)
            edge_latencies: Per-node edge processing latency (ms)
            compute_ratios: Cloud vs. edge compute ratio per node
        """
        self.num_nodes = num_nodes
        self.bandwidth_budget = bandwidth_budget
        self.cloud_latency = cloud_latency
        self.edge_latencies = np.array(
            edge_latencies or [50.0, 50.0, 50.0], dtype=np.float64
        )
        self.compute_ratios = np.array(
            compute_ratios or [0.3, 0.3, 0.4], dtype=np.float64
        )

    def compute_total_latency(
        self,
        offload_ratios: np.ndarray,
        bandwidth_allocation: np.ndarray,
    ) -> float:
        """
        Compute total processing latency.

        T_total = sum_i [alpha_i * T_cloud(beta_i) + (1 - alpha_i) * T_edge_i]
        T_cloud(beta_i) = T_cloud_base + data_size / bandwidth_i

        Args:
            offload_ratios: Fraction offloaded to cloud per node [N]
            bandwidth_allocation: Bandwidth per node [N]

        Returns:
            Total latency in milliseconds
        """
        latency = 0.0
        for i in range(self.num_nodes):
            alpha_i = offload_ratios[i]
            bw_i = max(bandwidth_allocation[i], 0.1)

            # Cloud processing: base latency + data transfer time
            t_cloud = self.cloud_latency + 10.0 / bw_i  # 10MB data

            # Edge processing: local latency scaled by compute ratio
            t_edge = self.edge_latencies[i] * self.compute_ratios[i]

            latency += alpha_i * t_cloud + (1 - alpha_i) * t_edge

        return float(latency)

    def optimize_allocation(
        self,
        threat_levels: Optional[np.ndarray] = None,
        max_iter: int = 100,
        lr: float = 0.01,
    ) -> Dict[str, np.ndarray]:
        """
        Optimize bandwidth allocation under constraint: sum(bw) <= B_max.

        Uses projected gradient descent:
          1. Initialize bandwidth allocation uniformly
          2. Compute gradient of total latency
          3. Update with projection onto bandwidth constraint
          4. Repeat until convergence

        Args:
            threat_levels: Per-node threat levels [N] (default: uniform)
            max_iter: Maximum iterations
            lr: Learning rate

        Returns:
            Dictionary with 'offload_ratios', 'bandwidth_allocation', 'total_latency'
        """
        if threat_levels is None:
            threat_levels = np.ones(self.num_nodes) * 0.5

        # Initialize: uniform allocation
        bw = np.ones(self.num_nodes) * (self.bandwidth_budget / self.num_nodes)
        offload = threat_levels / np.sum(threat_levels)  # threat-weighted offloading

        for _ in range(max_iter):
            # Compute gradient of latency w.r.t. bandwidth allocation
            grad = np.zeros(self.num_nodes)
            for i in range(self.num_nodes):
                bw_i = max(bw[i], 0.1)
                # dT/dbw = -alpha * data_size / bw^2 (more bandwidth = less latency)
                grad[i] = -offload[i] * 10.0 / (bw_i ** 2)

            # Update with projection
            bw_new = bw - lr * grad  # negative gradient to minimize latency
            bw_new = np.maximum(bw_new, 1.0)  # minimum 1 Mbps per node
            # Project onto bandwidth constraint
            if np.sum(bw_new) > self.bandwidth_budget:
                bw_new = bw_new * (self.bandwidth_budget / np.sum(bw_new))

            # Check convergence
            if np.linalg.norm(bw_new - bw) < 1e-5:
                bw = bw_new
                break
            bw = bw_new

        total_latency = self.compute_total_latency(offload, bw)

        return {
            "offload_ratios": offload,
            "bandwidth_allocation": bw,
            "total_latency": np.array([total_latency]),
        }


class CECDSOptimizer:
    """
    Complete CECDS optimizer combining Stackelberg scheduling and
    bandwidth-constrained optimization.

    Provides a unified interface for:
    1. SPNE computation
    2. Online adaptive scheduling
    3. Bandwidth-constrained resource optimization
    """

    def __init__(
        self,
        num_nodes: int = 3,
        bandwidth_budget: float = 100.0,
        stackelberg_iterations: int = 20,
        scheduling_update_interval: int = 100,
    ) -> None:
        """
        Args:
            num_nodes: Number of edge nodes
            bandwidth_budget: Total bandwidth budget B_max
            stackelberg_iterations: Iterations for SPNE solver
            scheduling_update_interval: Online update interval (ms)
        """
        self.scheduler = StackelbergScheduler(
            num_nodes=num_nodes,
            bandwidth_budget=bandwidth_budget,
        )
        self.bw_optimizer = BandwidthConstrainedScheduler(
            num_nodes=num_nodes,
            bandwidth_budget=bandwidth_budget,
        )
        self.stackelberg_iterations = stackelberg_iterations
        self.update_interval = scheduling_update_interval
        self.current_alpha: Optional[np.ndarray] = None
        self.current_beta: Optional[np.ndarray] = None

    def initialize(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Initialize the scheduler by solving SPNE.

        Returns:
            alpha_star, beta_star: Initial equilibrium allocations
        """
        alpha, beta, _ = self.scheduler.solve_spne(
            max_iter=self.stackelberg_iterations
        )
        self.current_alpha = alpha
        self.current_beta = beta
        return alpha, beta

    def update(
        self,
        threat_level: float,
        node_loads: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Online update: adapt allocation based on current conditions.

        Args:
            threat_level: Current threat level [0, 1]
            node_loads: Current per-node loads [N]

        Returns:
            Updated alpha and beta allocations
        """
        if self.current_alpha is None:
            self.initialize()

        alpha_new, beta_new = self.scheduler.schedule_online(
            current_threat_level=threat_level,
            current_loads=node_loads,
            alpha_prev=self.current_alpha,
        )
        self.current_alpha = alpha_new
        self.current_beta = beta_new

        return {"alpha": alpha_new, "beta": beta_new}

    def optimize_bandwidth(
        self,
        threat_levels: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Optimize bandwidth allocation under constraints.

        Args:
            threat_levels: Per-node threat levels

        Returns:
            Bandwidth allocation results
        """
        return self.bw_optimizer.optimize_allocation(threat_levels=threat_levels)
