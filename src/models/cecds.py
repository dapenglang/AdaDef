"""
C3: Cloud-Edge Collaborative Defense Scheduling (CECDS)
Stackelberg game-based resource allocation.
"""

import numpy as np
from typing import Dict, List, Tuple


class StackelbergScheduler:
    """
    Implements the Stackelberg game for cloud-edge resource scheduling.
    Leader: Cloud center sets allocation alpha.
    Follower: Edge nodes select local defense strategy beta.
    """

    def __init__(self,
                 num_nodes: int = 3,
                 compute_capacities: List[float] = None,
                 cost_coefficients: List[float] = None,
                 incentive_coeff: float = 0.5,
                 bandwidth_budget: float = 10.0):

        self.num_nodes = num_nodes
        self.compute = np.array(compute_capacities or [1.0, 2.0, 4.0])
        self.costs = np.array(cost_coefficients or [0.5, 0.3, 0.2])
        self.incentive_coeff = incentive_coeff
        self.bandwidth_budget = bandwidth_budget

    def follower_best_response(self, alpha: np.ndarray) -> np.ndarray:
        """
        Compute follower's best response given leader's allocation alpha.

        beta_i*(alpha_i) = argmax D_i(beta_i) - c_i * beta_i + omega * alpha_i
        """
        # Simplified: assume D_i(beta) = log(1 + compute_i * beta)
        # Optimal: beta_i* = max(0, compute_i / c_i - 1 / compute_i)
        beta = np.maximum(0, self.compute / self.costs - 1.0 / self.compute)
        return beta

    def leader_objective(self, alpha: np.ndarray, beta: np.ndarray) -> float:
        """
        Leader's utility: global defense utility minus bandwidth cost.

        U_cloud = sum(alpha_i * D_i(beta_i)) - eta * sum(alpha_i * B_i)
        """
        defense_utility = np.sum(alpha * np.log(1 + self.compute * beta))
        bandwidth_cost = 0.1 * np.sum(alpha * self.bandwidth_budget / self.num_nodes)
        return defense_utility - bandwidth_cost

    def solve_spne(self,
                   max_iter: int = 10,
                   lr: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve Subgame Perfect Nash Equilibrium via gradient descent.

        Returns:
            alpha_star: Optimal resource allocation
            beta_star: Follower best responses
        """
        alpha = np.ones(self.num_nodes) / self.num_nodes

        for _ in range(max_iter):
            beta = self.follower_best_response(alpha)

            # Gradient of leader objective w.r.t. alpha
            grad = np.log(1 + self.compute * beta) - 0.1 * self.bandwidth_budget / self.num_nodes

            # Projected gradient step (simplex constraint)
            alpha = alpha + lr * grad
            alpha = np.maximum(alpha, 0)
            alpha = alpha / np.sum(alpha)  # normalize to simplex

        return alpha, beta

    def schedule_online(self,
                        current_threat_level: float,
                        current_load: float,
                        alpha_prev: np.ndarray,
                        step_size: float = 0.01) -> np.ndarray:
        """
        Online scheduling: incremental update based on current conditions.

        Args:
            current_threat_level: Observed threat level [0, 1]
            current_load: Current request load
            alpha_prev: Previous allocation
            step_size: Update step size

        Returns:
            Updated allocation alpha
        """
        # Adjust allocation based on threat level
        threat_weights = self.compute * (1 + current_threat_level)
        alpha_new = alpha_prev + step_size * (threat_weights / np.sum(threat_weights) - alpha_prev)
        alpha_new = np.maximum(alpha_new, 0.1)  # minimum allocation
        alpha_new = alpha_new / np.sum(alpha_new)
        return alpha_new


class ResourceMonitor:
    """Monitor edge node resources and network conditions."""

    def __init__(self, num_nodes: int = 3):
        self.num_nodes = num_nodes
        self.latency_history = [[] for _ in range(num_nodes)]
        self.utilization_history = [[] for _ in range(num_nodes)]

    def record(self, node_id: int, latency_ms: float, utilization: float):
        self.latency_history[node_id].append(latency_ms)
        self.utilization_history[node_id].append(utilization)

    def get_avg_latency(self, node_id: int, window: int = 10) -> float:
        hist = self.latency_history[node_id][-window:]
        return float(np.mean(hist)) if hist else 0.0

    def get_avg_utilization(self, node_id: int, window: int = 10) -> float:
        hist = self.utilization_history[node_id][-window:]
        return float(np.mean(hist)) if hist else 0.0
