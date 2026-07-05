"""
Federated Training Coordinator

Implements the federated training loop for AA-LoRA across cloud-edge nodes:
- Krum aggregation for Byzantine robustness
- Multi-node parallel training simulation
- Communication and synchronization management

Reference: "AdaDef: Cloud-Edge Collaborative Adaptive Defense"
"""

import numpy as np
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

__all__ = [
    "FederatedConfig",
    "ClientState",
    "FederatedTrainer",
]


@dataclass
class FederatedConfig:
    """Configuration for federated training."""
    num_clients: int = 3
    rounds: int = 50
    local_epochs: int = 3
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    optimizer: str = "adamw"
    krum_f: int = 1  # Byzantine tolerance
    min_participants: int = 3
    batch_size: int = 32
    warmup_rounds: int = 5
    seed: int = 42


@dataclass
class ClientState:
    """State of a federated training client."""
    client_id: str
    num_samples: int = 0
    local_round: int = 0
    is_active: bool = True
    is_byzantine: bool = False
    last_update_norm: float = 0.0
    training_loss: float = 0.0


class FederatedTrainer:
    """
    Federated Training Coordinator with Krum Aggregation.

    Training cycle per round:
    1. Broadcast: Server sends global parameters to all clients
    2. Local update: Each client trains for local_epochs
    3. Upload: Clients upload parameter updates
    4. Krum aggregate: Server selects reliable update
    5. Broadcast updated parameters

    Krum aggregation:
      i* = argmin_i sum_{j in S_i} ||theta_L^(i) - theta_L^(j)||^2
    """

    def __init__(self, config: Optional[FederatedConfig] = None) -> None:
        """
        Args:
            config: Federated training configuration
        """
        self.config = config or FederatedConfig()
        self.clients: List[ClientState] = []
        self.global_params: Optional[np.ndarray] = None
        self.round_history: List[Dict[str, Any]] = []

        self._init_clients()

    def _init_clients(self) -> None:
        """Initialize client states."""
        np.random.seed(self.config.seed)
        self.clients = [
            ClientState(
                client_id=f"client_{i}",
                num_samples=np.random.randint(500, 2000),
            )
            for i in range(self.config.num_clients)
        ]

    def krum_aggregate(
        self,
        updates: List[np.ndarray],
        f: Optional[int] = None,
    ) -> np.ndarray:
        """
        Krum aggregation for Byzantine-robust parameter merging.

        i* = argmin_i sum_{j=1}^{n-f-1} ||theta^(i) - theta^(j)||^2

        Args:
            updates: List of parameter update vectors
            f: Byzantine tolerance (default: config.krum_f)

        Returns:
            Selected (aggregated) parameter vector
        """
        n = len(updates)
        f = f or self.config.krum_f

        # Compute pairwise squared distances
        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.sum((updates[i] - updates[j]) ** 2)
                distances[i, j] = d
                distances[j, i] = d

        # Krum score: sum of distances to (n-f-1) nearest neighbors
        scores = np.zeros(n)
        for i in range(n):
            sorted_dists = np.sort(distances[i])
            scores[i] = np.sum(sorted_dists[1: n - f])

        best_idx = int(np.argmin(scores))
        return updates[best_idx]

    def multi_krum_aggregate(
        self,
        updates: List[np.ndarray],
        m: int = 2,
        f: Optional[int] = None,
    ) -> np.ndarray:
        """
        Multi-Krum: select top-m and average.

        Args:
            updates: List of parameter vectors
            m: Number to select
            f: Byzantine tolerance

        Returns:
            Averaged parameter vector
        """
        n = len(updates)
        f = f or self.config.krum_f

        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.sum((updates[i] - updates[j]) ** 2)
                distances[i, j] = d
                distances[j, i] = d

        scores = np.zeros(n)
        for i in range(n):
            sorted_dists = np.sort(distances[i])
            scores[i] = np.sum(sorted_dists[1: n - f])

        top_m = np.argsort(scores)[:m]
        selected = [updates[i] for i in top_m]
        return np.mean(selected, axis=0)

    def _simulate_local_training(
        self,
        client: ClientState,
        global_params: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """
        Simulate local training on one client.

        Returns:
            update: Parameter update delta
            loss: Training loss
        """
        param_dim = len(global_params)
        if client.is_byzantine:
            # Byzantine client sends poisoned update
            update = np.random.randn(param_dim) * 1.0
            loss = 99.0
        else:
            # Normal client: small update
            noise_scale = 0.01 / (1 + client.local_round * 0.1)
            update = np.random.randn(param_dim) * noise_scale
            loss = float(np.random.uniform(0.2, 0.6))

        client.local_round += 1
        client.last_update_norm = float(np.linalg.norm(update))
        client.training_loss = loss
        return update, loss

    def run_round(self, round_num: int) -> Dict[str, Any]:
        """
        Execute one federated training round.

        Args:
            round_num: Current round number

        Returns:
            Round metrics dictionary
        """
        param_dim = 768
        if self.global_params is None:
            self.global_params = np.random.randn(param_dim) * 0.02

        # Step 1: Local training on each client
        updates = []
        client_losses = []
        active_clients = []

        for client in self.clients:
            if client.is_active:
                update, loss = self._simulate_local_training(
                    client, self.global_params
                )
                updates.append(update)
                client_losses.append(loss)
                active_clients.append(client.client_id)

        # Step 2: Krum aggregation
        if len(updates) >= 2 * self.config.krum_f + 1:
            aggregated = self.krum_aggregate(updates, self.config.krum_f)
        elif len(updates) > 0:
            aggregated = np.mean(updates, axis=0)
        else:
            aggregated = self.global_params

        # Step 3: Update global parameters
        self.global_params = self.global_params + aggregated

        round_info = {
            "round": round_num,
            "active_clients": active_clients,
            "num_participants": len(active_clients),
            "client_losses": client_losses,
            "avg_loss": float(np.mean(client_losses)) if client_losses else 0.0,
            "aggregated_norm": float(np.linalg.norm(aggregated)),
            "global_norm": float(np.linalg.norm(self.global_params)),
        }
        self.round_history.append(round_info)
        return round_info

    def run_federated_training(
        self,
        num_rounds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run complete federated training.

        Args:
            num_rounds: Number of rounds (default: config.rounds)

        Returns:
            Training summary
        """
        rounds = num_rounds or self.config.rounds
        start_time = time.time()

        for r in range(rounds):
            self.run_round(r)

        elapsed = time.time() - start_time

        losses = [rh["avg_loss"] for rh in self.round_history]

        return {
            "total_rounds": rounds,
            "elapsed_time": elapsed,
            "final_loss": losses[-1] if losses else 0.0,
            "min_loss": float(min(losses)) if losses else 0.0,
            "avg_loss": float(np.mean(losses)) if losses else 0.0,
            "loss_history": losses,
            "round_history": self.round_history,
        }

    def mark_byzantine(self, client_id: str) -> None:
        """Mark a client as Byzantine (malicious)."""
        for client in self.clients:
            if client.client_id == client_id:
                client.is_byzantine = True

    def set_client_active(self, client_id: str, active: bool) -> None:
        """Activate/deactivate a client."""
        for client in self.clients:
            if client.client_id == client_id:
                client.is_active = active
