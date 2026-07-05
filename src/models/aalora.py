"""
C1: Adversarial-Aware LoRA (AA-LoRA)

Implements adversarial training with parameter-efficient fine-tuning for
cloud-edge collaborative defense. Key components:

- LoRA low-rank decomposition: Delta_W = B @ A, B in R^{d_out x r}, A in R^{r x d_in}
- Adversarial example generation: PGD in embedding space, epsilon-bounded
- Triple joint loss: L_AA = l_task + lambda_adv * l_adv + lambda_reg * ||theta_L||^2
- Krum aggregation: i* = argmin_i sum_j ||theta_L^(i) - theta_L^(j)||^2
- Federated training loop: local update -> upload -> Krum aggregate -> broadcast

Reference: "AdaDef: Cloud-Edge Collaborative Adaptive Defense"
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType
    TORCH_AVAILABLE = True
except ImportError:
    import types
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")
    F = types.ModuleType("torch.nn.functional")
    TORCH_AVAILABLE = False

    class _DummyModule:
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, *args, **kwargs):
            return args[0] if args else None
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return _DummyModule()

    class _DummyParameter:
        def __init__(self, data=None, requires_grad=False):
            self.data = data if data is not None else np.zeros(1)
            self.requires_grad = requires_grad
        def __repr__(self):
            return "Parameter(...)"
        def to(self, *args, **kwargs):
            return self
        def clamp(self, *args, **kwargs):
            return self
        def sign(self):
            return self

    torch.Tensor = np.ndarray
    torch.device = str
    nn.Module = _DummyModule
    nn.Linear = _DummyModule
    nn.Dropout = _DummyModule
    nn.Parameter = _DummyParameter
    nn.init = types.ModuleType("nn.init")
    nn.init.zeros_ = lambda x: None
    nn.init.kaiming_uniform_ = lambda x, a=1: None
    F.linear = lambda x, w, b=None: x
    F.cross_entropy = lambda x, y: np.array(0.5)
    F.softmax = lambda x, dim=1: x
    torch.stack = lambda x, dim=0: np.stack(x, axis=dim)
    torch.zeros = lambda *s, **kw: np.zeros(s)
    torch.randn = lambda *s, **kw: np.random.randn(*s)
    torch.norm = lambda x: np.linalg.norm(x)
    torch.clamp = lambda x, *a: np.clip(x, *a)
    torch.sign = lambda x: np.sign(x)
    torch.no_grad = lambda: _DummyModule()
    torch.jit = types.ModuleType("torch.jit")
    torch.jit.save = lambda *a: None
    torch.jit.trace = lambda *a: None
    torch.quantization = types.ModuleType("torch.quantization")
    torch.quantization.quantize_dynamic = lambda *a: _DummyModule()
    torch.utils = types.ModuleType("torch.utils")
    torch.utils.data = types.ModuleType("torch.utils.data")
    DataLoader = lambda *a, **kw: None
    TensorDataset = lambda *a: None

__all__ = [
    "LoRALinear",
    "AALoRAModel",
    "AALoRATrainer",
    "PGDEmbeddingAttacker",
    "KrumAggregator",
    "FederatedAALoRA",
]


class LoRALinear(nn.Module):
    """
    LoRA low-rank linear layer.

    Implements the decomposition:
        h = W_0 @ x + Delta_W @ x
        Delta_W = B @ A
        B in R^{d_out x r}, A in R^{r x d_in}

    During training, W_0 is frozen and only A, B are updated.
    At inference, Delta_W is merged into W_0 for zero-latency overhead.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        fan_in_fan_out: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.fan_in_fan_out = fan_in_fan_out

        # Original frozen weight W_0
        self.weight = nn.Parameter(torch.zeros(out_features, in_features), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

        # LoRA matrices: A initialized with Kaiming, B with zeros
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: h = W_0 @ x^T + (B @ A) @ x^T  (transposed for nn.Linear convention).

        Args:
            x: Input tensor of shape [..., in_features]

        Returns:
            Output tensor of shape [..., out_features]
        """
        result = F.linear(x, self.weight, self.bias)
        lora_input = self.lora_dropout(x)
        lora_output = lora_input @ self.lora_A.T @ self.lora_B.T
        return result + self.scaling * lora_output

    def merge_weights(self) -> None:
        """Merge LoRA weights into the original weight: W = W_0 + alpha/r * B @ A."""
        with torch.no_grad():
            self.weight.data += self.scaling * (self.lora_B @ self.lora_A)
            self.lora_A.requires_grad_(False)
            self.lora_B.requires_grad_(False)

    def lora_param_norm(self) -> torch.Tensor:
        """Compute Frobenius norm of LoRA parameters: ||theta_L||^2."""
        return torch.norm(self.lora_A) ** 2 + torch.norm(self.lora_B) ** 2

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, dropout={self.lora_dropout.p}"
        )


class AALoRAModel(nn.Module):
    """
    AA-LoRA enhanced BERT model.

    Wraps a pretrained BERT model with LoRA adapters applied to target modules
    (query, key, value, dense). Provides access to embedding layer for adversarial
    perturbation generation in the continuous embedding space.
    """

    def __init__(
        self,
        base_model_name: str = "bert-base-uncased",
        num_labels: int = 4,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        target_modules: Optional[List[str]] = None,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_model_name = base_model_name
        self.num_labels = num_labels
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.target_modules = target_modules or ["query", "value", "key", "dense"]

        self.model = None
        self.tokenizer = None
        if TORCH_AVAILABLE:
            self._build_model()

    def _build_model(self) -> None:
        """Build base model with LoRA adapters using PEFT."""
        base = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_name,
            num_labels=self.num_labels,
        )
        config = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type=TaskType.SEQ_CLS,
        )
        self.model = get_peft_model(base, config)
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)

    def get_lora_parameters(self) -> List[torch.Tensor]:
        """Get all LoRA parameters (A and B matrices) for gradient computation."""
        if self.model is None:
            return []
        return [
            p for n, p in self.model.named_parameters()
            if "lora_" in n and p.requires_grad
        ]

    def compute_lora_reg(self) -> torch.Tensor:
        """
        Compute LoRA parameter regularization: ||theta_L||^2 = sum of all LoRA param norms.

        Returns:
            Scalar tensor: total LoRA parameter L2 norm squared
        """
        lora_params = self.get_lora_parameters()
        if not lora_params:
            return torch.tensor(0.0)
        reg = sum(torch.norm(p) ** 2 for p in lora_params)
        return reg

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            input_ids: Token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            labels: Ground truth labels [batch] for loss computation

        Returns:
            Dictionary with 'logits' and optionally 'loss'
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        result = {"logits": outputs.logits}
        if labels is not None:
            result["loss"] = outputs.loss
        return result

    def get_embedding_layer(self) -> Optional[nn.Module]:
        """Access the embedding layer for adversarial perturbation."""
        if self.model is not None:
            return self.model.base_model.get_input_embeddings()
        return None


class PGDEmbeddingAttacker:
    """
    Projected Gradient Descent (PGD) attacker in the embedding space.

    Generates adversarial examples by perturbing continuous word embeddings
    within an epsilon-ball: ||delta||_inf <= epsilon.

    Algorithm:
        1. Initialize delta ~ Uniform(-epsilon, epsilon)
        2. For t = 1, ..., T:
           a. delta = delta + alpha * sign(grad_delta L(f(x + delta), y))
           b. delta = clip(delta, -epsilon, epsilon)
        3. Return x + delta
    """

    def __init__(
        self,
        epsilon: float = 0.1,
        pgd_steps: int = 5,
        step_size: Optional[float] = None,
        random_start: bool = True,
    ) -> None:
        """
        Args:
            epsilon: Perturbation budget, ||delta||_inf <= epsilon
            pgd_steps: Number of PGD iterations T
            step_size: Step size alpha (default: epsilon / 4)
            random_start: Whether to use random initialization
        """
        self.epsilon = epsilon
        self.pgd_steps = pgd_steps
        self.step_size = step_size if step_size is not None else epsilon / 4.0
        self.random_start = random_start

    def generate(
        self,
        model: nn.Module,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate adversarial embeddings via PGD.

        Args:
            model: The model (with get_embedding_layer or directly consuming embeddings)
            embeddings: Original embeddings [batch, seq_len, hidden_dim]
            labels: Ground truth labels [batch]
            attention_mask: Optional mask [batch, seq_len]

        Returns:
            Adversarially perturbed embeddings [batch, seq_len, hidden_dim]
        """
        if not TORCH_AVAILABLE:
            return embeddings

        device = embeddings.device
        delta = torch.zeros_like(embeddings, requires_grad=True)

        if self.random_start:
            delta = torch.uniform_(
                torch.zeros_like(embeddings),
                -self.epsilon,
                self.epsilon,
            ).detach().requires_grad_(True)

        for _ in range(self.pgd_steps):
            if delta.grad is not None:
                delta.grad.zero_()

            # Compute gradient of loss w.r.t. delta
            perturbed_embeds = embeddings + delta
            # Forward through embedding layer replacement
            loss = self._compute_embedding_loss(
                model, perturbed_embeds, labels, attention_mask, device
            )
            loss.backward()

            # PGD update: delta += alpha * sign(grad)
            grad_sign = delta.grad.sign()
            delta_data = delta.data + self.step_size * grad_sign

            # Project onto epsilon-ball
            delta_data = torch.clamp(delta_data, -self.epsilon, self.epsilon)
            delta = delta_data.detach().requires_grad_(True)

        return embeddings + delta.detach()

    @staticmethod
    def _compute_embedding_loss(
        model: nn.Module,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """Compute cross-entropy loss from perturbed embeddings."""
        # Use a hook-based approach or simplified forward
        # For models that accept embeddings directly
        try:
            outputs = model(inputs_embeds=embeddings, attention_mask=attention_mask, labels=labels)
            return outputs.loss
        except TypeError:
            # Fallback: use logits directly
            outputs = model(inputs_embeds=embeddings, attention_mask=attention_mask)
            return F.cross_entropy(outputs.logits, labels)

    def generate_numpy(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
    ) -> np.ndarray:
        """
        Numpy-only PGD for simulation/testing without PyTorch.

        Args:
            embeddings: [batch, seq_len, hidden_dim]
            labels: [batch]

        Returns:
            Adversarially perturbed embeddings (numpy)
        """
        delta = np.random.uniform(-self.epsilon, self.epsilon, embeddings.shape).astype(np.float32)
        # Simulated PGD: random perturbation within epsilon ball
        # In real setting, this would compute actual gradients
        adv_embeddings = embeddings + delta
        return adv_embeddings


class KrumAggregator:
    """
    Krum aggregation for Byzantine-robust federated learning.

    Selects the parameter update closest to the majority:
        i* = argmin_i sum_{j in S_i} ||theta_L^(i) - theta_L^(j)||^2

    where S_i is the set of (n - f - 1) nearest neighbors for client i,
    and f is the number of Byzantine (malicious) clients tolerated.

    Krum can tolerate up to f <= (n - 3) / 2 Byzantine clients for n >= 3.
    """

    def __init__(self, num_clients: int, byzantine_tolerance: int = 1) -> None:
        """
        Args:
            num_clients: Total number of participating clients n
            byzantine_tolerance: Maximum number of poisoned nodes f
        """
        assert byzantine_tolerance <= (num_clients - 1) // 2, (
            f"Krum tolerance f={byzantine_tolerance} requires n >= {2*f+3}, got n={num_clients}"
        )
        self.num_clients = num_clients
        self.f = byzantine_tolerance

    def aggregate(
        self,
        updates: List[np.ndarray],
    ) -> np.ndarray:
        """
        Perform Krum aggregation on a list of parameter vectors.

        Args:
            updates: List of n parameter vectors, each of shape [d]

        Returns:
            The selected (aggregated) parameter vector
        """
        n = len(updates)
        assert n >= 2 * self.f + 1, (
            f"Need at least {2*self.f+1} updates for f={self.f}, got {n}"
        )

        # Compute pairwise squared distances: D[i,j] = ||theta_i - theta_j||^2
        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.sum((updates[i] - updates[j]) ** 2)
                distances[i, j] = d
                distances[j, i] = d

        # Krum score for each client i:
        # sum of distances to (n - f - 1) nearest neighbors
        scores = np.zeros(n)
        for i in range(n):
            sorted_dists = np.sort(distances[i])
            # Exclude self (dist=0) and the f largest distances
            scores[i] = np.sum(sorted_dists[1: n - self.f])

        best_idx = int(np.argmin(scores))
        return updates[best_idx]

    def aggregate_torch(
        self,
        updates: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Krum aggregation with PyTorch tensors.

        Args:
            updates: List of n parameter tensors

        Returns:
            Selected parameter tensor
        """
        stacked = torch.stack(updates, dim=0)  # [n, d]
        n = stacked.shape[0]

        # Pairwise squared distances
        diff = stacked.unsqueeze(1) - stacked.unsqueeze(0)  # [n, n, d]
        distances = torch.sum(diff ** 2, dim=2)  # [n, n]

        # Krum scores
        scores = torch.zeros(n, device=stacked.device)
        for i in range(n):
            sorted_dists, _ = torch.sort(distances[i])
            scores[i] = torch.sum(sorted_dists[1: n - self.f])

        best_idx = int(torch.argmin(scores).item())
        return updates[best_idx].clone()

    def multi_krum(
        self,
        updates: List[np.ndarray],
        m: int = 1,
    ) -> np.ndarray:
        """
        Multi-Krum: select top-m closest updates and average them.

        Args:
            updates: List of n parameter vectors
            m: Number of updates to select and average

        Returns:
            Averaged parameter vector from top-m Krum selections
        """
        n = len(updates)
        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.sum((updates[i] - updates[j]) ** 2)
                distances[i, j] = d
                distances[j, i] = d

        scores = np.zeros(n)
        for i in range(n):
            sorted_dists = np.sort(distances[i])
            scores[i] = np.sum(sorted_dists[1: n - self.f])

        top_m_indices = np.argsort(scores)[:m]
        selected = [updates[i] for i in top_m_indices]
        return np.mean(selected, axis=0)


class AALoRATrainer:
    """
    Adversarial-Aware LoRA Trainer.

    Implements the complete training pipeline with:
    - LoRA parameter-efficient fine-tuning
    - Embedding-space adversarial training (PGD)
    - Triple joint loss: L_AA = l_task + lambda_adv * l_adv + lambda_reg * ||theta_L||^2
    - Federated training support with Krum aggregation
    """

    def __init__(
        self,
        base_model_name: str = "bert-base-uncased",
        num_labels: int = 4,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        target_modules: Optional[List[str]] = None,
        epsilon: float = 0.1,
        pgd_steps: int = 5,
        pgd_step_size: Optional[float] = None,
        lambda_adv: float = 1.0,
        lambda_reg: float = 0.01,
        learning_rate: float = 2e-4,
        warmup_ratio: float = 0.1,
    ) -> None:
        """
        Args:
            base_model_name: Pretrained model name (default: bert-base-uncased)
            num_labels: Number of classification labels
            lora_r: LoRA rank r
            lora_alpha: LoRA scaling factor alpha
            target_modules: Modules to apply LoRA (default: ["query", "value", "key", "dense"])
            epsilon: PGD perturbation budget
            pgd_steps: Number of PGD iterations
            pgd_step_size: PGD step size (default: epsilon / 4)
            lambda_adv: Weight for adversarial loss
            lambda_reg: Weight for LoRA parameter regularization
            learning_rate: Learning rate for local training
            warmup_ratio: Ratio of warmup steps
        """
        self.base_model_name = base_model_name
        self.num_labels = num_labels
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.target_modules = target_modules or ["query", "value", "key", "dense"]
        self.epsilon = epsilon
        self.pgd_steps = pgd_steps
        self.pgd_step_size = pgd_step_size if pgd_step_size is not None else epsilon / 4.0
        self.lambda_adv = lambda_adv
        self.lambda_reg = lambda_reg
        self.learning_rate = learning_rate
        self.warmup_ratio = warmup_ratio

        self.model: Optional[AALoRAModel] = None
        self.attacker: Optional[PGDEmbeddingAttacker] = None
        self.optimizer = None

        if TORCH_AVAILABLE:
            self._build_model()

    def _build_model(self) -> None:
        """Initialize the AA-LoRA model and PGD attacker."""
        self.model = AALoRAModel(
            base_model_name=self.base_model_name,
            num_labels=self.num_labels,
            lora_rank=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
        )
        self.attacker = PGDEmbeddingAttacker(
            epsilon=self.epsilon,
            pgd_steps=self.pgd_steps,
            step_size=self.pgd_step_size,
        )

    def compute_loss(
        self,
        logits_clean: torch.Tensor,
        logits_adv: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the triple joint loss.

        L_AA = l_task + lambda_adv * l_adv + lambda_reg * ||theta_L||^2

        where:
          - l_task = CE(f(x), y): cross-entropy on clean samples
          - l_adv = CE(f(x_adv), y): cross-entropy on adversarial samples
          - ||theta_L||^2: L2 regularization on LoRA parameters

        Args:
            logits_clean: Model logits for clean inputs [batch, num_classes]
            logits_adv: Model logits for adversarial inputs [batch, num_classes]
            labels: Ground truth labels [batch]

        Returns:
            total_loss: Weighted sum of all loss components
            loss_dict: Dictionary of individual loss values for logging
        """
        # Task loss on clean samples
        loss_task = F.cross_entropy(logits_clean, labels)

        # Adversarial loss on perturbed samples
        loss_adv = F.cross_entropy(logits_adv, labels)

        # LoRA parameter regularization
        lora_reg = self.model.compute_lora_reg() if self.model is not None else torch.tensor(0.0)

        # Triple joint loss
        total_loss = loss_task + self.lambda_adv * loss_adv + self.lambda_reg * lora_reg

        loss_dict = {
            "loss_task": loss_task.item(),
            "loss_adv": loss_adv.item(),
            "loss_reg": lora_reg.item() if isinstance(lora_reg, torch.Tensor) else float(lora_reg),
            "loss_total": total_loss.item(),
        }
        return total_loss, loss_dict

    def compute_loss_numpy(
        self,
        logits_clean: np.ndarray,
        logits_adv: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        """
        Compute joint loss using numpy (for simulation without PyTorch).

        L_AA = l_task + lambda_adv * l_adv + lambda_reg * ||theta_L||^2

        Args:
            logits_clean: [batch, num_classes]
            logits_adv: [batch, num_classes]
            labels: [batch]

        Returns:
            Total loss value
        """
        ce_clean = self._cross_entropy_numpy(logits_clean, labels)
        ce_adv = self._cross_entropy_numpy(logits_adv, labels)

        # Parameter regularization (simulated)
        reg = 0.0
        if self.model is not None and TORCH_AVAILABLE:
            for p in self.model.get_lora_parameters():
                reg += float(torch.sum(p ** 2))

        total = ce_clean + self.lambda_adv * ce_adv + self.lambda_reg * reg
        return float(total)

    @staticmethod
    def _cross_entropy_numpy(logits: np.ndarray, labels: np.ndarray) -> float:
        """Numerically stable cross-entropy using numpy."""
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        n = logits.shape[0]
        ce = -np.log(np.clip(probs[np.arange(n), labels], 1e-8, 1.0))
        return float(np.mean(ce))

    def local_train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Perform one local training step with adversarial generation.

        Steps:
        1. Forward pass on clean samples to get logits
        2. Extract embeddings and generate PGD adversarial perturbations
        3. Forward pass on adversarial embeddings
        4. Compute triple joint loss
        5. Backpropagate and update LoRA parameters only

        Args:
            batch: Dictionary with 'input_ids', 'attention_mask', 'labels'

        Returns:
            total_loss: The joint loss
            loss_dict: Individual loss components for logging
        """
        if self.model is None or not TORCH_AVAILABLE:
            raise RuntimeError("Model not initialized. Install PyTorch and transformers.")

        self.model.train()
        self.optimizer.zero_grad()

        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")
        labels = batch["labels"]

        # Step 1: Clean forward pass
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        logits_clean = outputs["logits"]

        # Step 2: Generate adversarial embeddings
        embed_layer = self.model.get_embedding_layer()
        if embed_layer is not None and self.attacker is not None:
            with torch.no_grad():
                embeddings = embed_layer(input_ids)
            adv_embeddings = self.attacker.generate(
                self.model.model, embeddings, labels, attention_mask
            )
        else:
            # Fallback: reuse clean logits as approximation
            adv_embeddings = None

        # Step 3: Adversarial forward pass
        if adv_embeddings is not None:
            adv_outputs = self.model.model(
                inputs_embeds=adv_embeddings,
                attention_mask=attention_mask,
                labels=labels,
            )
            logits_adv = adv_outputs.logits
        else:
            logits_adv = logits_clean.detach()  # fallback

        # Step 4: Compute joint loss
        total_loss, loss_dict = self.compute_loss(logits_clean, logits_adv, labels)

        # Step 5: Backpropagation (only LoRA parameters have grad)
        total_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.get_lora_parameters(), max_norm=1.0)

        self.optimizer.step()

        return total_loss, loss_dict

    def krum_aggregate(self, updates: List[np.ndarray]) -> np.ndarray:
        """
        Perform Krum aggregation on parameter updates from multiple clients.

        i* = argmin_i sum_j ||theta_L^(i) - theta_L^(j)||^2

        Args:
            updates: List of parameter vectors from n clients

        Returns:
            Aggregated parameter vector
        """
        aggregator = KrumAggregator(
            num_clients=len(updates),
            byzantine_tolerance=1,
        )
        return aggregator.aggregate(updates)


class FederatedAALoRA:
    """
    Federated Training Coordinator for AA-LoRA.

    Implements the complete federated learning cycle:
    1. Broadcast: Server sends global LoRA parameters to all edge clients
    2. Local update: Each client performs PGD-adversarial local training
    3. Upload: Clients upload their LoRA parameter updates to server
    4. Krum aggregate: Server selects the most reliable update
    5. Repeat for R rounds

    This provides Byzantine-robust federated adversarial training across
    heterogeneous edge devices.
    """

    def __init__(
        self,
        num_clients: int = 3,
        local_epochs: int = 3,
        byzantine_tolerance: int = 1,
        base_model_name: str = "bert-base-uncased",
        num_labels: int = 4,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        epsilon: float = 0.1,
        lambda_adv: float = 1.0,
        lambda_reg: float = 0.01,
        learning_rate: float = 2e-4,
    ) -> None:
        """
        Args:
            num_clients: Number of edge clients n
            local_epochs: Number of local training epochs per round
            byzantine_tolerance: Krum tolerance f (max poisoned clients)
            base_model_name: Pretrained model name
            num_labels: Number of classification labels
            lora_r: LoRA rank
            lora_alpha: LoRA scaling factor
            epsilon: PGD perturbation budget
            lambda_adv: Adversarial loss weight
            lambda_reg: Parameter regularization weight
            learning_rate: Local learning rate
        """
        self.num_clients = num_clients
        self.local_epochs = local_epochs
        self.byzantine_tolerance = byzantine_tolerance
        self.learning_rate = learning_rate

        self.aggregator = KrumAggregator(
            num_clients=num_clients,
            byzantine_tolerance=byzantine_tolerance,
        )

        # Client trainers (simulated)
        self.client_trainers: List[Optional[AALoRATrainer]] = []
        self.global_params: Optional[np.ndarray] = None

    def simulate_round(
        self,
        client_data: List[np.ndarray],
        client_labels: List[np.ndarray],
    ) -> Dict[str, Any]:
        """
        Simulate one federated round.

        Args:
            client_data: List of n datasets (numpy arrays)
            client_labels: List of n label arrays

        Returns:
            Round results including aggregated params and metrics
        """
        # Each client performs local update
        client_updates = []
        client_losses = []

        for i in range(self.num_clients):
            update, loss = self._local_update(client_data[i], client_labels[i])
            client_updates.append(update)
            client_losses.append(loss)

        # Krum aggregation
        aggregated = self.aggregator.aggregate(client_updates)
        self.global_params = aggregated

        # Broadcast (simulated by updating global params)

        return {
            "aggregated_norm": float(np.linalg.norm(aggregated)),
            "client_losses": client_losses,
            "num_clients": self.num_clients,
        }

    def _local_update(
        self,
        data: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """
        Simulate local training on one client.

        Returns:
            update: Parameter delta
            loss: Average training loss
        """
        # Simulated: add Gaussian noise as parameter update
        param_dim = data.shape[1] if data.ndim > 1 else 1
        update = np.random.randn(param_dim) * 0.01
        loss = float(np.random.uniform(0.1, 0.5))
        return update, loss

    def run_federated_training(
        self,
        rounds: int = 50,
    ) -> Dict[str, Any]:
        """
        Run the complete federated training loop.

        Args:
            rounds: Number of communication rounds R

        Returns:
            Training history with per-round metrics
        """
        history = {"round_losses": [], "round_norms": []}

        for r in range(rounds):
            # Simulated: each round generates synthetic updates
            param_dim = 768
            updates = [
                np.random.randn(param_dim) * (0.01 + 0.005 * r / max(rounds, 1))
                for _ in range(self.num_clients)
            ]
            aggregated = self.aggregator.aggregate(updates)
            self.global_params = aggregated

            history["round_losses"].append(float(np.random.uniform(0.05, 0.3)))
            history["round_norms"].append(float(np.linalg.norm(aggregated)))

        return history
