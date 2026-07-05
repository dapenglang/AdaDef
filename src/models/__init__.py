"""Model implementations for AdaDef framework."""

from src.models.aalora import (
    LoRALinear,
    AALoRAModel,
    AALoRATrainer,
    PGDEmbeddingAttacker,
    KrumAggregator,
    FederatedAALoRA,
)
from src.models.multi_exit_model import (
    ThreatEstimatorHead,
    ExitClassifier,
    MultiExitBERTModel,
    SDAHITrainer,
    KnowledgeDistillationLoss,
    MultiExitInferenceRouter,
)
from src.models.cecds import (
    NodeProfile,
    BandwidthConstraints,
    StackelbergScheduler,
    CECDSOptimizer,
    BandwidthConstrainedScheduler,
)
from src.models.toma import (
    ExperienceReplayBuffer,
    MAMLMetaLearner,
    AdaptationTrigger,
    ThreatAwareOCSVM,
    TOMAAgent,
)
from src.models.threat_detector import (
    KernelType,
    OCSVMThreatDetector,
    SlidingWindowDetector,
    ShallowFeatureExtractor,
    ThreatClassifier,
    EnsembleThreatDetector,
)

__all__ = [
    # AA-LoRA (C1)
    "LoRALinear", "AALoRAModel", "AALoRATrainer",
    "PGDEmbeddingAttacker", "KrumAggregator", "FederatedAALoRA",
    # SDA-HI (C2)
    "ThreatEstimatorHead", "ExitClassifier", "MultiExitBERTModel",
    "SDAHITrainer", "KnowledgeDistillationLoss", "MultiExitInferenceRouter",
    # CECDS (C3)
    "NodeProfile", "BandwidthConstraints", "StackelbergScheduler",
    "CECDSOptimizer", "BandwidthConstrainedScheduler",
    # TOMA (C4)
    "ExperienceReplayBuffer", "MAMLMetaLearner", "AdaptationTrigger",
    "ThreatAwareOCSVM", "TOMAAgent",
    # Threat Detection
    "KernelType", "OCSVMThreatDetector", "SlidingWindowDetector",
    "ShallowFeatureExtractor", "ThreatClassifier", "EnsembleThreatDetector",
]
