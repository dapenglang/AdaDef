"""
Evaluation metrics for CECDA defense framework.
"""
import numpy as np
from typing import Dict, List, Any


def compute_accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    """Compute classification accuracy."""
    return float(np.mean(predictions == labels))


def compute_asr(clean_predictions: np.ndarray, adv_predictions: np.ndarray, 
                labels: np.ndarray) -> float:
    """
    Compute Attack Success Rate.
    ASR = fraction of adversarial examples that fool the model.
    """
    correct_clean = clean_predictions == labels
    fooled = (adv_predictions != labels) & correct_clean
    if correct_clean.sum() == 0:
        return 0.0
    return float(fooled.sum() / correct_clean.sum())


def compute_dsr(asr: float) -> float:
    """Defense Success Rate = 1 - ASR."""
    return 1.0 - asr


def compute_f1(predictions: np.ndarray, labels: np.ndarray, 
               average: str = "macro") -> float:
    """Compute F1 score."""
    from sklearn.metrics import f1_score
    return float(f1_score(labels, predictions, average=average))


def compute_perplexity(losses: np.ndarray) -> float:
    """Compute perplexity from cross-entropy losses."""
    return float(np.exp(np.mean(losses)))


def compute_jain_fairness(allocations: np.ndarray) -> float:
    """
    Jain's Fairness Index.
    J = (sum(x_i))^2 / (N * sum(x_i^2))
    """
    n = len(allocations)
    if n == 0 or np.sum(allocations**2) == 0:
        return 1.0
    return float((np.sum(allocations) ** 2) / (n * np.sum(allocations ** 2)))


def compute_latency_reduction(baseline_latency: float, 
                              adaptive_latency: float) -> float:
    """Compute percentage latency reduction."""
    return float((baseline_latency - adaptive_latency) / baseline_latency * 100)


def compute_accuracy_recovery(acc_before: float, acc_during: float, 
                              acc_after: float) -> float:
    """
    Compute accuracy recovery rate after adaptation.
    Recovery = (acc_after - acc_during) / (acc_before - acc_during) * 100%
    """
    if abs(acc_before - acc_during) < 1e-8:
        return 100.0
    recovery = (acc_after - acc_during) / (acc_before - acc_during) * 100
    return float(np.clip(recovery, 0, 100))


def compute_forgetting_rate(acc_before: float, acc_after: float) -> float:
    """Compute catastrophic forgetting rate."""
    return float(np.clip(acc_before - acc_after, 0, 100))


def compute_throughput(num_samples: int, total_time_sec: float) -> float:
    """Compute throughput in samples per second."""
    return float(num_samples / total_time_sec)


def paired_t_test(scores_a: np.ndarray, scores_b: np.ndarray) -> tuple:
    """
    Perform paired t-test.
    Returns: t-statistic, p-value
    """
    from scipy import stats
    t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
    return float(t_stat), float(p_value)


def aggregate_metrics(results_list: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    Aggregate metrics across multiple runs.
    Returns mean and std for each metric.
    """
    aggregated = {}
    if not results_list:
        return aggregated
    
    keys = results_list[0].keys()
    for key in keys:
        values = np.array([r[key] for r in results_list if key in r])
        aggregated[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values))
        }
    return aggregated
