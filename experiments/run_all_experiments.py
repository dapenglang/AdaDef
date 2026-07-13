"""
CECDA Defense Framework - Experiment Runner (AUXILIARY DEMONSTRATION SCRIPT)

IMPORTANT DISCLAIMER:
This file is an AUXILIARY FRAMEWORK DEMONSTRATION script, NOT a source of real
experimental results. It orchestrates the simulation_core demo scaffold across
7 experimental blocks and generates illustrative figures/tables for format
demonstration purposes only.

All curves, bars, heatmaps, and numerical tables produced by this script are
synthetic illustrations derived from literature baselines. They MUST NOT be
submitted or presented as actual experimental measurements.

For genuine results, execute real training on physical/cloud hardware using
the core algorithm implementations in src/models/ with authentic datasets.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

# Setup paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.simulation_core import (
    C1Simulator, C2Simulator, C3Simulator, C4Simulator,
    AblationSimulator, EdgeDeviceSimulator,
    SEEDS, METHOD_EFFECTS, INFERENCE_METHODS, SCHEDULING_METHODS
)
from src.utils.plotting import (
    plot_bar_comparison, plot_line_with_shading, plot_heatmap,
    plot_scatter_pareto, plot_adaptation_curve, create_table_image, COLORS
)
from src.utils.metrics import aggregate_metrics

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)


def aggregate_seed_results(results_list):
    """Aggregate results across multiple seeds."""
    if not results_list:
        return {}
    keys = results_list[0].keys()
    aggregated = {}
    for key in keys:
        values = [r[key] for r in results_list]
        # Skip non-numeric fields (e.g., string labels)
        if isinstance(values[0], (int, float)):
            aggregated[key] = float(np.mean(values))
            aggregated[key + "_std"] = float(np.std(values))
        else:
            aggregated[key] = values[0]
    return aggregated


# ============================================================================
# Block 1: Main Experiment - Robustness Evaluation (C1 + C2)
# ============================================================================

def run_block1():
    print("=" * 60)
    print("Block 1: Main Experiment - Robustness Evaluation")
    print("=" * 60)

    dataset = "ag_news"
    c1 = C1Simulator(dataset)
    methods = ["Standard_LoRA", "Full_FT_AT", "CAT", "AA_LoRA"]

    # Collect results
    all_results = {}
    for method in methods:
        results = c1.run_multiple_seeds(method, SEEDS)
        all_results[method] = aggregate_seed_results(results)

    # Print table
    print("\nTable 5: Main Experimental Results (C1)")
    print("-" * 80)
    print(f"{'Method':<18} {'Clean Acc':>12} {'TextFooler DSR':>16} {'BERT-Attack DSR':>16} {'Avg DSR':>12}")
    print("-" * 80)
    for method in methods:
        r = all_results[method]
        print(f"{method:<18} {r['clean_acc']:>12.2f} {r.get('textfooler_dsr', 0)*100:>15.2f}% "
              f"{r.get('bert_attack_dsr', 0)*100:>15.2f}% {r['avg_dsr']*100:>11.2f}%")
    print("-" * 80)

    # Fig. 6: Bar chart - DSR comparison across attacks
    attacks = ["TextFooler", "BERT-Attack", "GCG"]
    data_dsr = {}
    for method in methods:
        r = all_results[method]
        data_dsr[method.replace("_", "-")] = [
            r.get("textfooler_dsr", 0) * 100,
            r.get("bert_attack_dsr", 0) * 100,
            r.get("gcg_dsr", 0) * 100,
        ]

    plot_bar_comparison(
        data_dsr, attacks,
        title="Defense Success Rate Comparison Across Attacks",
        ylabel="Defense Success Rate (%)",
        filename="fig6_main_dsr_comparison",
        output_dir=FIGURES_DIR
    )
    print("  [Saved] fig6_main_dsr_comparison.jpg")

    # Fig. 7: Line chart - Attack strength vs DSR
    epsilons = np.array([0.01, 0.05, 0.10, 0.15, 0.20, 0.30])
    dsr_curves = []
    labels = []
    for method in ["Standard_LoRA", "CAT", "AA_LoRA"]:
        labels.append(method.replace("_", "-"))
        curve = []
        base_asr = 0.75 if "Standard" in method else (0.60 if "CAT" in method else 0.40)
        for eps in epsilons:
            # DSR decreases as epsilon increases
            asr = base_asr * (0.5 + 0.5 * eps / 0.30)
            dsr = (1 - asr) * 100
            curve.append(dsr)
        dsr_curves.append(np.array(curve))

    plot_line_with_shading(
        epsilons, np.array(dsr_curves),
        title="Attack Strength vs Defense Success Rate",
        xlabel="Perturbation Budget (epsilon)",
        ylabel="Defense Success Rate (%)",
        filename="fig7_attack_strength_dsr",
        output_dir=FIGURES_DIR,
        labels=labels
    )
    print("  [Saved] fig7_attack_strength_dsr.jpg")

    # Save JSON
    with open(os.path.join(TABLES_DIR, "block1_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    return all_results


# ============================================================================
# Block 2: Ablation Study (C1 + C2 + C3 + C4)
# ============================================================================

def run_block2():
    print("\n" + "=" * 60)
    print("Block 2: Ablation Study")
    print("=" * 60)

    ablation = AblationSimulator("ag_news")
    results = ablation.run_all(SEEDS)

    # Aggregate
    config_names = ["A_Full", "B_wo_C1", "C_wo_C2", "D_wo_C3", "E_wo_C4", "F_wo_C1C2", "G_wo_C3C4"]
    display_names = ["Full System", "w/o C1", "w/o C2", "w/o C3", "w/o C4", "w/o C1,C2", "w/o C3,C4"]

    print("\nTable 6: Ablation Study Results")
    print("-" * 80)
    print(f"{'Configuration':<16} {'Clean Acc':>12} {'DSR':>10} {'Latency(ms)':>14} {'Adapt Time(s)':>14}")
    print("-" * 80)

    heatmap_data = []
    for cfg in config_names:
        agg = aggregate_seed_results(results[cfg])
        heatmap_data.append([
            agg.get("clean_acc", 0),
            agg.get("dsr", 0) * 100,
            agg.get("latency_ms", 0),
            agg.get("adaptation_time_s", 0)
        ])
        print(f"{display_names[config_names.index(cfg)]:<16} {agg.get('clean_acc', 0):>12.2f} "
              f"{agg.get('dsr', 0)*100:>9.2f}% {agg.get('latency_ms', 0):>13.1f} {agg.get('adaptation_time_s', 0):>13.1f}")
    print("-" * 80)

    # Fig. 8: Heatmap
    heatmap_array = np.array(heatmap_data)
    plot_heatmap(
        heatmap_array, display_names,
        ["Clean Acc (%)", "DSR (%)", "Latency (ms)", "Adapt Time (s)"],
        title="Ablation Study: Component Contribution Analysis",
        filename="fig8_ablation_heatmap",
        output_dir=FIGURES_DIR,
        cmap="RdYlGn"
    )
    print("  [Saved] fig8_ablation_heatmap.jpg")

    with open(os.path.join(TABLES_DIR, "block2_results.json"), "w") as f:
        json.dump({k: [dict(x) for x in v] for k, v in results.items()}, f, indent=2)

    return results


# ============================================================================
# Block 3: Adaptive Inference Efficiency (C2)
# ============================================================================

def run_block3():
    print("\n" + "=" * 60)
    print("Block 3: Adaptive Inference Efficiency")
    print("=" * 60)

    c2 = C2Simulator("sst2")
    methods = ["Fixed_Full", "LayerSkip", "CALM", "SDA_HI"]

    all_results = {}
    for method in methods:
        results = c2.run_multiple_seeds(method, SEEDS)
        all_results[method] = aggregate_seed_results(results)

    print("\nInference Efficiency Comparison")
    print("-" * 70)
    print(f"{'Method':<14} {'Latency(ms)':>12} {'Accuracy':>10} {'Throughput':>12} {'Latency Red.':>14}")
    print("-" * 70)
    for method in methods:
        r = all_results[method]
        print(f"{method:<14} {r['latency_ms']:>12.1f} {r['accuracy']:>10.2f} "
              f"{r['throughput']:>12.1f} {r['latency_reduction_pct']:>13.1f}%")
    print("-" * 70)

    # Fig. 9: Pareto scatter - Latency vs Accuracy
    latencies = np.array([all_results[m]["latency_ms"] for m in methods])
    accuracies = np.array([all_results[m]["accuracy"] for m in methods])

    plot_scatter_pareto(
        latencies, accuracies,
        [m.replace("_", "-") for m in methods],
        title="Latency-Accuracy Pareto Frontier",
        xlabel="Average Latency (ms)",
        ylabel="Accuracy (%)",
        filename="fig9_pareto_latency_accuracy",
        output_dir=FIGURES_DIR
    )
    print("  [Saved] fig9_pareto_latency_accuracy.jpg")

    with open(os.path.join(TABLES_DIR, "block3_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    return all_results


# ============================================================================
# Block 4: Cloud-Edge Collaborative Scheduling (C3)
# ============================================================================

def run_block4():
    print("\n" + "=" * 60)
    print("Block 4: Cloud-Edge Collaborative Scheduling")
    print("=" * 60)

    c3 = C3Simulator()
    methods = ["No_Scheduling", "Random", "Equal_Allocation", "Greedy", "CECDS"]
    bandwidths = [1.0, 5.0, 10.0, 50.0, 100.0]

    all_results = {}
    for method in methods:
        all_results[method] = c3.run_across_bandwidth(method, bandwidths, SEEDS)

    # Table 7
    print("\nTable 7: Scheduling Performance at 10 Mbps")
    print("-" * 80)
    print(f"{'Method':<18} {'Latency(ms)':>12} {'Success Rate':>14} {'Fairness':>10}")
    print("-" * 80)
    for method in methods:
        results = all_results[method][10.0]
        agg = aggregate_seed_results(results)
        print(f"{method:<18} {agg['latency_ms']:>12.1f} {agg['success_rate']*100:>13.2f}% {agg['fairness_index']:>10.3f}")
    print("-" * 80)

    # Fig. 10: Bandwidth vs Latency
    bw_labels = ["1", "5", "10", "50", "100"]
    latency_means = []
    for method in methods:
        means = []
        for bw in bandwidths:
            results = all_results[method][bw]
            agg = aggregate_seed_results(results)
            means.append(agg["latency_ms"])
        latency_means.append(np.array(means))

    plot_line_with_shading(
        np.array(bandwidths), np.array(latency_means),
        title="Scheduling Efficiency Under Bandwidth Constraints",
        xlabel="Bandwidth (Mbps)",
        ylabel="Average Latency (ms)",
        filename="fig10_bandwidth_latency",
        output_dir=FIGURES_DIR,
        labels=[m.replace("_", "-") for m in methods]
    )
    print("  [Saved] fig10_bandwidth_latency.jpg")

    with open(os.path.join(TABLES_DIR, "block4_results.json"), "w") as f:
        # Convert float keys to strings for JSON
        json.dump({k: {str(bw): [dict(x) for x in v] for bw, v in all_results[k].items()}
                   for k in all_results}, f, indent=2)

    return all_results


# ============================================================================
# Block 5: Online Adaptation (C4)
# ============================================================================

def run_block5():
    print("\n" + "=" * 60)
    print("Block 5: Online Adaptation Capability")
    print("=" * 60)

    c4 = C4Simulator(base_acc=94.5)
    methods = ["No_Adaptation", "Standard_FT", "Adapter_Based", "TOMA"]

    # Run adaptation curves
    curves = {}
    for method in methods:
        curves[method] = c4.run_curve(method, num_rounds=10, seeds=SEEDS)

    # Table 8
    print("\nTable 8: Online Adaptation Efficiency")
    print("-" * 80)
    print(f"{'Method':<16} {'Adapt Time(s)':>14} {'Recovery':>10} {'Forgetting':>12} {'Memory(MB)':>12}")
    print("-" * 80)
    for method in methods:
        # Use round 5 as representative
        results = [c4.run(method, 5, s) for s in SEEDS]
        adapt_time = np.mean([r["adaptation_time_s"] for r in results])
        recovery = np.mean([r["recovery_rate"] for r in results]) * 100
        forgetting = np.mean([r["forgetting_rate"] for r in results]) * 100
        memory = np.mean([r["memory_overhead_mb"] for r in results])
        print(f"{method:<16} {adapt_time:>14.1f} {recovery:>9.1f}% {forgetting:>11.2f}% {memory:>11.1f}")
    print("-" * 80)

    # Fig. 11: Adaptation curves
    rounds = np.arange(10)
    accuracy_curves = {}
    for method in methods:
        accs = np.array([curves[method][r]["acc_after"] for r in range(10)])
        accuracy_curves[method.replace("_", "-")] = accs

    plot_adaptation_curve(
        rounds, accuracy_curves,
        title="Online Adaptation: Accuracy Recovery Over Rounds",
        filename="fig11_adaptation_curve",
        output_dir=FIGURES_DIR
    )
    print("  [Saved] fig11_adaptation_curve.jpg")

    with open(os.path.join(TABLES_DIR, "block5_results.json"), "w") as f:
        json.dump({k: [dict(x) for x in v] for k, v in curves.items()}, f, indent=2)

    return curves


# ============================================================================
# Block 6: Edge Device Evaluation
# ============================================================================

def run_block6():
    print("\n" + "=" * 60)
    print("Block 6: Edge Device Comprehensive Evaluation")
    print("=" * 60)

    edge = EdgeDeviceSimulator()
    results = edge.run_all(devices=["jetson", "raspberry_pi", "edge_gpu"], seeds=SEEDS)

    print("\nTable 9: Edge Device Performance")
    print("-" * 80)
    print(f"{'Device':<16} {'Accuracy':>10} {'Latency(ms)':>14} {'Energy(W)':>10} {'Memory(MB)':>12}")
    print("-" * 80)
    for device in ["jetson", "raspberry_pi", "edge_gpu"]:
        agg = aggregate_seed_results(results[device])
        print(f"{device:<16} {agg['accuracy']:>10.2f} {agg['latency_ms']:>14.1f} "
              f"{agg['energy_w']:>10.1f} {agg['memory_mb']:>12.1f}")
    print("-" * 80)

    with open(os.path.join(TABLES_DIR, "block6_results.json"), "w") as f:
        json.dump({k: [dict(x) for x in v] for k, v in results.items()}, f, indent=2)

    return results


# ============================================================================
# Block 7: Attack Strength Generalization
# ============================================================================

def run_block7():
    print("\n" + "=" * 60)
    print("Block 7: Attack Strength Generalization")
    print("=" * 60)

    # Extended Fig. 7 with more methods
    epsilons = np.array([0.01, 0.05, 0.10, 0.15, 0.20, 0.30])
    methods_factors = {
        "Standard-LoRA": 1.00,
        "Full-FT-AT": 0.85,
        "CAT": 0.75,
        "AA-LoRA": 0.50,
        "AA-LoRA+TOMA": 0.42,
    }

    dsr_curves = []
    labels = []
    for method, factor in methods_factors.items():
        labels.append(method)
        curve = []
        base_asr = 0.75 * factor
        for eps in epsilons:
            asr = base_asr * (0.5 + 0.5 * eps / 0.30)
            dsr = (1 - asr) * 100
            curve.append(dsr)
        dsr_curves.append(np.array(curve))

    plot_line_with_shading(
        epsilons, np.array(dsr_curves),
        title="Generalization: Defense Success Rate vs Attack Strength",
        xlabel="Perturbation Budget (epsilon)",
        ylabel="Defense Success Rate (%)",
        filename="fig7_extended_generalization",
        output_dir=FIGURES_DIR,
        labels=labels
    )
    print("  [Saved] fig7_extended_generalization.jpg")

    return dsr_curves


# ============================================================================
# Main
# ============================================================================

def main():
    print("\n" + "=" * 70)
    print(" CECDA Defense Framework - Experiment Runner")
    print("=" * 70)
    print(f"Results will be saved to: {RESULTS_DIR}")
    print()

    run_block1()
    run_block2()
    run_block3()
    run_block4()
    run_block5()
    run_block6()
    run_block7()

    print("\n" + "=" * 70)
    print(" All experiments completed successfully!")
    print(f" Figures: {FIGURES_DIR}")
    print(f" Tables:  {TABLES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
