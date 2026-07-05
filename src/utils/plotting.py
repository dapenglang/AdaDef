"""
Plotting utilities for CECDA experiments.
All figures are saved as JPG with quality=95.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple

# Set style for publication-quality figures
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.figsize'] = (6, 4.5)

# Color palette
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent': '#F18F01',
    'success': '#C73E1D',
    'neutral': '#6B7280',
    'light_blue': '#90E0EF',
    'light_pink': '#F4A261',
    'light_green': '#2A9D8F',
    'baseline': '#264653',
    'ours': '#E76F51'
}

PALETTE = [COLORS['primary'], COLORS['secondary'], COLORS['accent'], 
           COLORS['success'], COLORS['light_green'], COLORS['light_pink']]

sns.set_palette(PALETTE)


def save_figure(fig: plt.Figure, filename: str, output_dir: str = "results/figures") -> str:
    """Save figure as high-quality JPG using PIL."""
    from PIL import Image
    import io
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"{filename}.jpg")
    # Save to PNG buffer first, then convert to JPG with quality
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight',
                facecolor='white', edgecolor='none', dpi=300)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf)
    img = img.convert('RGB')
    img.save(filepath, format='JPEG', quality=95, optimize=True)
    return filepath


def plot_bar_comparison(data: Dict[str, List[float]], 
                        categories: List[str],
                        title: str,
                        ylabel: str,
                        filename: str,
                        output_dir: str = "results/figures",
                        colors: Optional[List[str]] = None,
                        show_values: bool = True) -> str:
    """
    Plot grouped bar chart for method comparison.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    methods = list(data.keys())
    n_methods = len(methods)
    n_cats = len(categories)
    x = np.arange(n_cats)
    width = 0.8 / n_methods
    
    if colors is None:
        colors = PALETTE[:n_methods]
    
    for i, (method, values) in enumerate(data.items()):
        offset = (i - n_methods / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=method, color=colors[i],
                      edgecolor='white', linewidth=0.5)
        if show_values:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=7)
    
    ax.set_xlabel('Attack Type', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=15, ha='right')
    ax.legend(loc='best', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    return save_figure(fig, filename, output_dir)


def plot_line_with_shading(x: np.ndarray,
                           y_mean: np.ndarray,
                           y_std: Optional[np.ndarray] = None,
                           title: str = "",
                           xlabel: str = "",
                           ylabel: str = "",
                           filename: str = "",
                           output_dir: str = "results/figures",
                           labels: Optional[List[str]] = None,
                           colors: Optional[List[str]] = None) -> str:
    """
    Plot line chart with optional error shading.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    
    n_lines = y_mean.shape[0] if y_mean.ndim > 1 else 1
    if y_mean.ndim == 1:
        y_mean = y_mean.reshape(1, -1)
        if y_std is not None:
            y_std = y_std.reshape(1, -1)
    
    if labels is None:
        labels = [f"Method {i+1}" for i in range(n_lines)]
    if colors is None:
        colors = PALETTE[:n_lines]
    
    for i in range(n_lines):
        ax.plot(x, y_mean[i], label=labels[i], color=colors[i], 
                linewidth=2, marker='o', markersize=4)
        if y_std is not None:
            ax.fill_between(x, y_mean[i] - y_std[i], y_mean[i] + y_std[i],
                           alpha=0.2, color=colors[i])
    
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='best', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--')
    
    return save_figure(fig, filename, output_dir)


def plot_heatmap(data: np.ndarray,
                 row_labels: List[str],
                 col_labels: List[str],
                 title: str = "",
                 filename: str = "",
                 output_dir: str = "results/figures",
                 cmap: str = "YlOrRd",
                 fmt: str = ".2f") -> str:
    """Plot heatmap for ablation study."""
    fig, ax = plt.subplots(figsize=(7, 5))
    
    sns.heatmap(data, annot=True, fmt=fmt, cmap=cmap,
                xticklabels=col_labels, yticklabels=row_labels,
                ax=ax, cbar_kws={'label': 'Value'},
                linewidths=0.5, linecolor='white')
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    return save_figure(fig, filename, output_dir)


def plot_scatter_pareto(x: np.ndarray,
                        y: np.ndarray,
                        labels: List[str],
                        title: str = "",
                        xlabel: str = "",
                        ylabel: str = "",
                        filename: str = "",
                        output_dir: str = "results/figures",
                        colors: Optional[List[str]] = None) -> str:
    """Plot Pareto frontier scatter plot."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    
    if colors is None:
        colors = PALETTE[:len(labels)]
    
    for i, label in enumerate(labels):
        ax.scatter(x[i], y[i], s=120, c=colors[i], label=label,
                  edgecolors='white', linewidth=1.5, alpha=0.85, zorder=3)
        ax.annotate(label, (x[i], y[i]), textcoords="offset points",
                   xytext=(5, 5), fontsize=8, alpha=0.8)
    
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='best', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--')
    
    return save_figure(fig, filename, output_dir)


def plot_adaptation_curve(rounds: np.ndarray,
                          accuracy_curves: Dict[str, np.ndarray],
                          title: str = "",
                          filename: str = "",
                          output_dir: str = "results/figures") -> str:
    """Plot online adaptation accuracy recovery curves."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    
    colors = [COLORS['baseline'], COLORS['ours'], COLORS['accent'], COLORS['success']]
    for i, (method, accs) in enumerate(accuracy_curves.items()):
        ax.plot(rounds, accs, label=method, color=colors[i % len(colors)],
                linewidth=2.5, marker='s', markersize=5)
    
    ax.set_xlabel('Adaptation Round', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='best', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_ylim(0, 100)
    
    return save_figure(fig, filename, output_dir)


def create_table_image(data: np.ndarray,
                       row_labels: List[str],
                       col_labels: List[str],
                       title: str = "",
                       filename: str = "",
                       output_dir: str = "results/figures",
                       fmt: str = ".2f") -> str:
    """Create a publication-quality table as image."""
    fig, ax = plt.subplots(figsize=(max(8, len(col_labels) * 1.5), 
                                    max(3, len(row_labels) * 0.5 + 1)))
    ax.axis('tight')
    ax.axis('off')
    
    # Format data
    cell_text = [[fmt % val for val in row] for row in data]
    
    table = ax.table(cellText=cell_text,
                    rowLabels=row_labels,
                    colLabels=col_labels,
                    cellLoc='center',
                    loc='center',
                    colColours=[COLORS['primary']] * len(col_labels),
                    colWidths=[0.15] * len(col_labels))
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    
    # Color header
    for i in range(len(col_labels)):
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    # Alternate row colors
    for i in range(1, len(row_labels) + 1):
        for j in range(len(col_labels)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#F3F4F6')
    
    ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
    
    return save_figure(fig, filename, output_dir)
