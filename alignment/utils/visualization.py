#!/usr/bin/env python3
"""
Visualization utilities for ToothGenNet Alignment.

Provides consistent styling and helper functions for 3D point cloud plots.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union

matplotlib.use('Agg')

# ============================================================
# PLOT COLORS
# ============================================================
TARGET_COLOR = '#2196F3'      # Blue - Target/Template (ground truth)
INPUT_COLOR = '#4CAF50'       # Green - Input (preprocessed/rotated)
ALIGNED_COLOR = '#F44336'     # Red - Aligned (model output or ICP)
ICP_COLOR = '#2196F3'         # Blue - ICP/target reference (alias)
MODEL_COLOR = '#F44336'       # Red - Model prediction (alias)
TEMPLATE_COLOR = '#FF9800'    # Orange - Template

# ============================================================
# FIGURE DEFAULTS
# ============================================================
DEFAULT_DPI = 150
DEFAULT_FIGSIZE = (10, 6)
TITLE_FONTSIZE = 12
LABEL_FONTSIZE = 10
TICK_FONTSIZE = 9
LEGEND_FONTSIZE = 8
GRID_ALPHA = 0.3
SCATTER_SIZE = 0.5
SCATTER_ALPHA = 0.4


# ============================================================
# COLOR UTILITIES
# ============================================================
def get_color_gradient(n_colors: int, cmap_name: str = 'coolwarm_r') -> List:
    """Generate color gradient for multiple lines."""
    cmap = plt.cm.get_cmap(cmap_name)
    return [cmap(i / max(n_colors - 1, 1)) for i in range(n_colors)]


# ============================================================
# STYLE SETUP
# ============================================================
def setup_style():
    """Apply consistent matplotlib style."""
    plt.rcParams.update({
        'font.size': TICK_FONTSIZE,
        'axes.titlesize': TITLE_FONTSIZE,
        'axes.labelsize': LABEL_FONTSIZE,
        'legend.fontsize': LEGEND_FONTSIZE,
        'xtick.labelsize': TICK_FONTSIZE,
        'ytick.labelsize': TICK_FONTSIZE,
        'figure.dpi': DEFAULT_DPI,
        'savefig.dpi': DEFAULT_DPI,
        'savefig.bbox': 'tight',
        'savefig.facecolor': 'white',
    })


# ============================================================
# 3D EQUAL AXIS LIMITS
# ============================================================
def set_equal_axis_limits(
    ax,
    points: Union[np.ndarray, Dict[str, np.ndarray], List[np.ndarray]],
    margin: float = 1.1,
) -> None:
    """Set equal axis limits for 3D plot based on point cloud bounds.

    Args:
        ax: Matplotlib 3D axis
        points: Either:
            - np.ndarray (N, 3): Single point cloud
            - Dict[str, np.ndarray]: Named point clouds
            - List[np.ndarray]: List of point clouds
        margin: Margin multiplier for bounds (default 1.1 = 10% padding)
    """
    # Normalize input to single array
    if isinstance(points, dict):
        all_points = np.vstack(list(points.values()))
    elif isinstance(points, list):
        all_points = np.vstack(points)
    else:
        all_points = points

    center = all_points.mean(axis=0)
    max_range = (all_points.max(axis=0) - all_points.min(axis=0)).max() / 2 * margin
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)


# Alias for backwards compatibility
set_3d_equal_aspect = set_equal_axis_limits


# ============================================================
# COMMON PLOT FUNCTIONS
# ============================================================
def create_figure(
    nrows: int = 1,
    ncols: int = 1,
    figsize: Optional[Tuple[float, float]] = None,
    **kwargs
) -> Tuple[plt.Figure, np.ndarray]:
    """Create figure with consistent styling."""
    setup_style()
    if figsize is None:
        figsize = (DEFAULT_FIGSIZE[0] * ncols * 0.7, DEFAULT_FIGSIZE[1] * nrows * 0.8)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    return fig, axes


def save_figure(fig: plt.Figure, output_path: Path, dpi: int = DEFAULT_DPI):
    """Save figure with consistent settings."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def add_grid(ax: plt.Axes, alpha: float = GRID_ALPHA):
    """Add consistent grid to axes."""
    ax.grid(True, alpha=alpha)


def style_axis(
    ax: plt.Axes,
    title: str = None,
    xlabel: str = None,
    ylabel: str = None,
    legend_loc: str = 'best'
):
    """Apply consistent styling to an axis."""
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold')
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=LABEL_FONTSIZE)
    add_grid(ax)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc=legend_loc, fontsize=LEGEND_FONTSIZE)


# ============================================================
# 3D POINT CLOUD PLOTS
# ============================================================
def plot_point_cloud_3d(
    ax,
    points: np.ndarray,
    color: str,
    size: float = SCATTER_SIZE,
    alpha: float = SCATTER_ALPHA
):
    """Plot 3D point cloud on given axis."""
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               c=color, s=size, alpha=alpha)


# ============================================================
# SPECIALIZED PLOTS
# ============================================================
def plot_scatter_comparison(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    add_diagonal: bool = True
):
    """Scatter plot comparing two metrics with optional y=x line."""
    ax.scatter(x, y, alpha=0.5, s=10, c=MODEL_COLOR)
    if add_diagonal:
        max_val = max(x.max(), y.max())
        ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='y=x')
    style_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)


def plot_boxplot_comparison(
    ax: plt.Axes,
    data1: List[np.ndarray],
    data2: List[np.ndarray],
    labels: List[str],
    legend_labels: Tuple[str, str] = ('ICP', 'Model'),
    title: str = None
):
    """Side-by-side boxplot comparison."""
    n = len(labels)
    positions1 = np.arange(n) * 2
    positions2 = positions1 + 0.6

    bp1 = ax.boxplot(data1, positions=positions1, widths=0.5, patch_artist=True,
                     boxprops=dict(facecolor=ICP_COLOR, alpha=0.7))
    bp2 = ax.boxplot(data2, positions=positions2, widths=0.5, patch_artist=True,
                     boxprops=dict(facecolor=MODEL_COLOR, alpha=0.7))

    ax.set_xticks(positions1 + 0.3)
    ax.set_xticklabels(labels)
    ax.legend([bp1['boxes'][0], bp2['boxes'][0]], legend_labels, loc='upper right')
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold')
    add_grid(ax, alpha=0.3)


def plot_histogram(
    ax: plt.Axes,
    data: np.ndarray,
    bins: int = 50,
    title: str = None,
    xlabel: str = None,
    ylabel: str = 'Count',
    vlines: List[Tuple[float, str, str]] = None
):
    """Histogram with optional vertical lines."""
    ax.hist(data, bins=bins, alpha=0.7, edgecolor='black', color=MODEL_COLOR)
    if vlines:
        for val, color, label in vlines:
            ax.axvline(x=val, color=color, linestyle='--', label=label)
    style_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)


def plot_bar_comparison(
    ax: plt.Axes,
    labels: List[str],
    values1: List[float],
    values2: List[float],
    legend_labels: Tuple[str, str] = ('ICP', 'Model'),
    title: str = None,
    ylabel: str = None
):
    """Grouped bar chart comparison."""
    x = np.arange(len(labels))
    width = 0.35

    ax.bar(x - width/2, values1, width, label=legend_labels[0], color=ICP_COLOR, alpha=0.8)
    ax.bar(x + width/2, values2, width, label=legend_labels[1], color=MODEL_COLOR, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    style_axis(ax, title=title, ylabel=ylabel)


def plot_line_multi(
    ax: plt.Axes,
    data_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
    title: str = None,
    xlabel: str = None,
    ylabel: str = None,
    use_gradient: bool = True
):
    """Plot multiple lines with consistent coloring."""
    keys = sorted(data_dict.keys(), reverse=True)
    if use_gradient:
        colors = get_color_gradient(len(keys))
        key_to_color = {k: colors[i] for i, k in enumerate(keys)}
    else:
        key_to_color = {k: None for k in keys}

    for key in keys:
        x, y = data_dict[key]
        ax.plot(x, y, color=key_to_color[key], linewidth=1.5, label=str(key), alpha=0.9)

    style_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)


# ============================================================
# TABLE PLOTS
# ============================================================
def plot_table(ax: plt.Axes, df, title: str = None):
    """Plot a DataFrame as a table."""
    ax.axis('off')
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold', y=0.95)
