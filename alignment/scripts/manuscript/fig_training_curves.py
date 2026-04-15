"""Generate Supplementary Figure 1: Training convergence curves.

Layout: 3 rows × 2 columns (top row spans full width):
    Row 1: [Training Loss] (full width)
    Row 2: [Validation CD Target] [Validation CD Template]
    Row 3: [Validation Geodesic Rotation Error] (full width or left panel)

Data sources:
    - metrics.csv (per session): unified train + val rows with rotation_error_deg column
      Train rows have loss, cd_target, cd_template; val rows have cd_target, cd_template, rotation_error_deg

Colors match fig_rotation_error.py METHOD_COLORS. Non-trainable methods
(ICP, PCA, gPCA) shown as horizontal dashed lines on CD and rotation panels.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Trainable method sessions
SESSIONS = {
    'PointNet': 'instance/sessions/20260324_194924__model_pointnet',
    'PointNetLK': 'instance/sessions/20260326_024658__model_pointnetlk_official',
    'rPointNet': 'instance/sessions/20260325_135348__model_pointnet_icppca',
    'gPCA-rPointNet': 'instance/sessions/20260326_210015__model_pcaicp_pointnet_refine',
}

COLORS = {
    'PointNet': '#2ca02c',
    'PointNetLK': '#8c564b',
    'rPointNet': '#ff7f0e',
    'gPCA-rPointNet': '#17becf',
    'ICP': '#d62728',
    'PCA': '#9467bd',
    'gPCA': '#1f77b4',
}

# Non-trainable baselines from aggregated_stats (×10⁻³)
BASELINES_CD_TARGET = {'ICP': 2.93e-3, 'PCA': 1.84e-3, 'gPCA': 0.98e-3}
BASELINES_CD_TEMPLATE = {'ICP': 10.25e-3, 'PCA': 7.76e-3, 'gPCA': 7.81e-3}
BASELINES_ROTATION = {'ICP': 20.1, 'PCA': 30.3, 'gPCA': 5.9}

LEGEND_STYLE = {
    'frameon': True,
    'framealpha': 0.92,
    'facecolor': 'white',
    'edgecolor': '#666666',
    'borderpad': 0.55,
    'labelspacing': 0.38,
    'handlelength': 1.8,
    'handletextpad': 0.55,
    'borderaxespad': 0.5,
}

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / '.manuscript/manuscript_tooth_canonicalization/outputs/extra_materials'
FIGURES_DIR = PROJECT_ROOT / '.manuscript/manuscript_tooth_canonicalization/outputs/figures'


def load_metrics(session_dir):
    """Load unified metrics.csv with train + val rows."""
    df = pd.read_csv(session_dir / 'metrics.csv')
    df = df[df['step'] > 0].copy()
    return df


def main():
    plt.rcParams['font.size'] = 9

    fig, ((ax_loss, ax_rotation), (ax_cd_target, ax_cd_template)) = plt.subplots(2, 2, figsize=(12, 8))

    has_rotation_data = False

    for name, session_rel in SESSIONS.items():
        session_dir = PROJECT_ROOT / session_rel
        color = COLORS[name]

        df = load_metrics(session_dir)

        # Training loss from train rows
        train_df = df[df['type'] == 'train']
        if len(train_df) > 0:
            ax_loss.plot(train_df['step'], train_df['loss'], label=name, color=color,
                         linewidth=1.2, marker='o', markersize=3)

        # Validation metrics from val rows
        val_df = df[df['type'] == 'val']
        if len(val_df) > 0:
            valid = val_df.dropna(subset=['cd_target'])
            if len(valid) > 0:
                ax_cd_target.plot(valid['step'], valid['cd_target'].astype(float),
                                  label=name, color=color, linewidth=1.2, marker='o', markersize=3)
                ax_cd_template.plot(valid['step'], valid['cd_template'].astype(float),
                                    label=name, color=color, linewidth=1.2, marker='o', markersize=3)
            valid_rot = val_df.dropna(subset=['rotation_error_deg'])
            if len(valid_rot) > 0:
                ax_rotation.plot(valid_rot['step'], valid_rot['rotation_error_deg'].astype(float),
                                 label=name, color=color, linewidth=1.2, marker='o', markersize=3)
                has_rotation_data = True

    # Non-trainable baselines
    for bname, val in BASELINES_CD_TARGET.items():
        ax_cd_target.axhline(y=val, color=COLORS[bname], linestyle='--', linewidth=1.0, alpha=0.7, label=bname)
    for bname, val in BASELINES_CD_TEMPLATE.items():
        ax_cd_template.axhline(y=val, color=COLORS[bname], linestyle='--', linewidth=1.0, alpha=0.7, label=bname)
    for bname, val in BASELINES_ROTATION.items():
        ax_rotation.axhline(y=val, color=COLORS[bname], linestyle='--', linewidth=1.0, alpha=0.7, label=bname)

    # Row 1: Training Loss
    ax_loss.set_title('Training Loss', fontsize=10, fontweight='bold')
    ax_loss.set_xlabel('Training step')
    ax_loss.set_ylabel('SE(3) composition loss')
    ax_loss.set_yscale('log')
    ax_loss.legend(fontsize=8.5, loc='upper right', **LEGEND_STYLE)
    ax_loss.grid(True, alpha=0.3)

    # Row 2: CD panels with shared y-axis
    ax_cd_target.set_yscale('log')
    ax_cd_template.set_yscale('log')
    shared_ymin = min(ax_cd_target.get_ylim()[0], ax_cd_template.get_ylim()[0])
    shared_ymax = max(ax_cd_target.get_ylim()[1], ax_cd_template.get_ylim()[1])
    ax_cd_target.set_ylim(shared_ymin, shared_ymax)
    ax_cd_template.set_ylim(shared_ymin, shared_ymax)

    ax_cd_target.set_title('Validation CD Target', fontsize=10, fontweight='bold')
    ax_cd_target.set_xlabel('Training step')
    ax_cd_target.set_ylabel('Chamfer Distance (CD)')
    ax_cd_target.legend(fontsize=7.2, loc='upper right', ncol=2, **LEGEND_STYLE)
    ax_cd_target.grid(True, alpha=0.3)

    ax_cd_template.set_title('Validation CD Template', fontsize=10, fontweight='bold')
    ax_cd_template.set_xlabel('Training step')
    ax_cd_template.legend(fontsize=7.2, loc='upper right', ncol=2, **LEGEND_STYLE)
    ax_cd_template.grid(True, alpha=0.3)

    # Row 3: Rotation Error (linear scale, degree ticks)
    ax_rotation.set_title('Validation Geodesic Rotation Error', fontsize=10, fontweight='bold')
    ax_rotation.set_xlabel('Training step')
    ax_rotation.set_ylabel('Rotation error (degrees)')
    ax_rotation.set_ylim(0, 180)
    ax_rotation.set_yticks([0, 30, 60, 90, 120, 150, 180])
    ax_rotation.legend(fontsize=7.2, loc='upper right', ncol=2, **LEGEND_STYLE)
    ax_rotation.grid(True, alpha=0.3)

    if not has_rotation_data:
        ax_rotation.text(0.5, 0.5, 'No validation rotation data in metrics.csv',
                         transform=ax_rotation.transAxes, ha='center', va='center',
                         fontsize=10, color='gray')

    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    out_path = OUT_DIR / 'training_curves.png'
    fig.savefig(str(out_path), dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")

    import shutil
    fig_path = FIGURES_DIR / 'suppl_figure_1_training_curves.png'
    shutil.copy2(out_path, fig_path)
    print(f"Copied: {fig_path}")

    plt.close(fig)


if __name__ == '__main__':
    main()
