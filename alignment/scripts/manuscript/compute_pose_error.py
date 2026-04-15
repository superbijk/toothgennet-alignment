#!/usr/bin/env python3
"""
Compute rotation and translation error from analysis cache + HDF5 ground truth.

For each sample:
  R_gt = ground truth rotation from transformation_matrix in HDF5
  R_pred = method's predicted rotation from T_full in cache
  R_error = R_gt.T @ R_pred (should be I if perfect)

Per-axis decomposition uses rotation vector (no gimbal lock):
  rotvec = [rx, ry, rz] where |rotvec| = geodesic angle

Only training_dataset (FDI16 has no per-sample ground truth transforms).

Output: instance/analysis/model_alignment/data/pose_errors.csv
"""

import sys
import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alignment.models.training.dataset import DEFAULT_GLOBAL_SCALE
from alignment.utils.preprocessing import is_left_tooth

from alignment.utils.data import get_training_dataset_path
HDF5_PATH = get_training_dataset_path()
OUTPUT_DIR = PROJECT_ROOT / "instance" / "analysis" / "model_alignment" / "data"

METHODS = ['icp', 'icppca', 'pointnet', 'pointnetlk', 'pointnet_icppca', 'pcaicp_pointnet', 'pcaicp_pointnet_refine']
GLOBAL_SCALE_INV = 1.0 / DEFAULT_GLOBAL_SCALE  # ~12.38, converts normalized to mm


def compute_T_alignment(T_stored, source_raw, tooth_class):
    """
    Extract alignment rotation in preprocessed space from HDF5 transformation_matrix.

    T_stored maps: raw (mm) → canonical (normalized)
    T_preprocess maps: raw → preprocessed (center + scale + flip)
    T_alignment = T_stored @ inv(T_preprocess) maps: preprocessed → canonical

    Args:
        T_stored: (4, 4) from HDF5 transformation_matrix
        source_raw: (N, 3) raw source points (for centroid computation)
        tooth_class: FDI tooth number (for flip determination)

    Returns:
        T_alignment: (4, 4) maps preprocessed → canonical
    """
    centroid = source_raw.mean(axis=0).astype(np.float64)
    flip = np.array([-1.0, 1.0, 1.0]) if is_left_tooth(tooth_class) else np.array([1.0, 1.0, 1.0])
    D = np.diag(DEFAULT_GLOBAL_SCALE * flip)

    T_preprocess = np.eye(4)
    T_preprocess[:3, :3] = D
    T_preprocess[:3, 3] = -D @ centroid

    return T_stored @ np.linalg.inv(T_preprocess)


def main():
    from alignment.utils.data import get_method_to_session_map
    from alignment.utils.eval_store import load_eval_pkl, eval_pkl_exists

    if not HDF5_PATH.exists():
        print(f"HDF5 not found: {HDF5_PATH}")
        return

    method_to_session = get_method_to_session_map()

    hdf5 = h5py.File(str(HDF5_PATH), 'r')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = 0

    for method in METHODS:
        session_dir = method_to_session.get(method)
        if not session_dir or not eval_pkl_exists(session_dir, 'val'):
            continue
        method_cache = load_eval_pkl(session_dir, 'val')
        if not method_cache:
            continue

        for sample_id, data in method_cache.items():
            T_full = data.get('T_full')
            aligned = data.get('aligned_points')
            target = data.get('target_points')
            pair_class = data.get('pair_class', 'unknown')
            tooth_class = data.get('tooth_class', '11')

            if T_full is None or sample_id not in hdf5:
                skipped += 1
                continue

            # Load ground truth from HDF5
            grp = hdf5[sample_id]
            if 'transformation_matrix' not in grp:
                skipped += 1
                continue

            T_stored = grp['transformation_matrix'][:].astype(np.float64)
            source_raw = grp['source_points'][:].astype(np.float32)

            # R_gt: ground truth rotation in preprocessed space
            T_alignment = compute_T_alignment(T_stored, source_raw, tooth_class)
            R_gt = T_alignment[:3, :3]
            t_gt = T_alignment[:3, 3]

            # Source-fed unified path (matches evaluate_session.py after the pipeline
            # unification).  Every neural method with R_aug now receives preprocessed
            # source rotated by R_aug, so the "effective" predicted alignment rotation
            # is R_predicted = R_model @ R_aug.  Compare against the HDF5 ground truth
            # preprocessed→canonical transform.
            #
            # Classical / hybrid-without-augmentation methods (is_classical, pointnet_icppca)
            # store R_aug=None and use R_pred = T_full[:3,:3] directly.
            R_aug = data.get('R_aug')
            T_on_pp = T_full.astype(np.float64)
            if R_aug is not None:
                R_model = T_on_pp[:3, :3]
                R_pred = R_model @ R_aug.astype(np.float64)
            else:
                R_pred = T_on_pp[:3, :3]
            t_pred = T_on_pp[:3, 3]
            R_error = R_gt.T @ R_pred
            t_error = np.linalg.norm(t_gt - t_pred)
            t_error_mm = t_error * GLOBAL_SCALE_INV

            try:
                rotvec = Rotation.from_matrix(R_error).as_rotvec()
                rx = np.degrees(rotvec[0])
                ry = np.degrees(rotvec[1])
                rz = np.degrees(rotvec[2])
                geodesic = np.degrees(np.linalg.norm(rotvec))
            except Exception:
                rx = ry = rz = geodesic = np.nan

            rows.append({
                'dataset': 'training_dataset',
                'method': method,
                'pair_class': pair_class,
                'sample_id': sample_id,
                'rotation_x_deg': rx,
                'rotation_y_deg': ry,
                'rotation_z_deg': rz,
                'rotation_total_deg': geodesic,
                'translation_norm': t_error,
                'translation_mm': t_error_mm,
            })

    hdf5.close()

    df = pd.DataFrame(rows)
    out_path = OUTPUT_DIR / "pose_errors.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} pose error entries to {out_path}")
    if skipped:
        print(f"  Skipped {skipped} samples")

    print(f"\nRotation error summary (training validation set):")
    for method in METHODS:
        ms = df[df['method'] == method]
        if ms.empty:
            continue
        r = ms['rotation_total_deg']
        rx = ms['rotation_x_deg'].abs()
        ry = ms['rotation_y_deg'].abs()
        rz = ms['rotation_z_deg'].abs()
        t = ms['translation_mm']
        print(f"  {method:20s}: total={r.mean():.2f}±{r.std():.2f}°  "
              f"X={rx.mean():.2f}±{rx.std():.2f}°  "
              f"Y={ry.mean():.2f}±{ry.std():.2f}°  "
              f"Z={rz.mean():.2f}±{rz.std():.2f}°  "
              f"trans={t.mean():.2f}±{t.std():.2f}mm")


if __name__ == '__main__':
    main()
