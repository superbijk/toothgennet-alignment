#!/usr/bin/env python3
"""
Evaluate a session's best checkpoint and generate eval_training.pkl / eval_fdi16.pkl.

This is the post-training step that creates per-sample evaluation data for each
session. It replaces the old analyze.py -> cache -> migrate flow with a direct
session -> eval pkl flow.

For each val sample:
  - Apply random SO(3) augmentation (same as training)
  - Run model inference
  - Compute cd_target, cd_template, rotation error
  - Store aligned_points, transforms, etc.

Usage:
    # Evaluate all sessions
    python -m alignment.scripts.analysis_model.evaluate_session

    # Evaluate specific session
    python -m alignment.scripts.analysis_model.evaluate_session \\
        --session 20260324_194924__model_pointnet

    # Include FDI16 dataset
    python -m alignment.scripts.analysis_model.evaluate_session --datasets training,fdi16
"""

import sys
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from alignment.models.networks import build_model, CLASSICAL_MODELS
from alignment.models.training.dataset import (
    PairedAlignmentDataset, DEFAULT_GLOBAL_SCALE, create_stratified_split,
)
from alignment.utils.data import load_all_templates, find_session_for_model
from alignment.utils.eval_store import save_eval_pkl, eval_pkl_exists
from alignment.utils.preprocessing import (
    subsample_points, fdi_to_pair_class, PAIR_CLASS_TO_IDX, is_left_tooth,
)
from alignment.utils.registration import random_so3_rotation
from alignment.utils.metrics import compute_chamfer_numpy
from alignment.models.config import ICP_PARAMS_REAL

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_POINTS = 2048


def load_model_for_session(session_dir, templates):
    """Load best checkpoint model for a session. Handles all model types."""
    config_path = session_dir / 'config.yaml'
    with open(config_path) as f:
        config = yaml.safe_load(f)

    model_config = config.get('model', {})
    model_type = model_config.get('type', '')

    # Determine model type from session name if config is generic
    session_name = session_dir.name
    if '__model_' in session_name:
        suffix = session_name.split('__model_', 1)[1]
        from alignment.app.pipeline.align_mesh import SESSION_SUFFIX_TO_MODEL_TYPE
        model_type_from_name = SESSION_SUFFIX_TO_MODEL_TYPE.get(suffix, suffix)
    else:
        model_type_from_name = model_type

    # Classical models: no checkpoint needed
    if model_type_from_name in ('icp', 'icppca'):
        model = build_model(
            model_type=model_type_from_name,
            global_scale=DEFAULT_GLOBAL_SCALE,
            templates=templates,
        )
        return model, config, model_type_from_name, True

    # gPCA: classical wrapper around frozen PointNet
    if model_type_from_name == 'pcaicp_pointnet':
        model = build_model(
            model_type='pcaicp_pointnet',
            global_scale=DEFAULT_GLOBAL_SCALE,
            templates=templates,
        )
        # Find PointNet checkpoint
        pointnet_ckpt = model_config.get('pointnet_checkpoint', '')
        if pointnet_ckpt:
            ckpt_path = PROJECT_ROOT / pointnet_ckpt
        else:
            pn_session = find_session_for_model('pointnet')
            if pn_session:
                ckpts = sorted((pn_session / 'checkpoints').glob('step_*.pt'),
                               key=lambda p: int(p.stem.split('_')[1]), reverse=True)
                ckpt_path = ckpts[0] if ckpts else None
            else:
                ckpt_path = None
        if ckpt_path and ckpt_path.exists():
            model.load_pointnet(str(ckpt_path), device=DEVICE)
        return model, config, model_type_from_name, True

    # Neural models: load best checkpoint
    ckpt_dir = session_dir / 'checkpoints'
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"No checkpoints in {session_dir}")

    ckpts = sorted(ckpt_dir.glob('step_*.pt'),
                   key=lambda p: int(p.stem.split('_')[1]), reverse=True)
    if not ckpts:
        raise FileNotFoundError(f"No step_*.pt files in {ckpt_dir}")

    ckpt_path = ckpts[0]  # Latest = best for step-mode training
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state_dict = ckpt.get('model_state_dict', ckpt)

    build_kwargs = {
        'feature_dim': model_config.get('feature_dim', 1024),
        'dropout': 0.0,
        'use_6d_rotation': model_config.get('use_6d_rotation', True),
        'num_classes': model_config.get('num_classes', 7),
        'class_embedding_dim': model_config.get('class_embedding_dim', 64),
    }

    if model_type_from_name == 'pcaicp_pointnet_refine':
        build_kwargs['templates'] = templates
        build_kwargs['global_scale'] = DEFAULT_GLOBAL_SCALE
        model = build_model(model_type_from_name, **build_kwargs)
        # Load stage1
        stage1_ckpt = model_config.get('stage1_checkpoint', '')
        if stage1_ckpt:
            model.load_stage1(str(PROJECT_ROOT / stage1_ckpt))
        model.load_state_dict(state_dict, strict=False)
        model.templates = templates
        model.icppca.templates = templates

    elif model_type_from_name == 'pointnetlk':
        build_kwargs.pop('class_embedding_dim', None)
        build_kwargs.pop('use_6d_rotation', None)
        build_kwargs['delta'] = model_config.get('delta', 0.01)
        build_kwargs['learn_delta'] = model_config.get('learn_delta', False)
        build_kwargs['max_iter'] = model_config.get('max_iter', 10)
        model = build_model(model_type_from_name, **build_kwargs)
        model.set_templates(templates)
        model.load_state_dict(state_dict)

    elif model_type_from_name == 'pointnet_icppca':
        build_kwargs['templates'] = templates
        build_kwargs['global_scale'] = DEFAULT_GLOBAL_SCALE
        model = build_model(model_type_from_name, **build_kwargs)
        # Remap keys if needed (bare PointNet keys -> pointnet.* prefix)
        if not any(k.startswith('pointnet.') for k in state_dict):
            state_dict = {f'pointnet.{k}': v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)

    else:
        model = build_model(model_type_from_name, **build_kwargs)
        model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.train(False)
    return model, config, model_type_from_name, False


def evaluate_training_dataset(model, model_type, is_classical, templates, seed=42,
                              split='val'):
    """Evaluate on training dataset. Returns dict of per-sample results.

    Args:
        split: 'val' for validation set (1805), 'train' for training set (7255)
    """
    from alignment.utils.data import get_training_dataset_path
    dataset_path = get_training_dataset_path()
    train_ids, val_ids, _ = create_stratified_split(str(dataset_path), seed=seed)
    sample_ids = val_ids if split == 'val' else train_ids
    dataset = PairedAlignmentDataset(
        str(dataset_path), n_points=N_POINTS, augment=False, sample_ids=sample_ids)

    global_scale = DEFAULT_GLOBAL_SCALE
    rng = np.random.RandomState(seed)
    samples = {}

    for idx in range(len(dataset)):
        sample = dataset[int(idx)]
        sample_id = sample.get('sample_id', str(idx).zfill(6))
        target = sample['target_points']
        if isinstance(target, torch.Tensor):
            target = target.numpy()
        target = target.astype(np.float32)

        pair_class = sample.get('pair_class', 'U1')
        tooth_class = sample.get('tooth_class', '11')
        class_idx = sample.get('class_idx', 0)
        if isinstance(class_idx, torch.Tensor):
            class_idx = class_idx.item()

        if is_classical:
            # Classical: preprocess source, run compute_transform
            source_raw = sample.get('source_raw', sample.get('source_points'))
            if isinstance(source_raw, torch.Tensor):
                source_raw = source_raw.numpy()
            source_pp = PairedAlignmentDataset.preprocess_single(
                source_raw, tooth_class, global_scale)
            source_sub = subsample_points(source_pp, N_POINTS, seed=42)

            T = model.compute_transform(source_sub, pair_class=pair_class)
            T = T.astype(np.float32)

            from alignment.utils.transforms import apply_transform_numpy
            aligned = apply_transform_numpy(source_sub, T)

            cd_t = compute_chamfer_numpy(aligned, target[:N_POINTS])
            tmpl = templates.get(pair_class)
            cd_T = compute_chamfer_numpy(
                aligned, subsample_points(tmpl, N_POINTS, seed=42)) if tmpl is not None else None

            samples[sample_id] = {
                'aligned_points': aligned,
                'input_points': source_sub,
                'target_points': target[:N_POINTS],
                'cd_target': float(cd_t),
                'cd_template': float(cd_T) if cd_T is not None else 0.0,
                'rotation': None,
                'translation': T[:3, 3],
                'T_full': T,
                'R_aug': None,
                'pair_class': pair_class,
                'tooth_class': tooth_class,
                'split': 'val',
                'transforms': [{'step': model_type, 'T': T}],
            }
        elif model_type == 'pointnet_icppca':
            # rPointNet: preprocess source → PCA+ICP → PointNet residual
            # Model expects pre-aligned input (NOT random SO(3) augmentation)
            source_raw = sample.get('source_raw', sample.get('source_points'))
            if isinstance(source_raw, torch.Tensor):
                source_raw = source_raw.numpy()
            source_pp = PairedAlignmentDataset.preprocess_single(
                source_raw, tooth_class, global_scale)
            source_sub = subsample_points(source_pp, N_POINTS, seed=42)

            # Stage 1: PCA+ICP pre-alignment
            T_pca = model.compute_transform(source_sub, pair_class=pair_class)
            T_pca = T_pca.astype(np.float32)
            from alignment.utils.transforms import apply_transform_numpy
            prealigned = apply_transform_numpy(source_sub, T_pca)

            # Stage 2: PointNet residual correction
            x_t = torch.from_numpy(prealigned).float().unsqueeze(0)
            with torch.no_grad():
                cidx = torch.tensor([class_idx], dtype=torch.long, device=DEVICE)
                result = model(x_t.to(DEVICE), cidx)

            pred_pts = result['aligned'].cpu().numpy()[0]
            T_nn = result['transform'].cpu().numpy()[0]

            # Compose transforms: T_full = T_nn @ T_pca
            T_full = T_nn.astype(np.float64) @ T_pca.astype(np.float64)
            T_full = T_full.astype(np.float32)

            cd_t = compute_chamfer_numpy(pred_pts[:N_POINTS], target[:N_POINTS])
            tmpl = templates.get(pair_class)
            cd_T = compute_chamfer_numpy(
                pred_pts[:N_POINTS],
                subsample_points(tmpl, N_POINTS, seed=42)) if tmpl is not None else None

            samples[sample_id] = {
                'aligned_points': pred_pts[:N_POINTS],
                'input_points': source_sub,
                'target_points': target[:N_POINTS],
                'cd_target': float(cd_t),
                'cd_template': float(cd_T) if cd_T is not None else 0.0,
                'rotation': result['rotation'].cpu().numpy()[0],
                'translation': result['translation'].cpu().numpy()[0],
                'T_full': T_full,
                'R_aug': None,  # No augmentation — uses classical path
                'pair_class': pair_class,
                'tooth_class': tooth_class,
                'split': 'val',
                'transforms': [
                    {'step': 'icppca', 'T': T_pca},
                    {'step': 'nn_residual', 'T': T_nn},
                ],
            }
        else:
            # Unified source-fed neural path: covers pointnet, pointnetlk,
            # pcaicp_pointnet_refine, and any future neural method that takes
            # (points, class_idx) and returns 'transform'.  Matches the FDI16
            # neural path and the webapp's AlignmentPipeline._align_neural.
            source_raw = sample.get('source_raw', sample.get('source_points'))
            if isinstance(source_raw, torch.Tensor):
                source_raw = source_raw.numpy()
            source_pp = PairedAlignmentDataset.preprocess_single(
                source_raw, tooth_class, global_scale)
            source_sub = subsample_points(source_pp, N_POINTS, seed=42)

            R_aug = Rotation.random(random_state=rng).as_matrix().astype(np.float32)
            source_rotated = source_sub @ R_aug.T

            with torch.no_grad():
                inp = torch.from_numpy(source_rotated).float().unsqueeze(0).to(DEVICE)
                cidx = torch.tensor([class_idx], dtype=torch.long, device=DEVICE)
                result = model(inp, cidx)

            pred_pts = result['aligned'].cpu().numpy()[0]
            pred_rot = result['rotation'].cpu().numpy()[0]
            pred_t = result['translation'].cpu().numpy()[0]
            T_full = result['transform'].cpu().numpy()[0]

            cd_t = compute_chamfer_numpy(pred_pts[:N_POINTS], target[:N_POINTS])
            tmpl = templates.get(pair_class)
            cd_T = compute_chamfer_numpy(
                pred_pts[:N_POINTS],
                subsample_points(tmpl, N_POINTS, seed=42)) if tmpl is not None else None

            samples[sample_id] = {
                'aligned_points': pred_pts[:N_POINTS],
                'input_points': source_rotated[:N_POINTS],
                'target_points': target[:N_POINTS],
                'cd_target': float(cd_t),
                'cd_template': float(cd_T) if cd_T is not None else 0.0,
                'rotation': pred_rot,
                'translation': pred_t,
                'T_full': T_full,
                'R_aug': R_aug,
                'pair_class': pair_class,
                'tooth_class': tooth_class,
                'split': 'val',
                'transforms': [{'step': 'nn', 'T': T_full}],
            }

        if (idx + 1) % 200 == 0:
            print(f"    {idx + 1}/{len(dataset)} samples processed")

    return samples


def evaluate_fdi16_dataset(model, model_type, is_classical, templates, seed=42):
    """Evaluate on FDI16 dataset. Returns dict of per-sample results."""
    import h5py
    fdi16_path = PROJECT_ROOT / 'instance/datasets/processed/fdi16_dataset.hdf5'
    if not fdi16_path.exists():
        print(f"  FDI16 dataset not found: {fdi16_path}")
        return {}

    global_scale = DEFAULT_GLOBAL_SCALE
    samples = {}

    with h5py.File(str(fdi16_path), 'r') as f:
        sample_keys = list(f.keys())
        for idx, key in enumerate(sample_keys):
            grp = f[key]
            source_raw = grp['source_points'][:].astype(np.float32)
            tooth_class = grp.attrs.get('tooth_class', '16')
            if isinstance(tooth_class, bytes):
                tooth_class = tooth_class.decode()
            tooth_class = str(tooth_class)
            pair_class = fdi_to_pair_class(tooth_class)
            class_idx = PAIR_CLASS_TO_IDX.get(pair_class, 0)

            # Preprocess
            source_pp = PairedAlignmentDataset.preprocess_single(
                source_raw, tooth_class, global_scale)

            if is_classical:
                source_sub = subsample_points(source_pp, N_POINTS, seed=42)
                T = model.compute_transform(source_sub, pair_class=pair_class)
                T = T.astype(np.float32)

                from alignment.utils.transforms import apply_transform_numpy
                aligned = apply_transform_numpy(source_sub, T)

                tmpl = templates.get(pair_class)
                cd_T = compute_chamfer_numpy(
                    aligned, subsample_points(tmpl, N_POINTS, seed=42)
                ) if tmpl is not None else 0.0

                samples[key] = {
                    'aligned_points': aligned,
                    'input_points': source_sub,
                    'cd_template': float(cd_T),
                    'rotation': None,
                    'translation': T[:3, 3],
                    'T_full': T,
                    'R_aug': None,
                    'pair_class': pair_class,
                    'tooth_class': tooth_class,
                    'split': 'val',
                    'transforms': [{'step': model_type, 'T': T}],
                }
            elif model_type == 'pointnet_icppca':
                # rPointNet on FDI16: preprocess → PCA+ICP → PointNet residual
                source_sub = subsample_points(source_pp, N_POINTS, seed=42)

                T_pca = model.compute_transform(source_sub, pair_class=pair_class)
                T_pca = T_pca.astype(np.float32)
                from alignment.utils.transforms import apply_transform_numpy
                prealigned = apply_transform_numpy(source_sub, T_pca)

                with torch.no_grad():
                    inp = torch.from_numpy(prealigned).float().unsqueeze(0).to(DEVICE)
                    cidx = torch.tensor([class_idx], dtype=torch.long, device=DEVICE)
                    result = model(inp, cidx)

                pred_pts = result['aligned'].cpu().numpy()[0]
                T_nn = result['transform'].cpu().numpy()[0]
                T_full = (T_nn.astype(np.float64) @ T_pca.astype(np.float64)).astype(np.float32)

                tmpl = templates.get(pair_class)
                cd_T = compute_chamfer_numpy(
                    pred_pts[:N_POINTS],
                    subsample_points(tmpl, N_POINTS, seed=42)
                ) if tmpl is not None else 0.0

                samples[key] = {
                    'aligned_points': pred_pts[:N_POINTS],
                    'input_points': source_sub,
                    'cd_template': float(cd_T),
                    'rotation': result['rotation'].cpu().numpy()[0],
                    'translation': result['translation'].cpu().numpy()[0],
                    'T_full': T_full,
                    'R_aug': None,
                    'pair_class': pair_class,
                    'tooth_class': tooth_class,
                    'split': 'val',
                    'transforms': [
                        {'step': 'icppca', 'T': T_pca},
                        {'step': 'nn_residual', 'T': T_nn},
                    ],
                }
            else:
                # Neural methods on FDI16: preprocess → random SO(3) → model
                rng_fdi16 = np.random.RandomState(seed + idx)
                R_aug = Rotation.random(random_state=rng_fdi16).as_matrix().astype(np.float32)
                source_sub = subsample_points(source_pp, N_POINTS, seed=42)
                source_rotated = source_sub @ R_aug.T

                with torch.no_grad():
                    inp = torch.from_numpy(source_rotated).float().unsqueeze(0).to(DEVICE)
                    cidx = torch.tensor([class_idx], dtype=torch.long, device=DEVICE)
                    result = model(inp, cidx)

                pred_pts = result['aligned'].cpu().numpy()[0]
                pred_rot = result['rotation'].cpu().numpy()[0]
                pred_t = result['translation'].cpu().numpy()[0]
                T_full = result['transform'].cpu().numpy()[0]

                tmpl = templates.get(pair_class)
                cd_T = compute_chamfer_numpy(
                    pred_pts[:N_POINTS],
                    subsample_points(tmpl, N_POINTS, seed=42)
                ) if tmpl is not None else 0.0

                samples[key] = {
                    'aligned_points': pred_pts[:N_POINTS],
                    'input_points': source_rotated[:N_POINTS],
                    'cd_template': float(cd_T),
                    'rotation': pred_rot,
                    'translation': pred_t,
                    'T_full': T_full,
                    'R_aug': R_aug,
                    'pair_class': pair_class,
                    'tooth_class': tooth_class,
                    'split': 'val',
                    'transforms': [{'step': 'nn', 'T': T_full}],
                }

            if (idx + 1) % 200 == 0:
                print(f"    {idx + 1}/{len(sample_keys)} FDI16 samples processed")

    return samples


def evaluate_session(session_dir, datasets=None, force=False):
    """Evaluate a session and write eval pkls.

    Args:
        datasets: list of 'train', 'val', 'fdi16'
            - train: 7255 training split samples
            - val: 1805 validation split samples
            - fdi16: 1465 external FDI16 samples
    """
    if datasets is None:
        datasets = ['val']

    session_name = session_dir.name
    print(f"\n{'='*60}")
    print(f"Evaluating: {session_name}")

    # Check if already done
    if not force:
        all_exist = all(eval_pkl_exists(session_dir, ds) for ds in datasets)
        if all_exist:
            print(f"  All eval pkls exist, skipping (use --force to recompute)")
            return

    templates = load_all_templates(n_points=N_POINTS)

    try:
        model, config, model_type, is_classical = load_model_for_session(
            session_dir, templates)
    except Exception as e:
        print(f"  Failed to load model: {e}")
        return

    print(f"  Model type: {model_type} (classical={is_classical})")

    for ds in datasets:
        if not force and eval_pkl_exists(session_dir, ds):
            print(f"  {ds}: eval pkl exists, skipping")
            continue

        print(f"  Evaluating {ds}...")
        if ds in ('train', 'val'):
            samples = evaluate_training_dataset(
                model, model_type, is_classical, templates, split=ds)
        elif ds == 'fdi16':
            samples = evaluate_fdi16_dataset(
                model, model_type, is_classical, templates)
        else:
            print(f"  Unknown dataset: {ds}")
            continue

        if samples:
            path = save_eval_pkl(session_dir, ds, samples)
            print(f"  Saved {len(samples)} samples to {path.name}")
        else:
            print(f"  No samples generated for {ds}")

    # Clean up GPU memory
    if not is_classical:
        del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate session checkpoints and generate eval pkls')
    parser.add_argument('--session', type=str, default=None,
                        help='Specific session to evaluate')
    parser.add_argument('--datasets', type=str, default='training',
                        help='Comma-separated datasets (training,fdi16)')
    parser.add_argument('--force', action='store_true',
                        help='Recompute even if eval pkls exist')
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(',')]
    sessions_dir = PROJECT_ROOT / 'instance' / 'sessions'

    if args.session:
        session_dir = sessions_dir / args.session
        if not session_dir.exists():
            print(f"Session not found: {session_dir}")
            return
        evaluate_session(session_dir, datasets, force=args.force)
    else:
        # Evaluate all active sessions
        for sd in sorted(sessions_dir.iterdir()):
            if not sd.is_dir() or not sd.name[0].isdigit():
                continue
            if sd.name.startswith('deprecated'):
                continue
            evaluate_session(sd, datasets, force=args.force)


if __name__ == '__main__':
    main()
