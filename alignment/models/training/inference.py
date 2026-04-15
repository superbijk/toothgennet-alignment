#!/usr/bin/env python3
"""
Inference script for ToothGenNet Alignment.

Aligns arbitrary tooth meshes to canonical pose using trained model.

Usage:
    # Single mesh
    python -m models.training.inference --checkpoint checkpoints/best.pt --mesh tooth.obj

    # From HDF5
    python -m models.training.inference --checkpoint checkpoints/best.pt --hdf5 teeth.hdf5 --tooth 11 --mesh-stem ABC123_upper

    # Batch from HDF5
    python -m models.training.inference --checkpoint checkpoints/best.pt --hdf5 teeth.hdf5 --output-dir aligned/
"""

import os
import sys
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import h5py
import trimesh

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from alignment.models.networks import AlignmentNet
from alignment.models.training.dataset import PairedAlignmentDataset, DEFAULT_GLOBAL_SCALE
from alignment.utils.preprocessing import (
    normalize_point_cloud,
    compute_global_scale,
    subsample_points,
    is_left_tooth,
    apply_sagittal_flip,
    fdi_to_pair_class,
    PAIR_CLASS_TO_IDX,
)
from alignment.utils.transforms import apply_transform_numpy, invert_transform
from alignment.utils.metrics import compute_chamfer_numpy
from alignment.models.config import get_icp_params, ICP_MAX_ITERATIONS


def load_model(checkpoint_path: str, device: torch.device) -> AlignmentNet:
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get config from checkpoint
    config = checkpoint.get('config', {})
    model_config = config.get('model', {})

    model = AlignmentNet(
        feature_dim=model_config.get('feature_dim', 1024),
        dropout=model_config.get('dropout', 0.0),  # No dropout for inference
        use_6d_rotation=model_config.get('use_6d_rotation', True),
        num_classes=model_config.get('num_classes', 7),
        class_embedding_dim=model_config.get('class_embedding_dim', 64),
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.train(False)  # Inference mode

    return model, config


def load_mesh_points(mesh_path: str, n_points: int = 15000) -> np.ndarray:
    """Load mesh and sample points."""
    mesh = trimesh.load(mesh_path, process=False)

    if hasattr(mesh, 'vertices'):
        # Use Poisson disk sampling if we have enough faces
        try:
            points, _ = trimesh.sample.sample_surface(mesh, n_points)
        except Exception:
            # Fallback to vertex sampling
            if len(mesh.vertices) >= n_points:
                indices = np.random.choice(len(mesh.vertices), n_points, replace=False)
            else:
                indices = np.random.choice(len(mesh.vertices), n_points, replace=True)
            points = mesh.vertices[indices]
    else:
        # Point cloud input
        points = np.array(mesh.vertices)

    return points.astype(np.float32)


def load_hdf5_points(
    hdf5_path: str,
    tooth_num: str,
    mesh_stem: str,
    n_points: int = 15000
) -> np.ndarray:
    """Load points from HDF5."""
    key = f'sampled_points_{n_points // 1000}k'
    with h5py.File(hdf5_path, 'r') as f:
        points = f[tooth_num][mesh_stem][key][:]
    return points.astype(np.float32)


def align_points(
    model: AlignmentNet,
    points: np.ndarray,
    global_scale: float,
    tooth_num: str = None,
    flip_left: bool = True,
    device: torch.device = torch.device('cpu'),
) -> dict:
    """
    Align a point cloud using the trained model.

    Preprocessing follows same logic as PairedAlignmentDataset.preprocess_single():
    center → scale → sagittal flip. However, this function also tracks the
    4x4 transformation matrices for composing the full alignment pipeline.

    Args:
        model: Trained AlignmentNet
        points: (N, 3) raw point cloud
        global_scale: Scale factor for normalization (use DEFAULT_GLOBAL_SCALE)
        tooth_num: Tooth number (FDI notation) for left/right flip and class conditioning
        flip_left: Apply sagittal flip to left-side teeth
        device: Compute device

    Returns:
        Dictionary with:
        - aligned_points: Aligned point cloud in original scale
        - aligned_normalized: Aligned normalized point cloud
        - normalized_points: Preprocessed points (before alignment)
        - preprocess_transform: (4, 4) preprocessing transformation
        - alignment_transform: (4, 4) neural network alignment transformation
        - final_transform: (4, 4) combined transformation (align @ preprocess)
        - quaternion: Predicted quaternion/rotation representation
        - translation: Predicted translation
    """
    # Preprocess
    normalized, preprocess_transform = normalize_point_cloud(points, global_scale)

    # Sagittal flip for left-side teeth
    if flip_left and tooth_num and is_left_tooth(tooth_num):
        normalized, preprocess_transform = apply_sagittal_flip(normalized, preprocess_transform)

    # Subsample for network
    sampled = subsample_points(normalized, 2048)

    # Get class index from tooth number
    if tooth_num:
        pair_class = fdi_to_pair_class(tooth_num)
        class_idx = PAIR_CLASS_TO_IDX.get(pair_class, 0)
    else:
        class_idx = 0  # Default to U1 if no tooth number provided

    # Run model (returns dict with rotation, translation, transform, etc.)
    with torch.no_grad():
        input_tensor = torch.from_numpy(sampled).float().unsqueeze(0).to(device)
        class_idx_tensor = torch.tensor([class_idx], dtype=torch.long, device=device)

        result = model(input_tensor, class_idx_tensor)

        quaternion = result['rotation'][0].cpu().numpy()
        translation = result['translation'][0].cpu().numpy()
        alignment_transform = result['transform'][0].cpu().numpy()

    # Apply alignment to full normalized point cloud
    aligned_normalized = apply_transform_numpy(normalized, alignment_transform)

    # Combined transformation (preprocess + alignment)
    final_transform = alignment_transform @ preprocess_transform

    # Aligned raw points
    aligned_raw = apply_transform_numpy(points, final_transform)

    return {
        'aligned_points': aligned_raw,
        'aligned_normalized': aligned_normalized,
        'normalized_points': normalized,
        'preprocess_transform': preprocess_transform,
        'alignment_transform': alignment_transform,
        'final_transform': final_transform,
        'quaternion': quaternion,
        'translation': translation,
    }


def compare_with_icp(
    source: np.ndarray,
    target: np.ndarray,
    pair_class: str = None,
    max_iterations: int = None,
) -> dict:
    """Compare neural network alignment with ICP.

    Args:
        source: Source point cloud (N, 3) in normalized coordinates
        target: Target point cloud (M, 3) in normalized coordinates
        pair_class: Tooth pair class (e.g., 'U1', 'U6') for class-specific ICP params.
                   If None, uses U6 (molar) defaults which work reasonably for all classes.
        max_iterations: Override for max ICP iterations. If None, uses config value.

    Returns:
        Dict with ICP results or empty dict if open3d unavailable.
    """
    try:
        import open3d as o3d

        # Get class-specific ICP parameters (already scaled for normalized coords)
        if pair_class:
            params = get_icp_params(pair_class, scaled=True)
        else:
            # Default to U6 (molar) params which are reasonable for comparison
            params = get_icp_params('U6', scaled=True)

        threshold = params['max_correspondence']
        icp_max_iter = max_iterations if max_iterations else ICP_MAX_ITERATIONS

        # Create point clouds
        source_pcd = o3d.geometry.PointCloud()
        source_pcd.points = o3d.utility.Vector3dVector(source)

        target_pcd = o3d.geometry.PointCloud()
        target_pcd.points = o3d.utility.Vector3dVector(target)

        # Run ICP
        result = o3d.pipelines.registration.registration_icp(
            source_pcd, target_pcd, threshold,
            np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=icp_max_iter)
        )

        # Apply ICP transform
        icp_aligned = apply_transform_numpy(source, result.transformation)

        # Compute Chamfer distances
        cd_icp = compute_chamfer_numpy(icp_aligned, target)

        return {
            'icp_transform': result.transformation,
            'icp_aligned': icp_aligned,
            'icp_fitness': result.fitness,
            'icp_rmse': result.inlier_rmse,
            'icp_chamfer': cd_icp,
        }

    except ImportError:
        print("Warning: open3d not available for ICP comparison")
        return {}


def main():
    parser = argparse.ArgumentParser(description='Align tooth meshes')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--mesh', type=str, default=None,
                        help='Path to mesh file (OBJ, PLY, etc.)')
    parser.add_argument('--hdf5', type=str, default=None,
                        help='Path to HDF5 file with sampled points')
    parser.add_argument('--metadata-csv', type=str, default=None,
                        help='Path to metadata CSV (for global scale)')
    parser.add_argument('--tooth', type=str, default=None,
                        help='Tooth number (FDI notation)')
    parser.add_argument('--mesh-stem', type=str, default=None,
                        help='Mesh stem in HDF5')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for aligned mesh/points')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for batch processing')
    parser.add_argument('--global-scale', type=float, default=None,
                        help='Global scale factor (default: compute from metadata)')
    parser.add_argument('--no-flip', action='store_true',
                        help='Disable sagittal flip for left teeth')
    parser.add_argument('--compare-icp', action='store_true',
                        help='Compare with ICP alignment')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU inference')

    args = parser.parse_args()

    # Setup device
    if args.cpu or not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cuda')
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.checkpoint}")
    model, config = load_model(args.checkpoint, device)

    # Determine global scale
    if args.global_scale:
        global_scale = args.global_scale
    elif args.metadata_csv:
        global_scale, _ = compute_global_scale(args.metadata_csv)
    elif 'data' in config and 'metadata_path' in config['data']:
        global_scale, _ = compute_global_scale(config['data']['metadata_path'])
    else:
        # Default from typical dataset
        global_scale = 0.102
        print(f"Warning: Using default global_scale={global_scale}")

    print(f"Global scale: {global_scale:.6f}")

    # Load points
    if args.mesh:
        print(f"Loading mesh from {args.mesh}")
        points = load_mesh_points(args.mesh)
        tooth_num = args.tooth
    elif args.hdf5 and args.tooth and args.mesh_stem:
        print(f"Loading from HDF5: {args.hdf5}")
        print(f"  Tooth: {args.tooth}, Mesh: {args.mesh_stem}")
        points = load_hdf5_points(args.hdf5, args.tooth, args.mesh_stem)
        tooth_num = args.tooth
    else:
        parser.error("Must provide --mesh or (--hdf5, --tooth, --mesh-stem)")
        return

    print(f"Loaded {len(points)} points")

    # Align
    print("Running alignment...")
    result = align_points(
        model, points, global_scale, tooth_num,
        flip_left=not args.no_flip,
        device=device
    )

    print(f"\nResults:")
    print(f"  Quaternion: [{', '.join(f'{x:.4f}' for x in result['quaternion'])}]")
    print(f"  Translation: [{', '.join(f'{x:.4f}' for x in result['translation'])}]")

    # Compare with ICP if requested
    if args.compare_icp:
        print("\nRunning ICP comparison...")
        # Get pair class for class-specific ICP parameters
        pair_class = fdi_to_pair_class(tooth_num) if tooth_num else None
        # Use normalized points for fair comparison
        icp_result = compare_with_icp(
            result['normalized_points'],
            result['aligned_normalized'],  # Target is our aligned result
            pair_class=pair_class
        )
        if icp_result:
            print(f"  ICP Fitness: {icp_result['icp_fitness']:.4f}")
            print(f"  ICP RMSE: {icp_result['icp_rmse']:.4f}")
            print(f"  ICP Chamfer: {icp_result['icp_chamfer']:.6f}")

    # Save output
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.suffix == '.npy':
            np.save(output_path, result['aligned_points'])
        elif output_path.suffix in ['.ply', '.obj']:
            # Save as point cloud mesh
            cloud = trimesh.points.PointCloud(result['aligned_points'])
            cloud.export(output_path)
        elif output_path.suffix == '.json':
            # Save transformation only
            output_data = {
                'quaternion': result['quaternion'].tolist(),
                'translation': result['translation'].tolist(),
                'preprocess_transform': result['preprocess_transform'].tolist(),
                'alignment_transform': result['alignment_transform'].tolist(),
                'final_transform': result['final_transform'].tolist(),
            }
            with open(output_path, 'w') as f:
                json.dump(output_data, f, indent=2)
        else:
            # Default: save as npz
            np.savez(
                output_path,
                aligned_points=result['aligned_points'],
                final_transform=result['final_transform'],
                quaternion=result['quaternion'],
                translation=result['translation'],
            )

        print(f"\nSaved to {output_path}")

    print("\nDone!")


if __name__ == '__main__':
    main()
