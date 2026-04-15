#!/usr/bin/env python3
"""
Data Inspector for ToothGenNet Alignment.

Explores HDF5 datasets and visualizes samples.
"""

import sys
import argparse
import numpy as np
import h5py
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def inspect_hdf5(hdf5_path: str, show_samples: int = 5):
    """Inspect HDF5 file structure and contents."""
    print(f"\n{'='*60}")
    print(f"HDF5 Inspector: {hdf5_path}")
    print('='*60)
    
    with h5py.File(hdf5_path, 'r') as f:
        # Get all tooth groups
        tooth_groups = list(f.keys())
        print(f"\nTooth groups: {len(tooth_groups)}")
        print(f"  {', '.join(sorted(tooth_groups)[:10])}{'...' if len(tooth_groups) > 10 else ''}")
        
        # Count samples per tooth
        total_samples = 0
        samples_per_tooth = {}
        for tooth in tooth_groups:
            n = len(f[tooth].keys())
            samples_per_tooth[tooth] = n
            total_samples += n
        
        print(f"\nTotal samples: {total_samples:,}")
        
        # Show distribution
        print("\nSamples per tooth type:")
        for tooth in sorted(samples_per_tooth.keys()):
            print(f"  Tooth {tooth}: {samples_per_tooth[tooth]:,}")
        
        # Inspect sample structure
        sample_tooth = tooth_groups[0]
        sample_mesh = list(f[sample_tooth].keys())[0]
        sample_group = f[sample_tooth][sample_mesh]
        
        print(f"\nSample structure ({sample_tooth}/{sample_mesh}):")
        for key in sample_group.keys():
            data = sample_group[key]
            if hasattr(data, 'shape'):
                print(f"  {key}: shape={data.shape}, dtype={data.dtype}")
            else:
                print(f"  {key}: {type(data)}")
        
        # Show random samples
        if show_samples > 0:
            print(f"\n{'='*60}")
            print(f"Random Samples ({show_samples}):")
            print('='*60)
            
            np.random.seed(42)
            for i in range(min(show_samples, total_samples)):
                tooth = np.random.choice(tooth_groups)
                meshes = list(f[tooth].keys())
                mesh = np.random.choice(meshes)
                
                # Get points
                for key in ['sampled_points_15k', 'sampled_points', 'points']:
                    if key in f[tooth][mesh]:
                        points = f[tooth][mesh][key][:]
                        break
                else:
                    points = None
                
                if points is not None:
                    centroid = points.mean(axis=0)
                    span = points.max(axis=0) - points.min(axis=0)
                    print(f"\n  [{i+1}] {tooth}/{mesh}")
                    print(f"      Points: {points.shape}")
                    print(f"      Centroid: [{centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}]")
                    print(f"      Span: [{span[0]:.2f}, {span[1]:.2f}, {span[2]:.2f}]")


def inspect_metadata(csv_path: str):
    """Inspect metadata CSV file."""
    print(f"\n{'='*60}")
    print(f"Metadata Inspector: {csv_path}")
    print('='*60)
    
    df = pd.read_csv(csv_path)
    
    print(f"\nRows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")
    
    # Statistics
    print("\nColumn statistics:")
    for col in df.columns:
        if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            print(f"  {col}:")
            print(f"    min={df[col].min():.4f}, max={df[col].max():.4f}, mean={df[col].mean():.4f}")
    
    # Tooth distribution
    if 'tooth' in df.columns:
        print("\nSamples per tooth:")
        tooth_counts = df['tooth'].value_counts().sort_index()
        for tooth, count in tooth_counts.items():
            print(f"  Tooth {tooth}: {count:,}")
    
    # Global scale computation
    if 'span_centroid' in df.columns:
        max_span = df['span_centroid'].max()
        global_scale = 1.0 / max_span
        print(f"\nGlobal scale factor: {global_scale:.6f}")
        print(f"  (1.0 / max_span where max_span = {max_span:.4f})")


def visualize_sample(hdf5_path: str, tooth: str, mesh_stem: str):
    """Visualize a specific sample."""
    try:
        import open3d as o3d
    except ImportError:
        print("Error: open3d not installed")
        return
    
    with h5py.File(hdf5_path, 'r') as f:
        group = f[tooth][mesh_stem]
        
        # Find points key
        for key in ['sampled_points_15k', 'sampled_points', 'points']:
            if key in group:
                points = group[key][:]
                break
        else:
            print(f"No points found in {tooth}/{mesh_stem}")
            return
    
    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # Color by height (z-axis)
    z = points[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-8)
    colors = np.zeros((len(points), 3))
    colors[:, 0] = 1 - z_norm  # Red for low
    colors[:, 2] = z_norm      # Blue for high
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Add coordinate frame
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
    
    print(f"\nVisualizing: {tooth}/{mesh_stem}")
    print(f"Points: {points.shape}")
    o3d.visualization.draw_geometries(
        [pcd, coord_frame],
        window_name=f"Tooth {tooth} - {mesh_stem}",
        width=1200,
        height=800,
    )


def main():
    parser = argparse.ArgumentParser(description='Inspect ToothGenNet data')
    parser.add_argument('--hdf5', type=str, help='Path to HDF5 file')
    parser.add_argument('--metadata', type=str, help='Path to metadata CSV')
    parser.add_argument('--samples', type=int, default=5, help='Number of samples to show')
    parser.add_argument('--visualize', action='store_true', help='Visualize a random sample')
    parser.add_argument('--tooth', type=str, help='Specific tooth to visualize')
    parser.add_argument('--mesh-stem', type=str, help='Specific mesh to visualize')
    
    args = parser.parse_args()
    
    if not args.hdf5 and not args.metadata:
        # Use default paths
        default_hdf5 = "instance/datasets/base/3dteethseg_unprocessed/tooth_instances_sampled_15k_points.hdf5"
        default_csv = "instance/datasets/base/3dteethseg_aligned/metadata.csv"
        
        if Path(default_hdf5).exists():
            inspect_hdf5(default_hdf5, args.samples)
        if Path(default_csv).exists():
            inspect_metadata(default_csv)
    else:
        if args.hdf5:
            if args.visualize or (args.tooth and args.mesh_stem):
                if args.tooth and args.mesh_stem:
                    visualize_sample(args.hdf5, args.tooth, args.mesh_stem)
                else:
                    # Random sample
                    with h5py.File(args.hdf5, 'r') as f:
                        tooth = np.random.choice(list(f.keys()))
                        mesh = np.random.choice(list(f[tooth].keys()))
                    visualize_sample(args.hdf5, tooth, mesh)
            else:
                inspect_hdf5(args.hdf5, args.samples)
        
        if args.metadata:
            inspect_metadata(args.metadata)


if __name__ == '__main__':
    main()
