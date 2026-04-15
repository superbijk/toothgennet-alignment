#!/usr/bin/env python3
"""
Point Cloud Visualization for ToothGenNet Alignment.

Visualizes alignment results using Open3D.
"""

import sys
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def visualize_alignment(
    source_points: np.ndarray,
    aligned_points: np.ndarray = None,
    target_points: np.ndarray = None,
    title: str = "Alignment Visualization"
):
    """
    Visualize point clouds with Open3D.
    
    Colors:
    - Source (original): Red
    - Aligned (predicted): Green
    - Target (canonical): Blue
    """
    try:
        import open3d as o3d
    except ImportError:
        print("Error: open3d not installed. Install with: pip install open3d")
        return
    
    geometries = []
    
    # Source points (red)
    source_pcd = o3d.geometry.PointCloud()
    source_pcd.points = o3d.utility.Vector3dVector(source_points)
    source_pcd.paint_uniform_color([1, 0.2, 0.2])  # Red
    geometries.append(source_pcd)
    
    # Aligned points (green)
    if aligned_points is not None:
        aligned_pcd = o3d.geometry.PointCloud()
        aligned_pcd.points = o3d.utility.Vector3dVector(aligned_points)
        aligned_pcd.paint_uniform_color([0.2, 1, 0.2])  # Green
        geometries.append(aligned_pcd)
    
    # Target points (blue)
    if target_points is not None:
        target_pcd = o3d.geometry.PointCloud()
        target_pcd.points = o3d.utility.Vector3dVector(target_points)
        target_pcd.paint_uniform_color([0.2, 0.2, 1])  # Blue
        geometries.append(target_pcd)
    
    # Add coordinate frame
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    geometries.append(coord_frame)
    
    # Visualize
    print(f"\n{title}")
    print("  Red: Source (original)")
    print("  Green: Aligned (predicted)")
    print("  Blue: Target (canonical)")
    print("\nControls: Left-click+drag to rotate, scroll to zoom, 'q' to quit")
    
    o3d.visualization.draw_geometries(
        geometries,
        window_name=title,
        width=1200,
        height=800,
    )


def visualize_from_file(filepath: str):
    """Load and visualize from .npz or .npy file."""
    filepath = Path(filepath)
    
    if filepath.suffix == '.npz':
        data = np.load(filepath)
        source = data.get('source_points', data.get('points'))
        aligned = data.get('aligned_points')
        target = data.get('target_points')
    elif filepath.suffix == '.npy':
        source = np.load(filepath)
        aligned = None
        target = None
    else:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")
    
    visualize_alignment(source, aligned, target, title=filepath.stem)


def main():
    parser = argparse.ArgumentParser(description='Visualize tooth alignment')
    parser.add_argument('file', type=str, nargs='?',
                        help='Path to .npz or .npy file with point cloud data')
    parser.add_argument('--source', type=str, help='Source points file')
    parser.add_argument('--aligned', type=str, help='Aligned points file')
    parser.add_argument('--target', type=str, help='Target points file')
    
    args = parser.parse_args()
    
    if args.file:
        visualize_from_file(args.file)
    elif args.source:
        source = np.load(args.source)
        aligned = np.load(args.aligned) if args.aligned else None
        target = np.load(args.target) if args.target else None
        visualize_alignment(source, aligned, target)
    else:
        print("Provide a file path or use --source/--aligned/--target")
        parser.print_help()


if __name__ == '__main__':
    main()
