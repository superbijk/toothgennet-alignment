#!/usr/bin/env python3
"""
Build FDI16 dataset by converting mesh files to point clouds.

Uses multiprocessing to speed up Poisson disk sampling.
Loads all results into memory, then writes to HDF5 once.

Creates an HDF5 file with:
- source_points: 15k points from Poisson disk sampling (NO preprocessing)
- vertices: original mesh vertices (for mesh rendering)
- faces: original mesh faces (for mesh rendering)
- tooth_class: '16' for all samples (FDI16 = upper first molar)

Output: instance/datasets/processed/fdi16_dataset.hdf5
"""

import sys
from pathlib import Path
from multiprocessing import Pool, cpu_count

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import h5py
import numpy as np
import trimesh
import open3d as o3d
from tqdm import tqdm


# Paths
FDI16_DIR = PROJECT_ROOT / "instance" / "datasets" / "base" / "fdi16_dataset" / "val"
OUTPUT_PATH = PROJECT_ROOT / "instance" / "datasets" / "processed" / "fdi16_dataset.hdf5"

N_POINTS = 15000


def process_mesh(ply_path: Path) -> tuple:
    """Process a single mesh file. Returns (sample_id, points, verts, faces, mesh_name) or (sample_id, None, ...)."""
    sample_id = ply_path.stem.replace('_fdi16_mesh', '').replace('_mesh', '')

    try:
        # Load mesh
        mesh = trimesh.load(str(ply_path), process=False)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)

        # Poisson disk sampling using Open3D
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
        pcd = o3d_mesh.sample_points_poisson_disk(number_of_points=N_POINTS)
        points = np.asarray(pcd.points, dtype=np.float32)

        return (sample_id, points, verts, faces, ply_path.name)

    except Exception as e:
        return (sample_id, None, None, None, str(e))


def main():
    print("=" * 60)
    print("Building FDI16 Dataset (mesh -> 15k points)")
    print("=" * 60)

    if not FDI16_DIR.exists():
        print(f"ERROR: FDI16 directory not found: {FDI16_DIR}")
        return

    # Get mesh files
    mesh_files = sorted(FDI16_DIR.glob("*_mesh.ply"))
    print(f"\nFound {len(mesh_files)} mesh files")

    if not mesh_files:
        print("ERROR: No mesh files found")
        return

    # Process with multiprocessing
    n_workers = min(cpu_count(), 16)
    print(f"Using {n_workers} workers")

    results = []
    with Pool(n_workers) as pool:
        for result in tqdm(pool.imap(process_mesh, mesh_files), total=len(mesh_files), desc="Sampling"):
            results.append(result)

    # Count successes/errors
    success_data = [(sid, pts, v, f, name) for sid, pts, v, f, name in results if pts is not None]
    errors = [(sid, err) for sid, pts, v, f, err in results if pts is None]

    print(f"\nProcessed: {len(success_data)} success, {len(errors)} errors")

    if errors:
        print("Errors:")
        for sid, err in errors[:5]:
            print(f"  {sid}: {err}")
        if len(errors) > 5:
            print(f"  ... and {len(errors) - 5} more")

    # Create output directory
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Write to HDF5
    print(f"\nWriting to {OUTPUT_PATH}...")
    with h5py.File(str(OUTPUT_PATH), 'w') as out_f:
        out_f.attrs['source_dir'] = str(FDI16_DIR)
        out_f.attrs['n_points'] = N_POINTS
        out_f.attrs['tooth_class'] = '16'
        out_f.attrs['pair_class'] = 'U6'

        for sample_id, points, verts, faces, mesh_name in tqdm(success_data, desc="Writing"):
            grp = out_f.create_group(sample_id)
            grp.create_dataset('source_points', data=points, compression='gzip')
            grp.create_dataset('vertices', data=verts, compression='gzip')
            grp.create_dataset('faces', data=faces, compression='gzip')
            grp.attrs['tooth_class'] = '16'
            grp.attrs['pair_class'] = 'U6'
            grp.attrs['mesh_file'] = mesh_name

    print("\n" + "=" * 60)
    print(f"Created FDI16 dataset: {OUTPUT_PATH}")
    print(f"  Samples: {len(success_data)}")
    print("=" * 60)


if __name__ == '__main__':
    main()
