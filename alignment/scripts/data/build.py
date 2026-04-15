#!/usr/bin/env python3
"""
Build training dataset by mapping raw -> processed samples.

SIMPLE: Just store raw source and aligned target points.
ALL preprocessing happens in model pipeline at runtime.

Creates a single HDF5 file with:
- source_points: RAW sampled_points_15k (NO preprocessing)
- target_points: aligned points from processed dataset (AS-IS)
- tooth_class, person_stem: for reference only
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import h5py
import numpy as np
from tqdm import tqdm


# Paths
RAW_HDF5 = Path("instance/datasets/base/3dteethseg_unprocessed/tooth_instances_sampled_15k_points.hdf5")
PROCESSED_HDF5 = Path("instance/datasets/base/3dteethseg_aligned/default_dataset.hdf5")
from alignment.utils.data import get_training_dataset_path
OUTPUT_PATH = get_training_dataset_path()


def build_processed_index(processed_f):
    """Build index: (tooth_class, person_stem) -> path in processed HDF5."""
    index = {}
    print("Building processed dataset index...")

    for person_idx in tqdm(list(processed_f['data'].keys())):
        person_group = processed_f[f'data/{person_idx}']
        person_stem = person_group.attrs.get('person_stem', '')

        for tooth_idx in person_group.keys():
            if not tooth_idx.isdigit():
                continue

            tooth_group = person_group[tooth_idx]
            tooth_class = str(tooth_group.attrs.get('tooth_class', ''))

            if tooth_class and person_stem:
                key = (tooth_class, person_stem)
                index[key] = f'data/{person_idx}/{tooth_idx}'

    print(f"Built index with {len(index)} entries")
    return index


def main():
    print("=" * 60)
    print("Building Training Dataset (RAW source, AS-IS target)")
    print("=" * 60)

    # Create output directory
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Open source files
    raw_f = h5py.File(str(RAW_HDF5), 'r')
    processed_f = h5py.File(str(PROCESSED_HDF5), 'r')

    # Build index
    processed_index = build_processed_index(processed_f)

    # Create output file
    out_f = h5py.File(str(OUTPUT_PATH), 'w')

    # Store source paths for reference
    out_f.attrs['raw_source'] = str(RAW_HDF5)
    out_f.attrs['processed_source'] = str(PROCESSED_HDF5)

    # Process each sample in raw dataset
    paired_count = 0
    skipped_count = 0

    tooth_types = list(raw_f.keys())
    print(f"\nProcessing {len(tooth_types)} tooth types...")

    for tooth_class in tqdm(tooth_types):
        for person_stem in raw_f[tooth_class].keys():
            key = (tooth_class, person_stem)

            # Check if this sample has a corresponding processed version
            if key not in processed_index:
                skipped_count += 1
                continue

            processed_path = processed_index[key]

            # ===========================================
            # SOURCE: RAW sampled_points_15k - NO CHANGES
            # ===========================================
            source_points = raw_f[f'{tooth_class}/{person_stem}/sampled_points_15k'][:].astype(np.float32)

            # ===========================================
            # TARGET: From processed dataset - AS-IS
            # ===========================================
            if f'{processed_path}/sampled_points_15k' in processed_f:
                target_points = processed_f[f'{processed_path}/sampled_points_15k'][:].astype(np.float32)
            else:
                target_points = processed_f[f'{processed_path}/vertices'][:].astype(np.float32)

            # ===========================================
            # TRANSFORMATION MATRIX: from processed dataset
            # T = T_workflow @ T_alignment (maps raw → canonical)
            # ===========================================
            T_gt = None
            if f'{processed_path}/transformation_matrix' in processed_f:
                T_gt = processed_f[f'{processed_path}/transformation_matrix'][:].astype(np.float64)

            # ===========================================
            # STORE
            # ===========================================
            sample_id = f"{paired_count:06d}"
            grp = out_f.create_group(sample_id)

            grp.create_dataset('source_points', data=source_points, compression='gzip')
            grp.create_dataset('target_points', data=target_points, compression='gzip')
            if T_gt is not None:
                grp.create_dataset('transformation_matrix', data=T_gt)

            grp.attrs['tooth_class'] = tooth_class
            grp.attrs['person_stem'] = person_stem

            paired_count += 1

    # Close files
    raw_f.close()
    processed_f.close()
    out_f.close()

    print("\n" + "=" * 60)
    print(f"Created training dataset: {OUTPUT_PATH}")
    print(f"  Paired samples: {paired_count}")
    print(f"  Skipped (no match): {skipped_count}")
    print("=" * 60)
    print("\nDataset contains:")
    print("  - source_points: RAW (no preprocessing)")
    print("  - target_points: AS-IS from processed")
    print("  - tooth_class, person_stem: metadata only")
    print("\nALL preprocessing happens in model pipeline!")


if __name__ == '__main__':
    main()
