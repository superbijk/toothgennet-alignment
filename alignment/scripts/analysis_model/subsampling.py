#!/usr/bin/env python3
"""
Consistent subsampling module for model alignment analysis.

Provides deterministic, stratified sampling of validation samples
for reproducible analysis across multiple methods.
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import h5py

from alignment.models.training.dataset import create_stratified_split
from alignment.utils.preprocessing import fdi_to_pair_class
from alignment.utils.data import get_training_dataset_path, get_fdi16_dataset_path


# Tooth classifications for balanced sampling
LEFT_TEETH = {'21', '22', '23', '24', '25', '26', '27', '28', '31', '32', '33', '34', '35', '36', '37', '38'}
PAIR_CLASSES = ['U1', 'U2', 'U3', 'U4', 'U5', 'U6', 'U7']


def get_consistent_samples(
    dataset: str,
    seed: int = 42,
    n_samples: Optional[int] = None,
    samples_per_class: Optional[int] = None,
    dataset_path: Optional[Path] = None,
) -> Tuple[List[str], Dict[str, List[Tuple[str, str]]]]:
    """Get consistent sample IDs for reproducible analysis.

    Uses stratified sampling to balance samples across tooth classes.
    For training dataset, also balances left/right side teeth within each class.

    Args:
        dataset: Dataset name ('training' or 'fdi16')
        seed: Random seed for reproducible sampling
        n_samples: Total number of samples (overrides samples_per_class)
        samples_per_class: Samples per tooth class (e.g., U1, U2, ...)
        dataset_path: Optional explicit path to dataset HDF5

    Returns:
        Tuple of:
        - List of all selected sample IDs (sorted for consistent ordering)
        - Dict mapping pair_class to list of (sample_id, tooth_class) tuples
    """
    if dataset == 'training':
        return _get_training_samples(seed, n_samples, samples_per_class, dataset_path)
    elif dataset == 'fdi16':
        return _get_fdi16_samples(seed, n_samples, samples_per_class, dataset_path)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def _get_training_samples(
    seed: int,
    n_samples: Optional[int],
    samples_per_class: Optional[int],
    dataset_path: Optional[Path],
) -> Tuple[List[str], Dict[str, List[Tuple[str, str]]]]:
    """Get stratified samples from training dataset.

    Balances:
    1. Across tooth classes (U1-U7)
    2. Between left and right side teeth within each class
    """
    if dataset_path is None:
        dataset_path = get_training_dataset_path()

    # Get validation split (consistent with training)
    _, val_ids, _ = create_stratified_split(
        str(dataset_path), train_percent=0.8, val_ratio=0.2, seed=seed
    )

    # Group by pair class and side
    right_by_class: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    left_by_class: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    with h5py.File(dataset_path, 'r') as f:
        for sample_id in val_ids:
            grp = f[sample_id]
            tooth_class = grp.attrs['tooth_class']
            pair_class = fdi_to_pair_class(tooth_class)

            if tooth_class in LEFT_TEETH:
                left_by_class[pair_class].append((sample_id, tooth_class))
            else:
                right_by_class[pair_class].append((sample_id, tooth_class))

    # Calculate samples per class
    if n_samples is not None:
        # Distribute across classes
        n_classes = len(set(right_by_class.keys()) | set(left_by_class.keys()))
        samples_per_class = max(1, n_samples // n_classes)

    # Seed RNG for deterministic shuffling
    rng = np.random.RandomState(seed)

    # Shuffle within each group
    for pair_class in right_by_class:
        rng.shuffle(right_by_class[pair_class])
    for pair_class in left_by_class:
        rng.shuffle(left_by_class[pair_class])

    # Select samples with left/right balance
    samples_by_class: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    for pair_class in sorted(set(right_by_class.keys()) | set(left_by_class.keys())):
        right_samples = right_by_class[pair_class]
        left_samples = left_by_class[pair_class]

        if samples_per_class is None:
            # Take all samples
            selected_right = right_samples
            selected_left = left_samples
        else:
            # Take half from each side (5 right, 5 left for 10 total)
            n_per_side = samples_per_class // 2
            n_extra = samples_per_class % 2
            selected_right = right_samples[:n_per_side + n_extra]
            selected_left = left_samples[:n_per_side]

        # Interleave: right, left, right, left...
        for i in range(max(len(selected_right), len(selected_left))):
            if i < len(selected_right):
                samples_by_class[pair_class].append(selected_right[i])
            if i < len(selected_left):
                samples_by_class[pair_class].append(selected_left[i])

    # Build flat list of sample IDs
    all_sample_ids = []
    for pair_class in sorted(samples_by_class.keys()):
        for sample_id, _ in samples_by_class[pair_class]:
            all_sample_ids.append(sample_id)

    return all_sample_ids, dict(samples_by_class)


def _get_fdi16_samples(
    seed: int,
    n_samples: Optional[int],
    samples_per_class: Optional[int],
    dataset_path: Optional[Path],
) -> Tuple[List[str], Dict[str, List[Tuple[str, str]]]]:
    """Get samples from FDI16 dataset (all U6)."""
    if dataset_path is None:
        dataset_path = get_fdi16_dataset_path()

    if not dataset_path.exists():
        return [], {}

    # Load all sample IDs
    with h5py.File(dataset_path, 'r') as f:
        all_sample_ids = list(f.keys())

    # Shuffle deterministically
    rng = np.random.RandomState(seed)
    shuffled_ids = all_sample_ids.copy()
    rng.shuffle(shuffled_ids)

    # Select samples
    if n_samples is not None:
        selected_ids = shuffled_ids[:n_samples]
    elif samples_per_class is not None:
        selected_ids = shuffled_ids[:samples_per_class]
    else:
        selected_ids = shuffled_ids

    # Sort for consistent ordering
    selected_ids = sorted(selected_ids, key=lambda x: int(x) if x.isdigit() else 0)

    # All are U6/FDI16
    samples_by_class = {
        'U6': [(sid, '16') for sid in selected_ids]
    }

    return selected_ids, samples_by_class


def format_subset_name(
    seed: int,
    n_samples: Optional[int] = None,
    samples_per_class: Optional[int] = None,
    pair_class: Optional[str] = None,
) -> str:
    """Generate consistent folder name for a subset.

    Format: {scope}__seed-{seed}__samples-{count}

    Examples:
        - all__seed-67__samples-200
        - U6__seed-67__samples-10
    """
    if pair_class:
        scope = pair_class
    else:
        scope = "all"

    count = n_samples if n_samples is not None else samples_per_class
    if count is None:
        count = "all"

    return f"{scope}__seed-{seed}__samples-{count}"


def get_sample_count(
    dataset: str,
    seed: int = 42,
    n_samples: Optional[int] = None,
    samples_per_class: Optional[int] = None,
) -> Dict[str, int]:
    """Get count of samples per class without loading all data.

    Returns dict mapping pair_class to sample count.
    """
    _, samples_by_class = get_consistent_samples(
        dataset=dataset,
        seed=seed,
        n_samples=n_samples,
        samples_per_class=samples_per_class,
    )
    return {pc: len(samples) for pc, samples in samples_by_class.items()}


if __name__ == '__main__':
    # Test the module
    import argparse
    parser = argparse.ArgumentParser(description='Test subsampling module')
    parser.add_argument('--dataset', type=str, default='training',
                        choices=['training', 'fdi16'])
    parser.add_argument('--seed', type=int, default=67)
    parser.add_argument('--n-samples', type=int, default=None)
    parser.add_argument('--samples-per-class', type=int, default=30)
    args = parser.parse_args()

    sample_ids, samples_by_class = get_consistent_samples(
        dataset=args.dataset,
        seed=args.seed,
        n_samples=args.n_samples,
        samples_per_class=args.samples_per_class,
    )

    print(f"Dataset: {args.dataset}")
    print(f"Seed: {args.seed}")
    print(f"Total samples: {len(sample_ids)}")
    print(f"\nSamples by class:")
    for pc in sorted(samples_by_class.keys()):
        print(f"  {pc}: {len(samples_by_class[pc])} samples")
        # Show first 3
        for sid, tc in samples_by_class[pc][:3]:
            print(f"    - {sid} ({tc})")

    # Show folder name
    folder_name = format_subset_name(
        seed=args.seed,
        n_samples=args.n_samples,
        samples_per_class=args.samples_per_class,
    )
    print(f"\nFolder name: {folder_name}")
