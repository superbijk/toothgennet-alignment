#!/usr/bin/env python3
"""
Cache management for model alignment analysis.

Stores all alignment results in a single pickle file for:
- Consistency across analysis runs
- Efficient reuse without re-computation
- Incremental updates with skip capability

Structure (new session-based format):
    {
        'training_dataset': {
            '20260202_002222__model_icp': {
                sample_id: {
                    'aligned_points': np.array (2048, 3),
                    'input_points': np.array (2048, 3),
                    'target_points': np.array (2048, 3),
                    'rotation': np.array (3, 3) or None,
                    'translation': np.array (3,) or None,
                    'cd': float,
                    'pair_class': str,
                    'tooth_class': str,
                    'split': str,
                },
                ...
            },
            '20260131_191003__model_pointnet': {...},
        },
        'fdi16_dataset': {...},
    }

Legacy format (method-name based, still supported for reads):
    {
        'training_dataset': {
            'icp': {...},
            'pointnet': {...},
        },
    }
"""

import pickle
from pathlib import Path
from typing import Dict, Optional, List
import numpy as np
import pandas as pd

from alignment.utils.data import find_session_for_model, get_sessions_dir


PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
CACHE_PATH = PROJECT_ROOT / "instance" / "temp" / "caches" / "model_alignment.pkl"

# Methods that are classical (no neural network, no session)
CLASSICAL_METHODS = {'icp', 'icppca'}


def is_session_id(key: str) -> bool:
    """Check if a key looks like a session ID (timestamp format)."""
    # Session IDs look like: 20260202_002222__model_icp
    return key.startswith('20') and '__model_' in key


def extract_method_from_session_id(session_id: str) -> str:
    """Extract method name from session ID.

    Example: '20260202_002222__model_icp' -> 'icp'
    """
    if '__model_' in session_id:
        return session_id.split('__model_')[1]
    return session_id


def get_session_id_for_method(method: str, sessions_dir: Path = None) -> Optional[str]:
    """Get the latest session ID for a method.

    Args:
        method: Method name (e.g., 'pointnet', 'icp')
        sessions_dir: Sessions directory path

    Returns:
        Session ID string or None if not found
    """
    if sessions_dir is None:
        sessions_dir = get_sessions_dir()

    session_path = find_session_for_model(method, sessions_dir)
    if session_path:
        return session_path.name
    return None


class AlignmentCache:
    """Manages alignment cache with hierarchical structure.

    Supports both legacy (method name) and new (session ID) key formats.
    """

    def __init__(self, cache_path: Path = None):
        self.cache_path = cache_path or CACHE_PATH
        self.data = self._load()

    def _load(self) -> Dict:
        """Load cache from disk or create empty structure."""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, 'rb') as f:
                    return pickle.load(f)
            except (EOFError, pickle.UnpicklingError) as e:
                print(f"WARNING: Cache file corrupted ({e}), starting fresh")
                return {}
        return {}

    def save(self):
        """Save cache to disk."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, 'wb') as f:
            pickle.dump(self.data, f)

    def _ensure_path(self, dataset: str, key: str):
        """Ensure nested dict structure exists."""
        if dataset not in self.data:
            self.data[dataset] = {}
        if key not in self.data[dataset]:
            self.data[dataset][key] = {}

    def _resolve_key(self, dataset: str, key: str) -> Optional[str]:
        """Resolve a key to find it in cache.

        Supports:
        1. Exact match (session ID or method name)
        2. Legacy method name lookup
        3. Session ID from method name lookup

        Args:
            dataset: Dataset name
            key: Key to look up (session ID or method name)

        Returns:
            Resolved key that exists in cache, or None
        """
        if dataset not in self.data:
            return None

        # Exact match
        if key in self.data[dataset]:
            return key

        # If key is a method name, try to find matching session ID
        if not is_session_id(key):
            # Look for session IDs that end with the method
            suffix = f'__model_{key}'
            matching_sessions = [
                k for k in self.data[dataset].keys()
                if k.endswith(suffix)
            ]
            if matching_sessions:
                # Return the latest (sorted by timestamp)
                return sorted(matching_sessions, reverse=True)[0]

        # If key is a session ID, try method name fallback
        if is_session_id(key):
            method = extract_method_from_session_id(key)
            if method in self.data[dataset]:
                return method

        return None

    def has_sample(self, dataset: str, key: str, sample_id) -> bool:
        """Check if sample exists in cache.

        Args:
            dataset: Dataset name (e.g., 'training_dataset')
            key: Session ID or method name
            sample_id: Sample identifier
        """
        sample_id = str(sample_id)
        resolved = self._resolve_key(dataset, key)
        if resolved is None:
            return False
        return sample_id in self.data[dataset][resolved]

    def get_sample(self, dataset: str, key: str, sample_id) -> Optional[Dict]:
        """Get sample data from cache.

        Args:
            dataset: Dataset name
            key: Session ID or method name
            sample_id: Sample identifier
        """
        sample_id = str(sample_id)
        resolved = self._resolve_key(dataset, key)
        if resolved is None:
            return None
        return self.data[dataset][resolved].get(sample_id)

    def add_sample(self, dataset: str, key: str, sample_id, sample_data: Dict):
        """Add sample to cache.

        Args:
            dataset: Dataset name
            key: Session ID (preferred) or method name
            sample_id: Sample identifier
            sample_data: Data dict to store
        """
        sample_id = str(sample_id)
        self._ensure_path(dataset, key)
        self.data[dataset][key][sample_id] = sample_data

    def get_all_samples(self, dataset: str, key: str) -> Dict:
        """Get all samples for a dataset/key combination."""
        resolved = self._resolve_key(dataset, key)
        if resolved is None:
            return {}
        return self.data[dataset][resolved]

    def get_sample_ids(self, dataset: str, key: str) -> List[str]:
        """Get list of cached sample IDs."""
        resolved = self._resolve_key(dataset, key)
        if resolved is None:
            return []
        return list(self.data[dataset][resolved].keys())

    def count_samples(self, dataset: str, key: str) -> int:
        """Count samples in cache."""
        return len(self.get_sample_ids(dataset, key))

    def to_dataframe(self, dataset: str, key: str) -> pd.DataFrame:
        """Convert cache to DataFrame (for CD csv compatibility)."""
        samples = self.get_all_samples(dataset, key)
        if not samples:
            return pd.DataFrame()

        records = []
        for sample_id, data in samples.items():
            records.append({
                'pair_class': data.get('pair_class', ''),
                'sample_id': sample_id,
                'tooth_class': data.get('tooth_class', ''),
                'split': data.get('split', ''),
                'cd': data.get('cd', 0.0),
            })
        return pd.DataFrame(records)

    def clear(self, dataset: str = None, key: str = None):
        """Clear cache (all, dataset, or key level)."""
        if dataset is None:
            self.data = {}
        elif key is None and dataset in self.data:
            del self.data[dataset]
        elif dataset in self.data:
            resolved = self._resolve_key(dataset, key)
            if resolved and resolved in self.data[dataset]:
                del self.data[dataset][resolved]

    def get_stats(self) -> Dict:
        """Get cache statistics."""
        stats = {}
        for dataset in self.data:
            stats[dataset] = {}
            for key in self.data[dataset]:
                stats[dataset][key] = len(self.data[dataset][key])
        return stats

    def list_keys(self, dataset: str) -> List[str]:
        """List all keys (session IDs and method names) for a dataset."""
        if dataset not in self.data:
            return []
        return list(self.data[dataset].keys())

    def migrate_method_to_session(
        self,
        dataset: str,
        method: str,
        session_id: str,
        remove_old: bool = False,
    ) -> bool:
        """Migrate data from method name key to session ID key.

        Args:
            dataset: Dataset name
            method: Old method name key
            session_id: New session ID key
            remove_old: If True, remove old method key after migration

        Returns:
            True if migration occurred, False if nothing to migrate
        """
        if dataset not in self.data:
            return False
        if method not in self.data[dataset]:
            return False
        if session_id in self.data[dataset]:
            # Target already exists, don't overwrite
            return False

        # Copy data
        self.data[dataset][session_id] = self.data[dataset][method].copy()

        if remove_old:
            del self.data[dataset][method]

        return True

    def __repr__(self):
        stats = self.get_stats()
        lines = ["AlignmentCache:"]
        for dataset, keys in stats.items():
            lines.append(f"  {dataset}:")
            for key, count in keys.items():
                lines.append(f"    {key}: {count} samples")
        return "\n".join(lines)


def print_cache_stats():
    """Print cache statistics."""
    cache = AlignmentCache()
    print(cache)


def migrate_cache_to_session_ids():
    """Migrate all method-name keys to session IDs.

    Interactive migration utility.
    """
    cache = AlignmentCache()

    print("Current cache state:")
    print(cache)
    print()

    sessions_dir = get_sessions_dir()
    migrations = []

    for dataset in cache.data:
        for key in list(cache.data[dataset].keys()):
            if not is_session_id(key):
                # This is a method name, find corresponding session
                session_id = get_session_id_for_method(key, sessions_dir)
                if session_id:
                    migrations.append((dataset, key, session_id))
                    print(f"  {dataset}/{key} -> {session_id}")
                else:
                    print(f"  {dataset}/{key} -> (no session found, will keep as-is)")

    if not migrations:
        print("No migrations needed.")
        return

    print()
    response = input("Proceed with migration? [y/N]: ")
    if response.lower() != 'y':
        print("Migration cancelled.")
        return

    for dataset, method, session_id in migrations:
        cache.migrate_method_to_session(dataset, method, session_id, remove_old=True)
        print(f"  Migrated: {dataset}/{method} -> {session_id}")

    cache.save()
    print("\nMigration complete. New cache state:")
    print(cache)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'migrate':
        migrate_cache_to_session_ids()
    else:
        print_cache_stats()
