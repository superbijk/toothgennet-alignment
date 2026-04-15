#!/usr/bin/env python3
"""Measure end-to-end inference wall time for each alignment method.

Uses AlignmentPipeline (the same entrypoint used by the webapp and
evaluate_session) so the timing reflects the actual inference path for each
method, including preprocessing, per-stage computation, and postprocessing.

Reports wall clock time per 1000 samples. Device is auto-detected (CUDA if
available, else CPU). The device is printed so the Table 2 caption can note it.
"""

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alignment.app.pipeline import AlignmentPipeline  # noqa: E402
from alignment.utils.data import get_method_to_session_map  # noqa: E402

# (method_key, display_name) — order matches Table 2
METHODS = [
    ('icp',                    'ICP'),
    ('icppca',                 'PCA'),
    ('pointnet',               'PointNet'),
    ('pointnetlk',             'PointNetLK'),
    ('pointnet_icppca',        'rPointNet'),
    ('pcaicp_pointnet',        'gPCA'),
    ('pcaicp_pointnet_refine', 'gPCA-rPointNet'),
]

# FDI numbers to sample across — one per upper-arch pair class to exercise
# every template / registration path at least once.
UPPER_ARCH_FDIS = ['11', '12', '13', '14', '15', '16', '17']

N_WARMUP = 5       # discarded, eliminates first-call JIT / CUDA context overhead
N_BENCHMARK = 50   # timed; the per-1000 extrapolation scales this up


def load_samples(n_total: int):
    """Load N (raw_points, tooth_num) samples from the unprocessed HDF5.

    Distributes samples across the 7 upper-arch FDI classes so the benchmark
    exercises each class template / registration path at least once.
    HDF5 layout: /{fdi}/{person_stem}/sampled_points_15k
    """
    import h5py
    hdf_path = (PROJECT_ROOT / 'instance' / 'datasets' / 'base' /
                '3dteethseg_unprocessed' /
                'tooth_instances_sampled_15k_points.hdf5')
    samples = []
    per_class_quota = max(1, n_total // len(UPPER_ARCH_FDIS) + 2)
    with h5py.File(hdf_path, 'r') as f:
        for fdi in UPPER_ARCH_FDIS:
            if fdi not in f:
                continue
            grp = f[fdi]
            for person_stem in list(grp.keys())[:per_class_quota]:
                sub = grp[person_stem]
                if 'sampled_points_15k' in sub:
                    pts = sub['sampled_points_15k'][:]
                    samples.append((np.asarray(pts, dtype=np.float32), fdi))
                    if len(samples) >= n_total:
                        return samples
    return samples


def benchmark_method(method_name: str, display_name: str, samples):
    """Returns wall time in seconds per 1000 samples, or None on failure."""
    print(f'\n=== {display_name} ({method_name}) ===', flush=True)
    session_map = get_method_to_session_map()
    session_dir = session_map.get(method_name)
    if session_dir is None:
        print(f'  SKIP: no session found for {method_name}', flush=True)
        return None
    try:
        pipeline = AlignmentPipeline(session=session_dir.name)
    except Exception as e:  # noqa: BLE001
        print(f'  FAIL: pipeline init error: {e}', flush=True)
        return None

    # Warm-up: discards first-call JIT / CUDA context / lazy init overhead.
    for i in range(min(N_WARMUP, len(samples))):
        pts, tn = samples[i]
        try:
            pipeline.align_points(pts, tooth_num=tn)
        except Exception as e:  # noqa: BLE001
            print(f'  WARN warm-up error: {e}', flush=True)

    # Benchmark window
    bench = samples[N_WARMUP:N_WARMUP + N_BENCHMARK]
    if not bench:
        print(f'  SKIP: no benchmark samples available', flush=True)
        return None
    fails = 0
    t0 = time.perf_counter()
    for pts, tn in bench:
        try:
            pipeline.align_points(pts, tooth_num=tn)
        except Exception:  # noqa: BLE001
            fails += 1
    t1 = time.perf_counter()

    elapsed = t1 - t0
    n_ok = len(bench) - fails
    if n_ok == 0:
        print(f'  FAIL: all samples failed', flush=True)
        return None
    per_sample = elapsed / n_ok
    per_1000 = per_sample * 1000.0
    print(f'  n={n_ok}/{len(bench)}, wall={elapsed:.2f}s, '
          f'per-sample={per_sample*1000:.1f}ms, per-1000={per_1000:.1f}s',
          flush=True)
    return per_1000


OUTPUT_CSV = (PROJECT_ROOT / 'instance' / 'analysis' / 'model_alignment' /
              'data' / 'inference_benchmarks.csv')


def main():
    import argparse
    import csv
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-save', action='store_true',
                        help='Print only; do not write inference_benchmarks.csv')
    args = parser.parse_args()

    print('Loading benchmark samples...', flush=True)
    samples = load_samples(N_WARMUP + N_BENCHMARK + 5)
    print(f'Loaded {len(samples)} samples', flush=True)

    try:
        import torch
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f'Default device: {dev}', flush=True)
    except ImportError:
        dev = 'unknown'

    results = {}
    for method_name, display_name in METHODS:
        per_1000 = benchmark_method(method_name, display_name, samples)
        results[(method_name, display_name)] = per_1000

    print('\n\n=== Summary ===', flush=True)
    print(f'{"Method":25s} Per 1000 samples')
    print('-' * 45)
    for (m, d), t in results.items():
        if t is None:
            print(f'{d:25s} n/a')
        else:
            print(f'{d:25s} {t:.1f} s')

    if not args.no_save:
        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
        with OUTPUT_CSV.open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['method_key', 'display_name', 'n_warmup',
                             'n_benchmark', 'per_1000_seconds', 'device', 'timestamp'])
            for (method_name, display_name), per_1000 in results.items():
                writer.writerow([method_name, display_name, N_WARMUP,
                                 N_BENCHMARK,
                                 f'{per_1000:.1f}' if per_1000 is not None else '',
                                 dev, timestamp])
        print(f'\nWrote {OUTPUT_CSV}')


if __name__ == '__main__':
    main()
