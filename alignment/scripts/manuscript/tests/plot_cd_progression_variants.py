#!/usr/bin/env python3
"""Render multiple CD progression layout variants in one run.

This script is meant for quick figure nudges:
    python plot_cd_progression_variants.py \
        --param pct_text_y=0.04,0.08,0.12 \
        --param header_text_y=0.62,0.66

Each combination is rendered as its own PNG using the shared panel cache.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]

import sys
sys.path.insert(0, str(PROJECT_ROOT))

from alignment.scripts.manuscript.fig_cd_progression import (  # noqa: E402
    ALL_METHODS,
    FIGURE_CACHE_PATH,
    create_cd_progression_figure,
)


def _parse_param_spec(spec: str):
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Invalid param spec: {spec}")
    name, raw_values = spec.split("=", 1)
    values = [v.strip() for v in raw_values.split(",") if v.strip()]
    if not values:
        raise argparse.ArgumentTypeError(f"No values provided for: {name}")
    parsed = []
    for value in values:
        try:
            parsed.append(float(value) if "." in value or "e" in value.lower() else int(value))
        except ValueError:
            parsed.append(value)
    return name.strip(), parsed


def _variant_suffix(overrides: dict) -> str:
    parts = []
    for key in sorted(overrides):
        val = overrides[key]
        if isinstance(val, float):
            val_s = f"{val:g}"
        else:
            val_s = str(val)
        parts.append(f"{key}={val_s}")
    return "_" + "__".join(parts) if parts else ""


def main():
    parser = argparse.ArgumentParser(description="Render multiple CD progression figure variants")
    parser.add_argument("--cd-type", default="template_overlay",
                        choices=["target", "target_overlay", "template_overlay",
                                 "fdi16_overlay", "fdi16_overlay_all", "fdi16_overlay_single"],
                        help="Which CD progression variant to render")
    parser.add_argument("--output-suffix", default="/manuscript",
                        help="Base output suffix (default: /manuscript)")
    parser.add_argument("--cache-file", default=str(FIGURE_CACHE_PATH),
                        help="Shared panel cache pickle")
    parser.add_argument("--force-cache", action="store_true",
                        help="Re-render cached image layers even if present")
    parser.add_argument("--param", action="append", default=[],
                        help="Sweep parameter spec like pct_text_y=0.04,0.08")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if not args.param:
        args.param = ["pct_text_y=0.08,0.12"]

    parsed = [_parse_param_spec(spec) for spec in args.param]
    names = [name for name, _ in parsed]
    value_lists = [vals for _, vals in parsed]

    for combo in itertools.product(*value_lists):
        overrides = {name: value for name, value in zip(names, combo)}
        suffix = args.output_suffix + _variant_suffix(overrides)
        print(f"Rendering variant: {overrides} -> {suffix}")
        create_cd_progression_figure(
            ALL_METHODS,
            suffix,
            cd_type=args.cd_type,
            verbose=args.verbose,
            cache_path=Path(args.cache_file),
            force_cache=args.force_cache,
            layout_overrides=overrides,
        )


if __name__ == "__main__":
    main()
