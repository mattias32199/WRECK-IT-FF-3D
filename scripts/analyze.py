"""Make figures + summary given results directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from confprobe.config import load_config
from confprobe.metrics import paired_region_deltas
from confprobe.pipeline import aggregate, load_tables
from confprobe.visualize import make_report_figures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    pix, poses = load_tables(cfg.output.results_dir, frac=cfg.eval.aggregate_frac)
    print(f"loaded {len(pix):,} pixel rows (aggregate_frac={cfg.eval.aggregate_frac})")
    aggregate(cfg, pix, poses)
    print(Path(cfg.output.results_dir) / "summary.json")
    paths = make_report_figures(pix, paired_region_deltas(pix), Path(cfg.output.results_dir) / "figures")
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()

# python scripts/analyze.py --config configs/default.yaml
