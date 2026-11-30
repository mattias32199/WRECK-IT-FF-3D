"""Train the learned confidence heads and the support probe on cached features, then
evaluate them on held-out scenes.

    python scripts/train_readouts.py --readouts configs/readouts.yaml

Writes to `out_dir`: heads/*.pt, metrics.json/.csv, per_condition.csv, probe.csv, figures/.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from confprobe.readouts import load_readout_config, run_readouts  # noqa: E402
from confprobe.visualize import plot_head_comparison, plot_probe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readouts", default="configs/readouts.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_readout_config(args.readouts)
    res = run_readouts(cfg)

    out = Path(cfg.out_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    import pandas as pd

    metrics = pd.read_csv(Path(cfg.out_dir) / "metrics.csv")
    for target in ("depth", "points"):
        fig = plot_head_comparison(metrics, target)
        fig.savefig(out / f"head_comparison_{target}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
    if len(res["probe"]):
        fig = plot_probe(res["probe"])
        fig.savefig(out / "probe_support.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    # compact console summary: within-condition Spearman (more negative = better)
    m = metrics[(metrics.target == "depth") & (metrics.metric == "spearman_within_condition")]
    print(m.pivot_table(index=["split", "group"], columns="source", values="value").round(3).to_string())
    if len(res["probe"]):
        print(res["probe"][["source", "balanced_acc", "spearman"] +
                           [c for c in ("region_balanced_acc",) if c in res["probe"]]].round(3).to_string(index=False))
    print(f"outputs: {cfg.out_dir}")


if __name__ == "__main__":
    main()
