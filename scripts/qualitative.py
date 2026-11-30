"""Qualitative comparison maps on held-out scenes: input | true error | VGGT uncertainty |
learned-head uncertainty | support.

    python scripts/qualitative.py --config configs/colab.yaml --split gray_masked          # auto-pick scenes
    python scripts/qualitative.py --config configs/colab.yaml --scene scene_00042 --condition masked_0

Auto mode reads per_condition.csv from the readouts out_dir and renders the conditions where
the learned head beats VGGT's confidence by the most (and the least, as a counter-example).
`--config` must be the experiment config of the run the split comes from (to regenerate scenes).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from confprobe.config import load_config  # noqa: E402
from confprobe.features import FeatureConfig, FeatureExtractor  # noqa: E402
from confprobe.metrics import EvalConfig, evaluate_condition  # noqa: E402
from confprobe.pipeline import generate_one  # noqa: E402
from confprobe.readouts import load_head, load_readout_config, predict_maps  # noqa: E402
from confprobe.visualize import plot_condition_maps  # noqa: E402


def condition_maps(ext, head, info, sample, cond, device):
    pred, feats = ext.extract(cond.images)
    pix, _, _ = evaluate_condition(cond, cond.gt(sample), pred, EvalConfig(pixel_stride=1))
    S, H, W = pred.depth.shape
    logerr = predict_maps(head, info, feats, pred.depth_conf, pred.world_points_conf, device=device)
    return {
        "images": cond.images,
        "err": pix.abs_rel.to_numpy().reshape(S, H, W),
        "vggt_conf": pred.depth_conf,
        "head_conf": -logerr[..., 0],
        "support": cond.support,
        "masks": cond.masks,
    }


def pick_views(cond, n=3):
    if cond.masks.any():
        return [int(v) for v in np.argsort(-cond.masks.reshape(len(cond.masks), -1).sum(1))[:n]]
    return list(range(min(n, cond.images.shape[0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="experiment config of the run (to regenerate scenes)")
    ap.add_argument("--readouts", default="configs/readouts.yaml")
    ap.add_argument("--head", default="full")
    ap.add_argument("--split", default="gray_masked", help="test split for auto-picking scenes")
    ap.add_argument("--scene", default=None)
    ap.add_argument("--condition", default=None)
    ap.add_argument("--n-best", type=int, default=2)
    ap.add_argument("--n-worst", type=int, default=1)
    ap.add_argument("--views", type=int, nargs="*", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = load_config(args.config)
    rcfg = load_readout_config(args.readouts)
    out = Path(rcfg.out_dir) / "qualitative"
    out.mkdir(parents=True, exist_ok=True)

    if args.scene:
        jobs = [(args.scene, args.condition or "masked_0", "chosen")]
    else:
        pc = pd.read_csv(Path(rcfg.out_dir) / "per_condition.csv")
        pc = pc[pc.split == args.split].dropna(subset=["delta_full_vs_vggt"]).sort_values("delta_full_vs_vggt")
        if pc.empty:
            raise SystemExit(f"no rows for split {args.split!r} in per_condition.csv")
        jobs = [(r.scene_id, r.condition, "head better") for r in pc.head(args.n_best).itertuples()]
        jobs += [(r.scene_id, r.condition, "head worse") for r in pc.tail(args.n_worst).itertuples()]

    from confprobe.vggt_runner import VGGTRunner

    runner = VGGTRunner.from_pretrained(cfg.model.weights, checkpoint=cfg.model.checkpoint, device=cfg.model.device)
    ext = FeatureExtractor(runner, FeatureConfig(tuple(rcfg.layers), rcfg.proj_dim, rcfg.proj_seed))
    head, info = load_head(Path(rcfg.out_dir) / "heads" / f"{args.head}.pt")
    import matplotlib.pyplot as plt

    for scene_id, cond_name, tag in jobs:
        sample, conds = generate_one(cfg, int(scene_id.split("_")[-1]))
        cond = next(c for c in conds if c.name == cond_name)
        maps = condition_maps(ext, head, info, sample, cond, runner.device)
        fig = plot_condition_maps(maps, args.views or pick_views(cond),
                                  f"{scene_id} / {cond_name} ({tag}): dark = ranked among worst pixels")
        path = out / f"{scene_id}__{cond_name}__{args.head}.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
