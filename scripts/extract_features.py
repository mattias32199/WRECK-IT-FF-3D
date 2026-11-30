"""Cache frozen-VGGT patch features for every (scene, condition) of an experiment run.

    python scripts/extract_features.py --config configs/colab_noise.yaml --run noise
    python scripts/extract_features.py --config configs/colab.yaml --run gray --scenes 40 50

Scenes are regenerated from their seeds if `data_dir` was wiped (identical images).
Already-cached conditions are skipped, so the script can be re-run after a disconnect.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from confprobe.config import load_config  # noqa: E402
from confprobe.features import extract_run  # noqa: E402
from confprobe.readouts import load_readout_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="experiment config of the run (data/scene settings)")
    ap.add_argument("--run", required=True, help="name of the run, e.g. noise or gray")
    ap.add_argument("--readouts", default="configs/readouts.yaml", help="features_dir / layers / proj_dim")
    ap.add_argument("--scenes", type=int, nargs=2, default=None, metavar=("START", "STOP"),
                    help="scene seed range [start, stop) (default: all scenes of the run)")
    ap.add_argument("--conditions", nargs="*", default=None, help="only these conditions")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = load_config(args.config)
    rcfg = load_readout_config(args.readouts)
    seeds = list(range(*args.scenes)) if args.scenes else cfg.seeds

    from confprobe.vggt_runner import VGGTRunner

    runner = VGGTRunner.from_pretrained(cfg.model.weights, checkpoint=cfg.model.checkpoint, device=cfg.model.device)
    n = extract_run(cfg, rcfg, args.run, runner, seeds=seeds, conditions=args.conditions, log=logging)
    logging.info("cached %d new conditions under %s/%s", n, rcfg.features_dir, args.run)


if __name__ == "__main__":
    main()
