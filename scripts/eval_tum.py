"""Compare VGGT's native depth confidence with the learned error head on TUM RGB-D."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from confprobe.tum_eval import (
    DEFAULT_SEQUENCES, TumEvalConfig, evaluate_clip, load_clips, pick_clips, pick_views, run_tum_eval,
)
from confprobe.vggt_runner import VGGTRunner



def main():
    ap = argparse.ArgumentParser()
    d = TumEvalConfig()
    ap.add_argument("--tum-root", default=d.tum_root)
    ap.add_argument("--out", default=d.out_dir)
    ap.add_argument("--head", default=d.head_path)
    ap.add_argument("--sequences", nargs="+", default=list(DEFAULT_SEQUENCES))
    ap.add_argument("--clips-per-sequence", type=int, default=d.clips_per_sequence)
    ap.add_argument("--stride", type=int, default=d.stride)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--n-best", type=int, default=1)
    ap.add_argument("--n-worst", type=int, default=1)
    ap.add_argument("--qualitative-only", action="store_true", help="skip evaluation, reuse clips.csv")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = TumEvalConfig(tum_root=args.tum_root, out_dir=args.out, head_path=args.head,
                        sequences=tuple(args.sequences), clips_per_sequence=args.clips_per_sequence,
                        stride=args.stride, download=not args.no_download)


    runner = VGGTRunner.from_pretrained(device=args.device)
    out = Path(cfg.out_dir)
    if args.qualitative_only:
        df = load_clips(out / "clips.csv")
    else:
        df, summary = run_tum_eval(cfg, runner)
        keys = ["spearman_vggt", "spearman_head", "spearman_delta", "auroc_vggt", "auroc_head", "ause_vggt", "ause_head"]
        print(json.dumps({k: [round(x, 3) for x in summary[k]] for k in keys}, indent=1))
        print("fraction of clips where the head ranks error better:", round(summary["frac_clips_head_better_spearman"], 2))

    import matplotlib.pyplot as plt

    from confprobe.features import FeatureExtractor
    from confprobe.readouts import feature_config_for_head, load_head
    from confprobe.tum import load_clip, load_sequence, sequence_dirname
    from confprobe.visualize import plot_tum_maps

    head, info = load_head(cfg.head_path)
    ext = FeatureExtractor(runner, feature_config_for_head(info, cfg.proj_seed))
    (out / "qualitative").mkdir(exist_ok=True)
    try:
        for tag, r in pick_clips(df, args.n_best, args.n_worst):
            seq = load_sequence(Path(cfg.tum_root) / sequence_dirname(r.sequence), r.sequence)
            images, depth = load_clip(seq, list(r.frames))
            m, maps = evaluate_clip(ext, head, info, images, depth, cfg, device=runner.device)
            title = (f"{r.sequence} clip {r.clip} ({tag}): clip ρ VGGT {m['spearman_vggt']:+.2f} vs "
                     f"error head {m['spearman_head']:+.2f}   ·   dark = worst-ranked, gray = no Kinect depth")
            fig = plot_tum_maps(maps, pick_views(m, tag), title)
            p = out / "qualitative" / f"{r.sequence}_clip{r.clip}_{tag.replace(' ', '_')}.png"
            fig.savefig(p, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(p)
    finally:
        ext.close()


if __name__ == "__main__":
    main()


# python scripts/eval_tum.py
# python scripts/eval_tum.py --sequences fr1_desk fr1_room --clips-per-sequence 4 --stride 10
# python scripts/eval_tum.py --qualitative-only
