"""VGGT's native depth confidence vs the learned error head on TUM RGB-D."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import auroc, percentile_rank, sparsification, spearman
from .tum import download_sequence, load_clip, load_sequence, select_clips, sequence_dirname

log = logging.getLogger("confprobe")


# constants
DEFAULT_SEQUENCES = (
    "fr1_desk", "fr2_desk", "fr3_long_office_household", "fr3_structure_notexture_far",
)


@dataclass
class TumEvalConfig:
    tum_root: str = "/content/tum"
    out_dir: str = "/content/drive/MyDrive/vggt_exp1/tum_eval"
    head_path: str = "/content/drive/MyDrive/vggt_exp1/readouts/heads/full.pt"
    sequences: tuple = DEFAULT_SEQUENCES
    clips_per_sequence: int = 4
    clip_len: int = 8
    stride: int = 10
    min_depth: float = 0.1
    max_depth: float = 10.0
    err_quantile: float = 0.8
    proj_seed: int = 0
    download: bool = True
    n_boot: int = 2000


# Per-clip evaluation
def depth_error(pred_depth: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    """Relative depth error after one median scale factor fitted on valid pixels."""
    ok = valid & (pred_depth > 1e-8) & np.isfinite(pred_depth)
    if ok.sum() < 100:
        raise ValueError("too few pixels with valid depth for scale alignment")
    s = float(np.median(gt[ok] / pred_depth[ok]))
    err = np.full(gt.shape, np.nan, np.float32)
    err[ok] = np.abs(s * pred_depth[ok] - gt[ok]) / gt[ok]
    return err, s


def clip_metrics(err: np.ndarray, confs: dict[str, np.ndarray], err_quantile: float = 0.8) -> dict:
    """Ranking metrics of each confidence source against the error on valid (finite) pixels."""
    ok = np.isfinite(err)
    e = err[ok]
    q = np.quantile(e, err_quantile)
    out = {"n_valid": int(ok.sum()), "abs_rel_mean": float(e.mean()), "abs_rel_median": float(np.median(e))}
    for name, c in confs.items():
        cv = c[ok]
        out[f"spearman_{name}"] = spearman(cv, e)
        out[f"auroc_{name}"] = auroc(-cv, e > q)
        out[f"ause_{name}"] = sparsification(e, cv)[3]
    # per view
    S = err.shape[0]
    for name, c in confs.items():
        out[f"view_spearman_{name}"] = [
            spearman(c[v][ok[v]], err[v][ok[v]]) if ok[v].sum() > 50 else float("nan") for v in range(S)
        ]
    return out


def evaluate_clip(ext, head, info, images: np.ndarray, depth: np.ndarray, cfg: TumEvalConfig, device="cpu"):
    """Run VGGT + head on one clip."""
    from .readouts import predict_maps

    pred, feats = ext.extract(images)
    valid = (depth > cfg.min_depth) & (depth < cfg.max_depth)
    err, s = depth_error(pred.depth, depth, valid)
    logerr = predict_maps(head, info, feats, pred.depth_conf, pred.world_points_conf, device=device)
    confs = {"vggt": pred.depth_conf, "head": -logerr[..., 0]}
    m = clip_metrics(err, confs, cfg.err_quantile)
    m["scale"] = s
    m["valid_frac"] = float(np.isfinite(err).mean())
    maps = {"images": images, "err": err, "vggt_conf": confs["vggt"], "head_conf": confs["head"]}
    return m, maps


# Summary
def bootstrap_mean(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def summarize(df: pd.DataFrame, n_boot: int = 2000) -> dict:
    """Mean over clips with 95% bootstrap CIs (clips resampled); deltas are head - vggt.
    Spearman/AUSE: lower is better; AUROC: higher is better."""
    out = {"n_clips": int(len(df)), "n_sequences": int(df.sequence.nunique())}
    for met in ("spearman", "auroc", "ause"):
        for src in ("vggt", "head"):
            out[f"{met}_{src}"] = bootstrap_mean(df[f"{met}_{src}"].to_numpy(), n_boot)
        out[f"{met}_delta"] = bootstrap_mean((df[f"{met}_head"] - df[f"{met}_vggt"]).to_numpy(), n_boot)
    out["frac_clips_head_better_spearman"] = float((df.spearman_head < df.spearman_vggt).mean())
    out["abs_rel_median"] = float(df.abs_rel_median.median())
    out["by_sequence"] = (
        df.groupby("sequence")[["spearman_vggt", "spearman_head", "auroc_vggt", "auroc_head", "abs_rel_median"]]
        .mean().round(4).to_dict(orient="index")
    )
    return out


# Orchestration
def list_clips(cfg: TumEvalConfig) -> list[tuple[str, int, list[int]]]:
    jobs = []
    for name in cfg.sequences:
        root = Path(cfg.tum_root) / sequence_dirname(name)
        if cfg.download:
            root = download_sequence(name, cfg.tum_root)
        seq = load_sequence(root, name)
        clips = select_clips(len(seq), cfg.clips_per_sequence, cfg.clip_len, cfg.stride)
        if len(clips) < cfg.clips_per_sequence:
            log.warning("%s: only %d of %d clips fit", name, len(clips), cfg.clips_per_sequence)
        jobs += [(name, i, frames) for i, frames in enumerate(clips)]
    return jobs


def run_tum_eval(cfg: TumEvalConfig, runner, head=None, info=None) -> tuple[pd.DataFrame, dict]:
    from .features import FeatureExtractor
    from .readouts import feature_config_for_head, load_head

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=list))
    if head is None:
        head, info = load_head(cfg.head_path)
    ext = FeatureExtractor(runner, feature_config_for_head(info, cfg.proj_seed))
    seqs = {}
    rows = []
    try:
        for name, ci, frames in list_clips(cfg):
            seq = seqs.setdefault(name, load_sequence(Path(cfg.tum_root) / sequence_dirname(name), name))
            images, depth = load_clip(seq, frames)
            m, _ = evaluate_clip(ext, head, info, images, depth, cfg, device=runner.device)
            m.update(sequence=name, clip=ci, frames=frames)
            rows.append(m)
            log.info("%s clip %d: spearman vggt %.3f  head %.3f", name, ci, m["spearman_vggt"], m["spearman_head"])
    finally:
        ext.close()
    df = pd.DataFrame(rows)
    save_clips(df, out / "clips.csv")
    summary = summarize(df, cfg.n_boot)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return df, summary


LIST_COLUMNS = ("frames", "view_spearman_vggt", "view_spearman_head")


def save_clips(df: pd.DataFrame, path: str | Path) -> None:
    """CSV with list columns stored as JSON."""
    d = df.copy()
    for c in LIST_COLUMNS:
        if c in d:
            d[c] = d[c].map(lambda v: json.dumps(list(v)))
    d.to_csv(path, index=False)


def load_clips(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, converters={c: json.loads for c in LIST_COLUMNS})


def pick_clips(df: pd.DataFrame, n_best: int = 1, n_worst: int = 1) -> list[tuple[str, pd.Series]]:
    """Clips where the head beats VGGT by the most (most negative Spearman difference) and the least."""
    d = df.assign(delta=df.spearman_head - df.spearman_vggt).sort_values("delta")
    return [("head better", r) for _, r in d.head(n_best).iterrows()] + \
           [("head worse", r) for _, r in d.tail(n_worst).iloc[::-1].iterrows()]


def pick_views(m: dict, tag: str, n: int = 3) -> list[int]:
    """Views where the difference between the two sources is largest in the clip's direction."""
    dv = np.array(m["view_spearman_head"]) - np.array(m["view_spearman_vggt"])
    dv = np.where(np.isfinite(dv), dv, 0.0)
    order = np.argsort(dv) if tag == "head better" else np.argsort(-dv)
    return sorted(int(v) for v in order[:n])
