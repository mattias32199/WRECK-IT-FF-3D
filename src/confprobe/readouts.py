"""Readouts on frozen VGGT features: a learned confidence head and a support probe.

Data
    Training rows come from the per-pixel tables the experiment already wrote
    (``<results_dir>/pixels/<scene>__<condition>.parquet``), so targets (errors,
    support, visibility) are not recomputed. Each row's features are bilinearly
    sampled from the cached patch features (see :mod:`confprobe.features`).

Confidence head  (``train_heads``)
    Small MLP predicting per-pixel log error of the depth and point heads. Its
    confidence is ``-predicted log error``. Three variants isolate what matters:
      * ``conf_only``  VGGT's own log-confidences only (recalibration baseline)
      * ``dino``       + single-image DINO features (no cross-view information)
      * ``full``       + VGGT aggregator layers (cross-view information)

Support probe  (``run_probes``)
    Linear classifier per layer predicting geometric support (1, 2, 3, 4+) of pixels
    visible in their own view; ``position`` (polynomial in pixel coordinates) and
    DINO are controls for cues available without cross-view reasoning.
"""
from __future__ import annotations

import copy
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from .features import feature_path, layer_key, load_features
from .metrics import EvalConfig, auroc, confidence_metrics, spearman
from .vggt_runner import PATCH_SIZE

log = logging.getLogger("confprobe")

ROW_COLUMNS = [
    "scene_id", "condition", "kind", "view", "y", "x", "abs_rel", "point_err", "depth_conf", "point_conf",
    "support", "self_visible", "region_id", "target_support",
]
HEADS = ("conf_only", "dino", "full")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class SplitSpec:
    run: str  # feature-cache sub-directory (e.g. "noise", "gray")
    results_dir: str  # experiment results of that run (pixel tables)
    scenes: tuple[int, int] = (0, 50)  # scene seed range [start, stop)
    conditions: tuple[str, ...] = ("clean", "masked")  # condition-name prefixes


@dataclass
class ReadoutConfig:
    features_dir: str = "/content/features"
    out_dir: str = "results/readouts"
    layers: tuple = ("dino", 4, 11, 17, 23)
    proj_dim: int = 512
    proj_seed: int = 0
    train: SplitSpec | None = None
    val: SplitSpec | None = None
    tests: dict = field(default_factory=dict)  # name -> SplitSpec
    probe_test: tuple[str, ...] = ()  # test splits the probe is scored on (need clean + masked of the
                                     # same scenes for the paired test); default: all splits of the train run
    rows_per_condition: int = 3000
    hidden_rows_per_condition: int = 1500
    eval_rows_per_condition: int = 20000
    eval_hidden_rows_per_condition: int = 10000
    heads: tuple[str, ...] = HEADS
    hidden: int = 256
    epochs: int = 40
    batch_size: int = 4096
    lr: float = 1e-3
    weight_decay: float = 1e-4
    probe_steps: int = 500
    device: str | None = None
    seed: int = 0

    @property
    def keys(self) -> list[str]:
        return [layer_key(l) for l in self.layers]


def _split(d) -> SplitSpec:
    d = dict(d)
    for k in ("scenes", "conditions"):
        if k in d and isinstance(d[k], list):
            d[k] = tuple(d[k])
    return SplitSpec(**d)


def load_readout_config(path: str | Path | None = None, overrides: dict | None = None) -> ReadoutConfig:
    data = yaml.safe_load(Path(path).read_text()) if path else {}
    data = {**(data or {}), **(overrides or {})}
    known = {f.name for f in ReadoutConfig.__dataclass_fields__.values()}
    unknown = set(data) - known
    if unknown:
        raise KeyError(f"unknown readout config keys: {sorted(unknown)}")
    for k in ("train", "val"):
        if data.get(k) is not None:
            data[k] = _split(data[k])
    data["tests"] = {n: _split(s) for n, s in (data.get("tests") or {}).items()}
    if isinstance(data.get("probe_test"), str):
        data["probe_test"] = (data["probe_test"],)
    for k in ("layers", "heads", "probe_test"):
        if k in data and isinstance(data[k], list):
            data[k] = tuple(data[k])
    return ReadoutConfig(**data)


def _device(cfg: ReadoutConfig) -> torch.device:
    return torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))


# --------------------------------------------------------------------------- #
# Data assembly
# --------------------------------------------------------------------------- #
def list_conditions(spec: SplitSpec, features_dir: str | Path) -> list[tuple[str, str]]:
    """(scene_id, condition) pairs of a split that have both a pixel table and cached features."""
    out, missing = [], 0
    for p in sorted((Path(spec.results_dir) / "pixels").glob("*.parquet")):
        scene_id, cond = p.stem.split("__")
        seed = int(scene_id.split("_")[-1])
        if not (spec.scenes[0] <= seed < spec.scenes[1]):
            continue
        if not any(cond.startswith(c) for c in spec.conditions):
            continue
        if not feature_path(features_dir, spec.run, scene_id, cond).exists():
            missing += 1
            continue
        out.append((scene_id, cond))
    if missing:
        log.warning("%d conditions of run %r have no cached features and are skipped", missing, spec.run)
    return out


def sample_rows(df: pd.DataFrame, n_uniform: int, n_hidden: int, rng: np.random.Generator) -> pd.DataFrame:
    """Uniform sample of a condition's rows, plus extra rows hidden in their own view.

    The uniform part is keyed on pixel position (view, y, x), so different conditions of a
    scene keep the *same* pixels and can be compared pixel by pixel. ``in_uniform`` marks the
    unbiased subset (use it for population-level metrics).
    """
    n = len(df)
    if {"view", "y", "x"} <= set(df.columns):
        from .pipeline import pixel_sample_mask

        u = np.flatnonzero(pixel_sample_mask(df, min(1.0, n_uniform / max(n, 1))))
    else:
        u = rng.choice(n, size=min(n_uniform, n), replace=False)
    hid = np.flatnonzero(~df.self_visible.to_numpy())
    h = rng.choice(hid, size=min(n_hidden, len(hid)), replace=False) if len(hid) else np.array([], int)
    idx = np.union1d(u, h)
    out = df.iloc[idx].reset_index(drop=True)
    out["in_uniform"] = np.isin(idx, u)
    return out


def gather_features(feats: dict[str, np.ndarray], keys: list[str], view, y, x, device="cpu",
                    chunk: int = 65536) -> torch.Tensor:
    """Bilinearly sample patch features at pixel centers.

    feats[key]: (S, Hp, Wp, D). view/y/x: integer arrays. Returns (N, sum D) float16.
    Uses the same convention as ``F.interpolate(..., align_corners=False)`` upsampling
    from the patch grid to the pixel grid.
    """
    view, y, x = (np.asarray(a) for a in (view, y, x))
    S, Hp, Wp, _ = feats[keys[0]].shape
    H, W = Hp * PATCH_SIZE, Wp * PATCH_SIZE
    D = sum(feats[k].shape[-1] for k in keys)
    out = torch.empty((len(view), D), dtype=torch.float16)
    for v in np.unique(view):
        rows = np.flatnonzero(view == v)
        fmap = torch.cat([torch.from_numpy(feats[k][v]).to(device).float() for k in keys], -1)  # (Hp, Wp, D)
        fmap = fmap.permute(2, 0, 1)[None]  # (1, D, Hp, Wp)
        for s in range(0, len(rows), chunk):
            r = rows[s : s + chunk]
            gx = torch.from_numpy(2 * (x[r] + 0.5) / W - 1).float().to(device)
            gy = torch.from_numpy(2 * (y[r] + 0.5) / H - 1).float().to(device)
            grid = torch.stack([gx, gy], -1)[None, None]  # (1, 1, n, 2)
            smp = F.grid_sample(fmap, grid, mode="bilinear", align_corners=False, padding_mode="border")
            out[r] = smp[0, :, 0].T.to(torch.float16).cpu()
    return out


@dataclass
class RowSet:
    X: torch.Tensor  # (N, D) float16 features
    meta: pd.DataFrame  # ROW_COLUMNS + in_uniform
    slices: dict[str, tuple[int, int]]  # feature columns per layer key

    @property
    def scalars(self) -> torch.Tensor:
        m = self.meta
        return torch.from_numpy(np.stack([np.log(m.depth_conf.to_numpy(np.float64)),
                                          np.log(m.point_conf.to_numpy(np.float64))], 1)).float()

    @property
    def targets(self) -> torch.Tensor:
        m = self.meta
        return torch.from_numpy(np.stack([np.log(m.abs_rel.to_numpy(np.float64) + 1e-3),
                                          np.log(m.point_err.to_numpy(np.float64) + 1e-3)], 1)).float()

    def columns(self, keys: list[str]) -> torch.Tensor:
        if not keys:
            return self.X[:, :0]
        return torch.cat([self.X[:, slice(*self.slices[k])] for k in keys], 1)


def concat_rows(sets: list[RowSet]) -> RowSet:
    return RowSet(torch.cat([r.X for r in sets]), pd.concat([r.meta for r in sets], ignore_index=True), sets[0].slices)


def build_rows(spec: SplitSpec, cfg: ReadoutConfig, n_uniform: int, n_hidden: int, seed: int) -> RowSet:
    rng = np.random.default_rng(seed)
    keys = cfg.keys
    Xs, metas, slices = [], [], None
    conds = list_conditions(spec, cfg.features_dir)
    if not conds:
        raise FileNotFoundError(f"no usable conditions for split {spec}")
    for scene_id, cond in conds:
        df = pd.read_parquet(Path(spec.results_dir) / "pixels" / f"{scene_id}__{cond}.parquet", columns=ROW_COLUMNS)
        for c in ("scene_id", "condition", "kind"):
            df[c] = df[c].astype(str)
        rows = sample_rows(df, n_uniform, n_hidden, rng)
        feats = load_features(feature_path(cfg.features_dir, spec.run, scene_id, cond), keys)
        if slices is None:
            o, slices = 0, {}
            for k in keys:
                slices[k] = (o, o + feats[k].shape[-1])
                o += feats[k].shape[-1]
        Xs.append(gather_features(feats, keys, rows.view.to_numpy(), rows.y.to_numpy(), rows.x.to_numpy()))
        metas.append(rows)
    meta = pd.concat(metas, ignore_index=True)
    log.info("built %d rows from %d conditions (run %s)", len(meta), len(conds), spec.run)
    return RowSet(torch.cat(Xs), meta, slices)


# --------------------------------------------------------------------------- #
# Confidence head
# --------------------------------------------------------------------------- #
def head_keys(variant: str, all_keys: list[str]) -> list[str]:
    if variant == "conf_only":
        return []
    if variant == "dino":
        return [k for k in all_keys if k == "dino"]
    if variant == "full":
        return list(all_keys)
    raise ValueError(variant)


class ConfidenceHead(nn.Module):
    """MLP: [LayerNorm(features), standardized log-confidences] -> predicted log error (depth, point)."""

    def __init__(self, in_dim: int, hidden: int = 256, n_scalar: int = 2, n_out: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.norm = nn.LayerNorm(in_dim) if in_dim > 0 else None
        self.register_buffer("s_mean", torch.zeros(n_scalar))
        self.register_buffer("s_std", torch.ones(n_scalar))
        self.register_buffer("y_mean", torch.zeros(n_out))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + n_scalar, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        parts = [self.norm(x.float())] if self.norm is not None else []
        parts.append((s - self.s_mean) / self.s_std)
        return self.mlp(torch.cat(parts, -1)) + self.y_mean


def _batches(n: int, bs: int, rng: np.random.Generator | None):
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for s in range(0, n, bs):
        yield torch.from_numpy(order[s : s + bs])


@torch.no_grad()
def predict_head(head: ConfidenceHead, X: torch.Tensor, S: torch.Tensor, device, bs: int = 65536) -> torch.Tensor:
    head.eval()
    out = [head(X[b].to(device), S[b].to(device)).cpu() for b in _batches(len(X), bs, None)]
    return torch.cat(out) if out else torch.empty(0, 2)


def train_head(variant: str, train: RowSet, val: RowSet, cfg: ReadoutConfig) -> tuple[ConfidenceHead, dict]:
    device = _device(cfg)
    keys = head_keys(variant, list(train.slices))
    Xtr, Xva = train.columns(keys), val.columns(keys)
    Str, Sva = train.scalars, val.scalars
    Ytr, Yva = train.targets, val.targets
    torch.manual_seed(cfg.seed)
    head = ConfidenceHead(Xtr.shape[1], cfg.hidden).to(device)
    head.s_mean.copy_(Str.mean(0))
    head.s_std.copy_(Str.std(0).clamp(min=1e-6))
    head.y_mean.copy_(Ytr.mean(0))
    # keep the training set on the GPU when it fits (it does for the default sizes)
    on_dev = Xtr.numel() * 2 < 0.5 * (torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0)
    if on_dev:
        Xtr, Str, Ytr = Xtr.to(device), Str.to(device), Ytr.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * math.ceil(len(Xtr) / cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=max(steps, 1))
    rng = np.random.default_rng(cfg.seed)
    best, best_state, hist = float("inf"), None, []
    for ep in range(cfg.epochs):
        head.train()
        tot = 0.0
        for b in _batches(len(Xtr), cfg.batch_size, rng):
            b = b.to(Xtr.device)
            pred = head(Xtr[b].to(device), Str[b].to(device))
            loss = F.smooth_l1_loss(pred, Ytr[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        vpred = predict_head(head, Xva, Sva, device)
        vloss = F.smooth_l1_loss(vpred, Yva).item()
        hist.append({"epoch": ep, "train_loss": tot / len(Xtr), "val_loss": vloss})
        if vloss < best:
            best, best_state = vloss, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    log.info("head %-9s best val loss %.4f", variant, best)
    return head.cpu(), {"variant": variant, "keys": keys, "in_dim": int(Xtr.shape[1]), "hidden": cfg.hidden,
                        "best_val_loss": best, "history": hist}


def save_head(path: str | Path, head: ConfidenceHead, info: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "info": info}, path)


def load_head(path: str | Path) -> tuple[ConfidenceHead, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    info = ck["info"]
    head = ConfidenceHead(info["in_dim"], info["hidden"])
    head.load_state_dict(ck["state_dict"])
    return head.eval(), info


# --------------------------------------------------------------------------- #
# Evaluation of confidence sources
# --------------------------------------------------------------------------- #
def _within_condition_spearman(meta: pd.DataFrame, conf: np.ndarray, err: np.ndarray, mask: np.ndarray) -> float:
    vals = []
    for _, idx in meta[mask].groupby(["scene_id", "condition"]).indices.items():
        ii = np.flatnonzero(mask)[idx]
        r = spearman(conf[ii], err[ii])
        if np.isfinite(r):
            vals.append(r)
    return float(np.mean(vals)) if vals else float("nan")


def score_confidence(meta: pd.DataFrame, conf: np.ndarray, err: np.ndarray, ecfg: EvalConfig | None = None) -> dict:
    """Metrics for one confidence source against one error column."""
    ecfg = ecfg or EvalConfig()
    uni = meta.in_uniform.to_numpy()
    hid = ~meta.self_visible.to_numpy()
    sup = meta.support.to_numpy()
    out = {"uniform": confidence_metrics(err[uni], conf[uni], sup[uni], ecfg)}
    out["uniform"]["spearman_within_condition"] = _within_condition_spearman(meta, conf, err, uni)
    if hid.sum() > 10:
        q = np.quantile(err[hid], ecfg.err_quantile)
        out["hidden"] = {
            "n": int(hid.sum()),
            "spearman_conf_err": spearman(conf[hid], err[hid]),
            "auroc_err_quantile": auroc(-conf[hid], err[hid] > q),
            "spearman_within_condition": _within_condition_spearman(meta, conf, err, hid),
        }
        # does low confidence flag pixels the model cannot see? (AUROC is prevalence-free)
        out["auroc_flags_hidden"] = auroc(-conf, hid)
    return out


def evaluate_split(name: str, rows: RowSet, heads: dict[str, ConfidenceHead], infos: dict[str, dict],
                   cfg: ReadoutConfig) -> tuple[dict, pd.DataFrame]:
    device = _device(cfg)
    m = rows.meta
    errs = {"depth": m.abs_rel.to_numpy(), "points": m.point_err.to_numpy()}
    sources = {"vggt": {"depth": m.depth_conf.to_numpy(), "points": m.point_conf.to_numpy()}}
    for v, head in heads.items():
        p = predict_head(head.to(device), rows.columns(infos[v]["keys"]), rows.scalars, device).numpy()
        sources[v] = {"depth": -p[:, 0], "points": -p[:, 1]}
    res = {src: {t: score_confidence(m, c[t], errs[t]) for t in errs} for src, c in sources.items()}
    # per-condition depth Spearman, VGGT vs each head (for picking qualitative scenes)
    rows_out = []
    uni = m.in_uniform.to_numpy()
    for (sid, cond), idx in m[uni].groupby(["scene_id", "condition"]).indices.items():
        ii = np.flatnonzero(uni)[idx]
        row = {"split": name, "scene_id": sid, "condition": cond}
        for src, c in sources.items():
            row[f"spearman_{src}"] = spearman(c["depth"][ii], errs["depth"][ii])
        rows_out.append(row)
    per_cond = pd.DataFrame(rows_out)
    if "full" in sources and len(per_cond):
        per_cond["delta_full_vs_vggt"] = per_cond.spearman_full - per_cond.spearman_vggt
    return res, per_cond


def flatten_metrics(results: dict) -> pd.DataFrame:
    """{split: {source: {target: {group: {metric: v}}}}} -> tidy table."""
    rows = []
    for split, by_src in results.items():
        for src, by_t in by_src.items():
            for tgt, by_g in by_t.items():
                for grp, mets in by_g.items():
                    if isinstance(mets, dict):
                        for k, v in mets.items():
                            rows.append((split, src, tgt, grp, k, v))
                    else:
                        rows.append((split, src, tgt, "all", grp, mets))
    return pd.DataFrame(rows, columns=["split", "source", "target", "group", "metric", "value"])


# --------------------------------------------------------------------------- #
# Support probe
# --------------------------------------------------------------------------- #
def position_features(meta: pd.DataFrame, H: int, W: int, degree: int = 3) -> torch.Tensor:
    u = (meta.x.to_numpy() + 0.5) / W * 2 - 1
    v = (meta.y.to_numpy() + 0.5) / H * 2 - 1
    cols = [u ** i * v ** j for i in range(degree + 1) for j in range(degree + 1 - i) if i + j > 0]
    return torch.from_numpy(np.stack(cols, 1)).float()


def support_classes(meta: pd.DataFrame) -> np.ndarray:
    """Support 1, 2, 3, 4+ -> classes 0..3 (probe is defined on pixels visible in their own view)."""
    return np.clip(meta.support.to_numpy().astype(int), 1, 4) - 1


def balanced_accuracy(y: np.ndarray, p: np.ndarray, n_classes: int) -> float:
    accs = [(p[y == c] == c).mean() for c in range(n_classes) if (y == c).any()]
    return float(np.mean(accs)) if accs else float("nan")


def train_linear_probe(X: torch.Tensor, y: np.ndarray, n_classes: int, steps: int, device, seed: int = 0,
                       weight_decay: float = 1e-4):
    torch.manual_seed(seed)
    X = X.float().to(device)
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    Xn = (X - mu) / sd
    yt = torch.from_numpy(y).long().to(device)
    counts = torch.bincount(yt, minlength=n_classes).float().clamp(min=1)
    w = (counts.sum() / (n_classes * counts))  # class-balanced loss
    lin = nn.Linear(X.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=weight_decay)
    bs = 65536
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(Xn), (min(bs, len(Xn)),), generator=g).to(device)
        loss = F.cross_entropy(lin(Xn[idx]), yt[idx], weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lin.cpu(), mu.cpu(), sd.cpu()


@torch.no_grad()
def probe_predict(probe, X: torch.Tensor) -> np.ndarray:
    lin, mu, sd = probe
    logits = lin((X.float() - mu) / sd)
    return logits.softmax(-1).numpy()


def run_probes(train: RowSet, test: RowSet, cfg: ReadoutConfig, H: int, W: int) -> pd.DataFrame:
    """Per-feature-source linear support probe (classes: support 1, 2, 3, 4+; pixels visible in
    their own view).

    Reported per source:
      * balanced_acc / spearman on all visible test pixels;
      * paired test (needs clean + masked conditions of the same scenes in ``test``): for pixels of
        masked regions that are still visible in their own view, the change in the probe's expected
        support between the masked and the clean run (``d_pred_support``) next to the true change
        (``d_true_support``). The pixel's own image is identical in both runs, so per-frame features
        (DINO) cannot change; any shift must come from cross-view information.
    """
    device = _device(cfg)
    vis_tr = train.meta.self_visible.to_numpy()
    vis_te = test.meta.self_visible.to_numpy()
    ytr = support_classes(train.meta[vis_tr])
    mte = test.meta[vis_te].reset_index(drop=True)
    yte = support_classes(mte)

    # pairs: visible region pixels in masked runs <-> the same pixel in the clean run
    keys = ["scene_id", "view", "y", "x"]
    kind = mte.kind.astype(str)
    reg = mte[(mte.region_id >= 0) & (kind == "masked")].reset_index()
    cln = mte[kind == "clean"].reset_index()
    pairs = reg.merge(cln, on=keys, suffixes=("", "_clean"))
    log.info("probe: %d visible test pixels, %d masked/clean pixel pairs", len(mte), len(pairs))

    sources = {"position": (position_features(train.meta[vis_tr], H, W), position_features(mte, H, W))}
    for k in train.slices:
        sources[k] = (train.columns([k])[vis_tr], test.columns([k])[vis_te])
    rows = []
    for name, (Xa, Xb) in sources.items():
        probe = train_linear_probe(Xa, ytr, 4, cfg.probe_steps, device, cfg.seed)
        P = probe_predict(probe, Xb)
        expected = P @ np.arange(1, 5)  # expected support (1..4)
        row = {"source": name, "dim": int(Xa.shape[1]),
               "balanced_acc": balanced_accuracy(yte, P.argmax(1), 4),
               "spearman": spearman(expected, yte.astype(float)), "n_test": int(len(yte)), "chance": 0.25}
        if len(pairs):
            d_pred = expected[pairs["index"].to_numpy()] - expected[pairs["index_clean"].to_numpy()]
            d_true = (np.clip(pairs.support.to_numpy().astype(int), 1, 4)
                      - np.clip(pairs.support_clean.to_numpy().astype(int), 1, 4))  # uint8 would wrap
            row.update(n_pairs=int(len(pairs)), n_regions=int(pairs.groupby(["scene_id", "condition", "region_id"]).ngroups),
                       d_true_support=float(d_true.mean()), d_pred_support=float(d_pred.mean()),
                       d_pred_spearman=spearman(d_pred, d_true.astype(float)))
            # region-level means are the honest unit (pixels within a region are correlated)
            g = pd.DataFrame({"r": pairs.groupby(["scene_id", "condition", "region_id"]).ngroup(),
                              "p": d_pred, "t": d_true}).groupby("r").mean()
            row["d_pred_support_region_spearman"] = spearman(g.p.to_numpy(), g.t.to_numpy())
        rows.append(row)
        log.info("probe %-8s bal.acc %.3f  spearman %.3f  d_pred %s", name, row["balanced_acc"], row["spearman"],
                 f"{row.get('d_pred_support', float('nan')):+.3f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Full-resolution prediction (qualitative figures)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_maps(head: ConfidenceHead, info: dict, feats: dict[str, np.ndarray], depth_conf: np.ndarray,
                 point_conf: np.ndarray, device="cpu", chunk: int = 32768) -> np.ndarray:
    """Predicted log error for every pixel: (S, H, W, 2) [depth, point]."""
    S, H, W = depth_conf.shape
    vv, yy, xx = (a.ravel() for a in np.meshgrid(np.arange(S), np.arange(H), np.arange(W), indexing="ij"))
    scal = torch.from_numpy(np.stack([np.log(depth_conf.ravel()), np.log(point_conf.ravel())], 1)).float()
    head = head.to(device).eval()
    out = np.empty((len(vv), 2), np.float32)
    keys = info["keys"]
    for s in range(0, len(vv), chunk * 4):
        sl = slice(s, s + chunk * 4)
        X = gather_features(feats, keys, vv[sl], yy[sl], xx[sl], device=device) if keys else torch.zeros(len(vv[sl]), 0)
        out[sl] = predict_head(head, X, scal[sl], device).numpy()
    return out.reshape(S, H, W, 2)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_readouts(cfg: ReadoutConfig) -> dict:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(asdict(cfg), default=list)), sort_keys=False))
    train = build_rows(cfg.train, cfg, cfg.rows_per_condition, cfg.hidden_rows_per_condition, cfg.seed)
    val = build_rows(cfg.val, cfg, cfg.rows_per_condition, cfg.hidden_rows_per_condition, cfg.seed + 1)

    heads, infos = {}, {}
    for v in cfg.heads:
        heads[v], infos[v] = train_head(v, train, val, cfg)
        save_head(out / "heads" / f"{v}.pt", heads[v], infos[v])

    results, per_cond, tests = {}, [], {}
    for i, (name, spec) in enumerate(cfg.tests.items()):
        tests[name] = build_rows(spec, cfg, cfg.eval_rows_per_condition, cfg.eval_hidden_rows_per_condition,
                                 cfg.seed + 100 + i)
        results[name], pc = evaluate_split(name, tests[name], heads, infos, cfg)
        per_cond.append(pc)
    from .pipeline import _jsonable

    (out / "metrics.json").write_text(json.dumps(_jsonable(results), indent=2))
    flatten_metrics(results).to_csv(out / "metrics.csv", index=False)
    per_cond_df = pd.concat(per_cond, ignore_index=True) if per_cond else pd.DataFrame()
    per_cond_df.to_csv(out / "per_condition.csv", index=False)

    probe_df = pd.DataFrame()
    if tests:
        pnames = list(cfg.probe_test) or [n for n, sp in cfg.tests.items() if sp.run == cfg.train.run]
        any_feat = next(iter(train.slices))
        f0 = load_features(feature_path(cfg.features_dir, cfg.train.run,
                                        *list_conditions(cfg.train, cfg.features_dir)[0]), [any_feat])[any_feat]
        H, W = f0.shape[1] * PATCH_SIZE, f0.shape[2] * PATCH_SIZE
        probe_df = run_probes(train, concat_rows([tests[n] for n in pnames]), cfg, H, W)
        probe_df.insert(0, "test_split", "+".join(pnames))
        probe_df.to_csv(out / "probe.csv", index=False)
    return {"metrics": results, "per_condition": per_cond_df, "probe": probe_df, "infos": infos}
