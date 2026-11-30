"""Frozen-VGGT feature extraction for probes and learned confidence heads.

Captures, during a normal VGGT forward pass:
  * ``dino``: the DINOv2 patch features (per frame, *no* cross-view attention) — the
    single-image control;
  * ``L<k>``: VGGT aggregator layer k (frame + global attention outputs concatenated,
    2048-d for VGGT-1B); VGGT caches layers 4, 11, 17 and 23.

Patch features are optionally reduced with a fixed, seeded Gaussian random projection
(Johnson-Lindenstrauss: linear readouts are approximately preserved) and stored as
float16 arrays of shape (S, H/14, W/14, D) per condition.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .vggt_runner import PATCH_SIZE, VGGTPrediction, VGGTRunner


@dataclass
class FeatureConfig:
    layers: tuple = ("dino", 4, 11, 17, 23)
    proj_dim: int = 512  # 0 keeps full width
    seed: int = 0


def layer_key(layer) -> str:
    return "dino" if str(layer) == "dino" else f"L{int(layer)}"


class FeatureExtractor:
    """Wraps a :class:`VGGTRunner` and records patch features with forward hooks."""

    def __init__(self, runner: VGGTRunner, cfg: FeatureConfig | None = None):
        self.runner = runner
        self.cfg = cfg or FeatureConfig()
        self.keys = [layer_key(l) for l in self.cfg.layers]
        self._captured: dict = {}
        self._proj: dict[str, torch.Tensor] = {}
        agg = runner.model.aggregator
        self._handles = [agg.register_forward_hook(self._agg_hook)]
        if "dino" in self.keys:
            self._handles.append(agg.patch_embed.register_forward_hook(self._dino_hook))

    # ---------------------------------------------------------------- hooks
    def _agg_hook(self, module, inputs, output):
        self._captured["agg"] = output  # (list of per-layer tokens or None, patch_start_idx)

    def _dino_hook(self, module, inputs, output):
        if isinstance(output, dict):
            output = output["x_norm_patchtokens"]
        self._captured["dino"] = output  # (B*S, N_patches, C)

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    # ---------------------------------------------------------------- utils
    def _project(self, key: str, x: torch.Tensor) -> torch.Tensor:
        """x: (..., C) float -> (..., proj_dim), fixed seeded projection per layer."""
        d = self.cfg.proj_dim
        if d <= 0 or x.shape[-1] <= d:
            return x
        if key not in self._proj:
            g = torch.Generator().manual_seed(self.cfg.seed * 1_000_003 + zlib.crc32(key.encode()))
            P = torch.randn(x.shape[-1], d, generator=g) / np.sqrt(d)
            self._proj[key] = P.to(x.device)
        return x @ self._proj[key]

    @torch.no_grad()
    def extract(self, images) -> tuple[VGGTPrediction, dict[str, np.ndarray]]:
        """Run VGGT once; return its prediction and {key: (S, Hp, Wp, D) float16}."""
        self._captured.clear()
        pred = self.runner.run(images)
        S, H, W = pred.depth.shape
        Hp, Wp = H // PATCH_SIZE, W // PATCH_SIZE
        tokens, start = self._captured["agg"]
        out = {}
        for layer, key in zip(self.cfg.layers, self.keys):
            if key == "dino":
                t = self._captured["dino"].float().reshape(S, Hp, Wp, -1)
            else:
                li = int(layer)
                if li >= len(tokens) or tokens[li] is None:
                    cached = [i for i, t in enumerate(tokens) if t is not None]
                    raise ValueError(f"layer {li} not cached by the aggregator (available: {cached})")
                t = tokens[li]
                t = t[0] if t.ndim == 4 else t  # drop batch dim -> (S, P, C)
                t = t[:, start:, :].float().reshape(S, Hp, Wp, -1)
            out[key] = self._project(key, t).to(torch.float16).cpu().numpy()
        self._captured.clear()
        return pred, out


# ---------------------------------------------------------------------- #
# Cache on disk
# ---------------------------------------------------------------------- #
def feature_path(features_dir: str | Path, run: str, scene_id: str, condition: str) -> Path:
    return Path(features_dir) / run / f"{scene_id}__{condition}.npz"


def save_features(path: str | Path, feats: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **feats)  # uncompressed: random projections barely compress
    tmp.replace(path)


def load_features(path: str | Path, keys: list[str] | None = None) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in (keys or z.files)}


def extract_run(exp_cfg, readout_cfg, run: str, runner: VGGTRunner, seeds=None, conditions=None, log=None) -> int:
    """Cache features for every (scene, condition) of an experiment run. Returns #conditions written."""
    import time

    from .pipeline import generate_one

    ext = FeatureExtractor(runner, FeatureConfig(tuple(readout_cfg.layers), readout_cfg.proj_dim, readout_cfg.proj_seed))
    n = 0
    try:
        for seed in seeds if seeds is not None else exp_cfg.seeds:
            sample, conds = generate_one(exp_cfg, seed)
            for cond in conds:
                if conditions and cond.name not in conditions:
                    continue
                path = feature_path(readout_cfg.features_dir, run, sample.scene_id, cond.name)
                if path.exists():
                    continue
                t0 = time.time()
                _, feats = ext.extract(cond.images)
                save_features(path, feats)
                n += 1
                if log:
                    log.info("%s %s: %.1fs -> %s", sample.scene_id, cond.name, time.time() - t0, path)
    finally:
        ext.close()
    return n
