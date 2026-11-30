"""Replace VGGT's confidence with the learned confidence head (trained in `confprobe`, main branch).

    from wreck_it_ff_3d.models.learned_conf import run_with_learned_conf
    pred_head, pred_vggt = run_with_learned_conf(runner, scene, "full.pt")

One VGGT forward pass. Both returned `Prediction`s have identical geometry (depth, points,
cameras); only `depth_conf` / `world_points_conf` differ:
    pred_vggt: VGGT's own confidence (1 + exp(x))
    pred_head: learned confidence = 1 / (predicted relative error + 1e-3), i.e. higher = more
               confident. Rankings are what matter: `conf_mask` / `--keep-conf` (top fraction of
               pixels) works unchanged, but fixed thresholds on raw values do not transfer.

Requires `confprobe` (pip install "git+https://github.com/mattias32199/WRECK-IT-FF-3D.git@main")
and the same VGGT-1B weights the head was trained on (facebook/VGGT-1B).
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import torch

from wreck_it_ff_3d.data.scene import Scene
from wreck_it_ff_3d.models.prediction import Prediction
from wreck_it_ff_3d.models.vggt import VGGTRunner


def _feature_config(info: dict, proj_seed: int):
    """Rebuild the feature settings the head was trained with from its checkpoint."""
    from confprobe.features import FeatureConfig

    keys = info["keys"]  # e.g. ["dino", "L4", "L11", "L17", "L23"]
    layers = tuple("dino" if k == "dino" else int(k[1:]) for k in keys)
    proj_dim = info["in_dim"] // len(keys) if keys else 0
    return FeatureConfig(layers, proj_dim, proj_seed)


@torch.no_grad()
def run_with_learned_conf(
    runner: VGGTRunner,
    scene: Scene,
    head_path: str,
    proj_seed: int = 0,
) -> tuple[Prediction, Prediction]:
    """Run VGGT once on `scene`; return (prediction with learned confidence, prediction with VGGT's)."""
    from confprobe.features import FeatureExtractor
    from confprobe.readouts import load_head, predict_maps
    from confprobe.vggt_runner import VGGTRunner as FeatureRunner

    head, info = load_head(head_path)
    amp = None if runner.dtype == torch.float32 else runner.dtype
    fr = FeatureRunner(runner.model, device=runner.device, amp_dtype=amp, strict_size=False)
    ext = FeatureExtractor(fr, _feature_config(info, proj_seed)) if info["keys"] else None

    if runner.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runner.device)
    t0 = time.perf_counter()
    try:
        if ext is not None:
            p, feats = ext.extract(scene.images)
        else:
            p, feats = fr.run(scene.images), {}
    finally:
        if ext is not None:
            ext.close()  # remove hooks so `runner.model` behaves exactly as before
    logerr = predict_maps(head, info, feats, p.depth_conf, p.world_points_conf, device=runner.device)
    seconds = time.perf_counter() - t0

    images = (scene.images.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    meta = {
        "scene": scene.name,
        "image_paths": scene.image_paths,
        "model": runner.model_name,
        "dtype": str(runner.dtype).replace("torch.", ""),
        "device": torch.cuda.get_device_name(runner.device) if runner.device.type == "cuda" else "cpu",
        "seconds": round(seconds, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated(runner.device) / 1e9, 2)
        if runner.device.type == "cuda" else None,
        "confidence": "vggt",
    }
    pred_vggt = Prediction(
        extrinsics=p.extrinsic,
        intrinsics=p.intrinsic,
        depth=p.depth,
        depth_conf=p.depth_conf,
        world_points=p.world_points,
        world_points_conf=p.world_points_conf,
        images=images,
        meta=meta,
    )
    pred_head = dataclasses.replace(
        pred_vggt,
        depth_conf=np.exp(-logerr[..., 0]).astype(np.float32),
        world_points_conf=np.exp(-logerr[..., 1]).astype(np.float32),
        meta={**meta, "confidence": f"learned_head:{info['variant']}", "head_path": str(head_path)},
    )
    return pred_head, pred_vggt
