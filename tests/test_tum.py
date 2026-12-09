"""TUM RGB-D loader and real-data evaluation, tested on synthetic scenes written in TUM format."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from confprobe.dataset import generate_scene
from confprobe.readouts import ConfidenceHead, save_head
from confprobe.scene import CameraConfig, SceneConfig
from confprobe.tum import (
    associate, load_clip, load_depth, load_rgb, load_sequence, parse_sequence_name, scaled_intrinsics,
    select_clips, sequence_dirname, vggt_size,
)
from confprobe.tum_eval import (
    TumEvalConfig, clip_metrics, depth_error, load_clips, pick_clips, pick_views, run_tum_eval, evaluate_clip,
)
from confprobe.vggt_runner import VGGTRunner
from tiny_vggt import build_tiny_vggt


# constants
SEQ = "fr1_fake"


def write_fake_tum(root: Path, n_frames=40, w=160, h=120, hole_frac=0.05, seed=0) -> Path:
    """Render a synthetic camera sweep and save it in TUM RGB-D layout."""
    d = root / sequence_dirname(SEQ)
    (d / "rgb").mkdir(parents=True)
    (d / "depth").mkdir()
    s = generate_scene(seed, SceneConfig(), CameraConfig(n_views=n_frames, width=w, height=h, arc_deg=60,
                                                         angle_jitter_deg=0.5), ssaa=1)
    rng = np.random.default_rng(seed)
    rgb_lines, dep_lines = ["# rgb"], ["# depth"]
    for i in range(n_frames):
        t = 1000.0 + i / 30
        Image.fromarray(s.render.rgb[i]).save(d / "rgb" / f"{t:.6f}.png")
        dep = (s.render.depth[i] * 5000).round().astype(np.uint16)
        dep[rng.uniform(size=dep.shape) < hole_frac] = 0
        Image.fromarray(dep).save(d / "depth" / f"{t + 0.004:.6f}.png")
        rgb_lines.append(f"{t:.6f} rgb/{t:.6f}.png")
        dep_lines.append(f"{t + 0.004:.6f} depth/{t + 0.004:.6f}.png")
    dep_lines.append(f"{2000.0:.6f} depth/none.png")
    (d / "rgb.txt").write_text("\n".join(rgb_lines))
    (d / "depth.txt").write_text("\n".join(dep_lines))
    (d / "groundtruth.txt").write_text("# timestamp tx ty tz qx qy qz qw\n1000.0 0 0 0 0 0 0 1\n")
    return d


@pytest.fixture(scope="module")
def fake_tum(tmp_path_factory):
    root = tmp_path_factory.mktemp("tum")
    write_fake_tum(root)
    return root


# loader
def test_sequence_names():
    assert parse_sequence_name("fr1_desk") == (1, "desk")
    assert parse_sequence_name("rgbd_dataset_freiburg3_long_office_household") == (3, "long_office_household")
    assert sequence_dirname("fr2_desk") == "rgbd_dataset_freiburg2_desk"
    with pytest.raises(ValueError):
        parse_sequence_name("desk")


def test_associate_is_one_to_one_and_thresholded():
    a = [0.0, 0.033, 0.066, 0.1]
    b = [0.001, 0.034, 0.2]
    assert associate(a, b, 0.02) == [(0, 0), (1, 1)]
    assert associate([0.0, 0.001], [0.0005], 0.02) in ([(0, 0)], [(1, 0)])
    assert associate([], b) == []


def test_select_clips():
    clips = select_clips(200, 4, clip_len=8, stride=10)
    assert len(clips) == 2
    assert all(len(c) == 8 and np.all(np.diff(c) == 10) for c in clips)
    assert clips[0][-1] < clips[1][0]
    assert select_clips(50, 4, 8, 10) == []
    assert len(select_clips(1000, 4, 8, 10)) == 4


def test_resize_matches_vggt_preprocessing(fake_tum, tmp_path):
    seq = load_sequence(fake_tum / sequence_dirname(SEQ), SEQ)
    assert len(seq) == 40 and seq.freiburg == 1
    img = load_rgb(seq.rgb_paths[3])
    assert img.shape == (392, 518, 3) and img.dtype == np.uint8
    assert vggt_size(640, 480) == (518, 392)
    vggt = pytest.importorskip("vggt")
    from vggt.utils.load_fn import load_and_preprocess_images

    ref = load_and_preprocess_images([str(seq.rgb_paths[3])])[0].permute(1, 2, 0).numpy() * 255
    assert np.abs(ref - img.astype(float)).max() <= 1.0


def test_depth_nearest_keeps_holes_and_values(fake_tum):
    seq = load_sequence(fake_tum / sequence_dirname(SEQ), SEQ)
    raw = np.asarray(Image.open(seq.depth_paths[0]), dtype=np.float64) / 5000
    d = load_depth(seq.depth_paths[0])
    assert d.shape == (392, 518)
    vals = set(np.round(raw[raw > 0] * 5000).astype(int))
    assert set(np.round(d[d > 0].astype(np.float64) * 5000).astype(int)) <= vals
    assert 0.02 < (d == 0).mean() < 0.09


def test_scaled_intrinsics_maps_center_to_center():
    K = scaled_intrinsics(1)
    fx, fy, cx, cy = 517.3, 516.5, 318.6, 255.3
    assert K[0, 0] == pytest.approx(fx * 518 / 640, rel=1e-5) and K[1, 1] == pytest.approx(fy * 392 / 480, rel=1e-5)
    assert ((319.5 + 0.5) * 518 / 640 - 0.5) == pytest.approx(258.5)


# metrics
def test_depth_error_and_scale():
    gt = np.random.default_rng(0).uniform(1, 4, (2, 10, 12)).astype(np.float32)
    valid = gt > 0
    valid[0, 0, 0] = False
    err, s = depth_error(gt / 2.5, gt, valid)
    assert s == pytest.approx(2.5, rel=1e-5)
    assert np.nanmax(err) < 1e-5 and np.isnan(err[0, 0, 0])


def test_clip_metrics_perfect_and_reversed_confidence():
    rng = np.random.default_rng(0)
    err = rng.uniform(0, 1, (3, 20, 30)).astype(np.float32)
    err[0, :2] = np.nan
    m = clip_metrics(err, {"good": -err, "bad": err})
    assert m["spearman_good"] == pytest.approx(-1) and m["auroc_good"] == pytest.approx(1)
    assert m["ause_good"] == pytest.approx(0, abs=1e-9)
    assert m["spearman_bad"] == pytest.approx(1) and m["auroc_bad"] == pytest.approx(0)
    assert len(m["view_spearman_good"]) == 3 and m["n_valid"] == 3 * 600 - 60


def test_pick_views_direction():
    m = {"view_spearman_vggt": [-0.2, -0.2, -0.2, -0.2], "view_spearman_head": [-0.6, -0.1, -0.5, 0.1]}
    assert pick_views(m, "head better", 2) == [0, 2]
    assert pick_views(m, "head worse", 2) == [1, 3]


# end to end with the tiny real-architecture VGGT and a random head
def test_tum_eval_end_to_end(fake_tum, tmp_path):
    m = build_tiny_vggt()
    if m is None:
        pytest.skip("vggt not installed")
    runner = VGGTRunner(m, device="cpu", strict_size=False)
    torch.manual_seed(0)
    head = ConfidenceHead(3 * 16, 32)
    info = {"variant": "full", "keys": ["dino", "L1", "L3"], "in_dim": 48, "hidden": 32}
    save_head(tmp_path / "full.pt", head, info)
    cfg = TumEvalConfig(tum_root=str(fake_tum), out_dir=str(tmp_path / "out"), head_path=str(tmp_path / "full.pt"),
                        sequences=(SEQ,), clips_per_sequence=2, stride=2, download=False, n_boot=200)
    df, summary = run_tum_eval(cfg, runner)
    assert len(df) == 2 and summary["n_clips"] == 2
    for k in ("spearman_vggt", "spearman_head", "spearman_delta", "auroc_head", "ause_vggt"):
        mean, lo, hi = summary[k]
        assert lo <= mean <= hi
    assert (df.valid_frac.between(0.85, 0.99)).all()
    assert len(runner.model.aggregator._forward_hooks) == 0

    df2 = load_clips(Path(cfg.out_dir) / "clips.csv")
    assert df2.frames.iloc[0] == df.frames.iloc[0] and len(df2.view_spearman_head.iloc[0]) == 8
    from confprobe.features import FeatureExtractor
    from confprobe.readouts import feature_config_for_head
    from confprobe.visualize import plot_tum_maps

    ext = FeatureExtractor(runner, feature_config_for_head(info))
    tag, r = pick_clips(df2)[0]
    seq = load_sequence(fake_tum / sequence_dirname(SEQ), SEQ)
    images, depth = load_clip(seq, list(r.frames))
    mm, maps = evaluate_clip(ext, head, info, images, depth, cfg)
    ext.close()
    assert mm["spearman_head"] == pytest.approx(r.spearman_head, abs=1e-4)  # deterministic re-run
    fig = plot_tum_maps(maps, pick_views(mm, tag), "test")
    fig.savefig(tmp_path / "q.png")
