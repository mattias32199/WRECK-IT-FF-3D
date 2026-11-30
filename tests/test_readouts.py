"""Feature extraction, learned confidence head, support probe, qualitative maps."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from confprobe.features import FeatureConfig, FeatureExtractor, extract_run, feature_path, load_features, save_features
from confprobe.pipeline import run_experiment
from confprobe.readouts import (
    ConfidenceHead, ReadoutConfig, RowSet, SplitSpec, balanced_accuracy, gather_features, load_head,
    load_readout_config, predict_maps, run_readouts, sample_rows, train_head, train_linear_probe, probe_predict,
)
from confprobe.vggt_runner import VGGTRunner
from tiny_vggt import build_tiny_vggt

TINY_LAYERS = ("dino", 1, 3)


@pytest.fixture(scope="module")
def tiny_runner():
    m = build_tiny_vggt()
    if m is None:
        pytest.skip("vggt package not installed")
    return VGGTRunner(m, device="cpu", strict_size=False)


def _imgs(seed=0, s=2, h=112, w=154):
    return np.random.default_rng(seed).integers(0, 256, (s, h, w, 3), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #
def test_extractor_shapes_and_determinism(tiny_runner):
    ext = FeatureExtractor(tiny_runner, FeatureConfig(TINY_LAYERS, proj_dim=16))
    try:
        pred, f = ext.extract(_imgs())
        assert set(f) == {"dino", "L1", "L3"}
        for a in f.values():
            assert a.shape == (2, 8, 11, 16) and a.dtype == np.float16 and np.isfinite(a).all()
        _, f2 = ext.extract(_imgs())
        assert all(np.array_equal(f[k], f2[k]) for k in f)
        # hooks do not change the model output
        p_plain = tiny_runner.run(_imgs())
        assert np.allclose(pred.depth, p_plain.depth) and np.allclose(pred.depth_conf, p_plain.depth_conf)
        # different inputs -> different features; layers differ from each other
        _, f3 = ext.extract(_imgs(1))
        assert not np.array_equal(f["L3"], f3["L3"])
        assert not np.allclose(f["L1"], f["L3"])
    finally:
        ext.close()


def test_extractor_full_width_and_projection_is_seeded(tiny_runner):
    ext = FeatureExtractor(tiny_runner, FeatureConfig(("dino", 3), proj_dim=0))
    _, f = ext.extract(_imgs())
    ext.close()
    assert f["L3"].shape[-1] == 128 and f["dino"].shape[-1] == 64  # 2 x embed_dim / embed_dim
    a = FeatureExtractor(tiny_runner, FeatureConfig(("dino", 3), proj_dim=16, seed=0))
    b = FeatureExtractor(tiny_runner, FeatureConfig(("dino", 3), proj_dim=16, seed=0))
    fa, fb = a.extract(_imgs())[1], b.extract(_imgs())[1]
    a.close(), b.close()
    assert np.array_equal(fa["L3"], fb["L3"])  # same seed -> same projection (cache == qualitative run)


def test_extractor_rejects_uncached_layer(tiny_runner):
    ext = FeatureExtractor(tiny_runner, FeatureConfig(("dino", 7), proj_dim=0))
    with pytest.raises(ValueError, match="not cached"):
        ext.extract(_imgs())
    ext.close()
    assert len(tiny_runner.model.aggregator._forward_hooks) == 0  # close() removed the hooks


def test_feature_cache_roundtrip(tmp_path):
    f = {"dino": np.random.rand(2, 3, 4, 5).astype(np.float16), "L3": np.random.rand(2, 3, 4, 6).astype(np.float16)}
    p = feature_path(tmp_path, "run", "scene_00001", "masked_0")
    save_features(p, f)
    g = load_features(p, ["L3"])
    assert list(g) == ["L3"] and np.array_equal(g["L3"], f["L3"])


# --------------------------------------------------------------------------- #
# data assembly
# --------------------------------------------------------------------------- #
def test_gather_matches_bilinear_upsampling():
    rng = np.random.default_rng(0)
    feats = {"a": rng.normal(size=(2, 3, 4, 5)).astype(np.float16), "b": rng.normal(size=(2, 3, 4, 2)).astype(np.float16)}
    H, W = 3 * 14, 4 * 14
    v, y, x = (a.ravel() for a in np.meshgrid([1], np.arange(H), np.arange(W), indexing="ij"))
    got = gather_features(feats, ["a", "b"], v, y, x).float()
    fmap = torch.cat([torch.from_numpy(feats[k][1]).float() for k in ("a", "b")], -1).permute(2, 0, 1)[None]
    ref = F.interpolate(fmap, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).reshape(-1, 7)
    assert torch.allclose(got, ref, atol=2e-2)  # float16 storage


def test_sample_rows_keeps_hidden_and_is_paired_across_conditions():
    yy, xx = np.meshgrid(np.arange(0, 100, 2), np.arange(0, 100, 2), indexing="ij")
    base = pd.DataFrame({"view": 0, "y": yy.ravel(), "x": xx.ravel()})
    n = len(base)
    a = base.assign(self_visible=np.arange(n) % 50 != 0, cond="clean")
    b = base.assign(self_visible=np.arange(n) % 7 != 0, cond="masked")
    ra = sample_rows(a, 500, 80, np.random.default_rng(0))
    rb = sample_rows(b, 500, 80, np.random.default_rng(1))
    assert abs(ra.in_uniform.sum() - 500) < 100
    assert (~rb.self_visible).sum() >= 80
    key = lambda r: set(map(tuple, r[r.in_uniform][["view", "y", "x"]].to_numpy()))  # noqa: E731
    assert key(ra) == key(rb)  # same pixels in both conditions


# --------------------------------------------------------------------------- #
# head and probe learn what they should
# --------------------------------------------------------------------------- #
def _synthetic_rows(n, seed, d=24):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    conf = np.exp(rng.normal(size=n)) + 1
    logerr = 0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)  # error lives in the features
    meta = pd.DataFrame({
        "scene_id": "s", "condition": "c", "kind": "masked", "view": 0, "y": 0, "x": 0,
        "abs_rel": np.exp(logerr), "point_err": np.exp(logerr), "depth_conf": conf, "point_conf": conf,
        "support": rng.integers(0, 5, n), "self_visible": rng.uniform(size=n) > 0.1, "region_id": -1,
        "target_support": -1, "in_uniform": True,
    })
    return RowSet(torch.from_numpy(X).half(), meta, {"dino": (0, 8), "L1": (8, 24)})


def test_head_uses_features_when_they_matter():
    cfg = ReadoutConfig(epochs=15, batch_size=512, device="cpu", hidden=64)
    tr, va = _synthetic_rows(6000, 0), _synthetic_rows(2000, 1)
    full, info_f = train_head("full", tr, va, cfg)
    conf_only, info_c = train_head("conf_only", tr, va, cfg)
    assert info_f["best_val_loss"] < 0.5 * info_c["best_val_loss"]
    assert info_f["keys"] == ["dino", "L1"] and info_c["keys"] == []


def test_linear_probe_recovers_linear_signal_and_balanced_acc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 4000)
    X = torch.from_numpy(rng.normal(size=(4000, 10)).astype(np.float32))
    X[:, 0] += torch.from_numpy(y * 6.0).float()  # 6 sigma apart: Bayes acc ~0.99
    probe = train_linear_probe(X, y, 4, steps=300, device="cpu")
    acc = balanced_accuracy(y, probe_predict(probe, X).argmax(1), 4)
    assert acc > 0.9
    noise = train_linear_probe(torch.randn(4000, 10), y, 4, steps=300, device="cpu")
    assert balanced_accuracy(y, probe_predict(noise, torch.randn(4000, 10)).argmax(1), 4) < 0.35
    assert balanced_accuracy(np.array([0, 0, 1]), np.array([0, 0, 0]), 2) == 0.5


def test_readout_config_parsing(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("layers: [dino, 4]\ntrain: {run: a, results_dir: x, scenes: [0, 5], conditions: [masked]}\n"
                 "tests: {t1: {run: b, results_dir: y}}\n")
    c = load_readout_config(p)
    assert c.keys == ["dino", "L4"] and c.train.scenes == (0, 5) and c.tests["t1"].conditions == ("clean", "masked")
    with pytest.raises(KeyError):
        load_readout_config(None, {"nope": 1})
    assert load_readout_config("configs/readouts.yaml").tests  # shipped config parses


# --------------------------------------------------------------------------- #
# end to end with the tiny real-architecture VGGT
# --------------------------------------------------------------------------- #
def test_readouts_end_to_end(small_cfg, tiny_runner, tmp_path):
    small_cfg.n_scenes = 3
    run_experiment(small_cfg, tiny_runner)
    rcfg = ReadoutConfig(
        features_dir=str(tmp_path / "feats"), out_dir=str(tmp_path / "readouts"), layers=TINY_LAYERS, proj_dim=16,
        train=SplitSpec("r", small_cfg.output.results_dir, (0, 1), ("clean", "masked")),
        val=SplitSpec("r", small_cfg.output.results_dir, (1, 2), ("clean", "masked")),
        tests={"masked": SplitSpec("r", small_cfg.output.results_dir, (2, 3), ("masked",)),
               "clean": SplitSpec("r", small_cfg.output.results_dir, (2, 3), ("clean",)),
               "subset": SplitSpec("r", small_cfg.output.results_dir, (2, 3), ("subset",))},
        rows_per_condition=400, hidden_rows_per_condition=200, eval_rows_per_condition=600,
        eval_hidden_rows_per_condition=300, epochs=2, batch_size=256, probe_steps=30, device="cpu", hidden=32,
    )
    n = extract_run(small_cfg, rcfg, "r", tiny_runner)
    assert n == 3 * 3  # 3 scenes x (clean, masked_0, subset2_0)
    assert extract_run(small_cfg, rcfg, "r", tiny_runner) == 0  # cached -> skipped

    res = run_readouts(rcfg)
    out = Path(rcfg.out_dir)
    for f in ("metrics.json", "metrics.csv", "per_condition.csv", "probe.csv", "heads/full.pt", "heads/dino.pt"):
        assert (out / f).exists(), f
    m = res["metrics"]
    assert set(m) == {"masked", "clean", "subset"} and set(m["masked"]) == {"vggt", "conf_only", "dino", "full"}
    assert "hidden" in m["masked"]["vggt"]["depth"] and "auroc_flags_hidden" in m["masked"]["full"]["depth"]
    assert "hidden" not in m["subset"]["vggt"]["depth"]  # no masks in subset runs
    probe = res["probe"]
    assert set(probe.source) == {"position", "dino", "L1", "L3"}
    assert probe.balanced_acc.between(0, 1).all()

    # saved head reloads and predicts the same; full-resolution maps have the right shape
    head, info = load_head(out / "heads" / "full.pt")
    ext = FeatureExtractor(tiny_runner, FeatureConfig(TINY_LAYERS, proj_dim=16))
    from confprobe.pipeline import generate_one

    sample, conds = generate_one(small_cfg, 2)
    pred, feats = ext.extract(conds[1].images)
    ext.close()
    maps = predict_maps(head, info, feats, pred.depth_conf, pred.world_points_conf)
    assert maps.shape == (*pred.depth.shape, 2) and np.isfinite(maps).all()

    # qualitative script helpers + figures
    spec = importlib.util.spec_from_file_location("qual", Path("scripts/qualitative.py"))
    qual = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qual)
    ext = FeatureExtractor(tiny_runner, FeatureConfig(TINY_LAYERS, proj_dim=16))
    cm = qual.condition_maps(ext, head, info, sample, conds[1], "cpu")
    ext.close()
    assert cm["err"].shape == pred.depth.shape
    views = qual.pick_views(conds[1])
    assert len(views) == 3 and conds[1].masks[views[0]].sum() == conds[1].masks.reshape(4, -1).sum(1).max()

    from confprobe.visualize import plot_condition_maps, plot_head_comparison, plot_probe
    import matplotlib.pyplot as plt

    for fig in (plot_condition_maps(cm, views), plot_head_comparison(pd.read_csv(out / "metrics.csv")),
                plot_probe(probe)):
        fig.savefig(tmp_path / "f.png")
        plt.close(fig)


def test_probe_paired_test_per_frame_features_cannot_move(small_cfg, tiny_runner, tmp_path):
    """Visible pixels have the same own-view image in clean and masked runs, so per-frame
    sources (position, DINO) must predict *exactly* the same support for both."""
    small_cfg.n_scenes = 2
    run_experiment(small_cfg, tiny_runner)
    R = small_cfg.output.results_dir
    rcfg = ReadoutConfig(
        features_dir=str(tmp_path / "f"), out_dir=str(tmp_path / "o"), layers=TINY_LAYERS, proj_dim=16,
        train=SplitSpec("r", R, (0, 1)), val=SplitSpec("r", R, (0, 1)),
        tests={"m": SplitSpec("r", R, (1, 2), ("masked",)), "c": SplitSpec("r", R, (1, 2), ("clean",))},
        rows_per_condition=300, hidden_rows_per_condition=100, eval_rows_per_condition=100_000,
        eval_hidden_rows_per_condition=100, epochs=1, probe_steps=20, device="cpu", heads=("conf_only",),
    )
    extract_run(small_cfg, rcfg, "r", tiny_runner)
    probe = run_readouts(rcfg)["probe"].set_index("source")
    assert probe.loc["dino", "n_pairs"] > 50
    assert abs(probe.loc["position", "d_pred_support"]) < 1e-6
    assert abs(probe.loc["dino", "d_pred_support"]) < 1e-3  # float16 features: identical inputs
    assert probe.loc["dino", "d_true_support"] < 0  # masking other views lowered true support
