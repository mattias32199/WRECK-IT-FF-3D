# Using the learned confidence head

A small head (~0.7M parameters) that replaces VGGT's confidence map with a better one. It is
trained on frozen VGGT-1B features to predict per-pixel depth/point error, in `confprobe` on the
`main` branch. VGGT's depth, points and cameras are **unchanged**; only the confidence differs.

## 1. Install (in the VGGT environment)

```bash
pip install "git+https://github.com/mattias32199/WRECK-IT-FF-3D.git@main"   # installs `confprobe`
```

Then get the trained head, `full.pt` (~3 MB, from Mattias: `vggt_exp1/readouts/heads/full.pt`).

The head only works with the weights it was trained on: `facebook/VGGT-1B`, the default here.
It does not work with a fine-tuned or other VGGT checkpoint.

## 2. Use it

```python
from wreck_it_ff_3d.models.vggt import VGGTRunner
from wreck_it_ff_3d.models.learned_conf import run_with_learned_conf

runner = VGGTRunner()                                                   # facebook/VGGT-1B
pred_head, pred_vggt = run_with_learned_conf(runner, scene, "full.pt")  # one VGGT pass
```

Both are ordinary `Prediction`s with identical geometry:

| | `depth_conf` / `world_points_conf` |
|---|---|
| `pred_vggt` | VGGT's own confidence (1 + exp(x)) |
| `pred_head` | learned confidence = 1 / (predicted relative error + 0.001); higher = more confident |

So anything that takes a `Prediction` works with either:

```python
save_panels(pred_head, out / "panels_head.png")    # compare with save_panels(pred_vggt, ...)
pred_head.save(out / "prediction_head.npz")
prediction_to_usd(pred_head, ...)                   # fusion keeps pixels ranked by the learned confidence
```

## 3. Things to know

- **Use rankings, not raw values.** `--keep-conf` / `conf_mask` keep a *fraction* of pixels,
  so they work unchanged. A fixed cutoff tuned for VGGT's values (e.g. `conf > 3`) does not
  transfer to the new scale.
- **Domain:** the head was trained on synthetic indoor scenes. On real video, treat its output
  as a qualitative comparison against VGGT's confidence, not a validated improvement, unless the
  scene has ground-truth depth to check it against.
- **Cost:** a little extra GPU memory for the captured features, plus a few seconds per 8 frames
  to run the head. 64 frames should still fit where VGGT alone fits; if not, use fewer `--frames`.
- **Feature settings** (layers, 512-d projection, seed 0) are read from the checkpoint, so they
  always match training. Only pass `proj_seed=` if the head was trained with a non-default seed.
