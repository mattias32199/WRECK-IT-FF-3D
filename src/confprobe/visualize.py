"""Static figures for Experiment 1 (matplotlib)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from .metrics import SUPPORT_BINS, bootstrap_region_deltas, sparsification, support_label  # noqa: E402

SERIES = ["royalblue", "orangered", "mediumseagreen", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#555555", "#e6e6e6"
GRAY = "#9c9c9c"  # VGGT baseline
LEGEND_FS, LABEL_FS, TICK_FS, TITLE_FS = 10, 11, 10, 13
# sequential blue steps for discrete support levels 0..4+
SUPPORT_CMAP = ListedColormap(["#efefef", "#b6d5f8", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor("white")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=TICK_FS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, fontsize=TITLE_FS, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=LABEL_FS)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=LABEL_FS)


def _legend_above(ax, ncol: int = 2):
    """Legend in a row between the title and the plot area, so it never covers data."""
    title = ax.get_title(loc="left")
    if title:
        ax.set_title(title, color=TEXT, fontsize=TITLE_FS, loc="left", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=ncol, frameon=False,
              fontsize=LEGEND_FS, labelcolor=TEXT, handlelength=1.4, columnspacing=1.4, borderaxespad=0.2)


def _fig_legend(fig, handles, labels, ncol: int, y: float = 1.0):
    """One shared legend across the top of a multi-panel figure."""
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.01, y), ncol=ncol, frameon=False,
               fontsize=LEGEND_FS + 1, labelcolor=TEXT, handlelength=1.4, columnspacing=1.8)


def _bin_col(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(index=df.index, dtype=object)
    for lo, hi in SUPPORT_BINS:
        out[(df.support >= lo) & (df.support <= hi)] = support_label(lo, hi)
    return out


# --------------------------------------------------------------------------- #
def save_condition_preview(sample, cond, path: str | Path) -> Path:
    """Rows: model input, per-pixel support (0..4+), GT depth."""
    S = cond.images.shape[0]
    fig, axes = plt.subplots(3, S, figsize=(2.2 * S, 5.4), squeeze=False)
    gd = sample.render.depth[cond.view_indices]
    for j in range(S):
        axes[0, j].imshow(cond.images[j])
        axes[0, j].set_title(f"view {cond.view_indices[j]}", fontsize=10, color=TEXT2)
        im = axes[1, j].imshow(np.minimum(cond.support[j], 5), cmap=SUPPORT_CMAP, vmin=-0.5, vmax=5.5)
        axes[2, j].imshow(gd[j], cmap="Greys")
        for i in range(3):
            axes[i, j].axis("off")
    cb = fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.02, ticks=range(6))
    cb.ax.set_yticklabels(["0", "1", "2", "3", "4", "5+"], fontsize=7)
    cb.set_label("support (views)", fontsize=8, color=TEXT2)
    fig.suptitle(f"{cond.scene_id} / {cond.name}: input · support · GT depth", fontsize=12, color=TEXT)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


def plot_conf_by_support(df: pd.DataFrame, conf_col: str = "depth_conf_pct", ax=None):
    ax = ax or plt.gca()
    b = _bin_col(df)
    labels = [support_label(lo, hi) for lo, hi in SUPPORT_BINS]
    groups = [(True, "visible in own view", SERIES[0]), (False, "masked in own view", SERIES[1])]
    w = 0.36
    for k, (sv, name, col) in enumerate(groups):
        data = [df.loc[(b == l) & (df.self_visible == sv), conf_col].to_numpy() for l in labels]
        pos = np.arange(len(labels)) + (k - 0.5) * w
        keep = [i for i, d in enumerate(data) if len(d)]
        if not keep:
            continue
        bp = ax.boxplot(
            [data[i] for i in keep], positions=pos[keep], widths=w * 0.85, patch_artist=True,
            showfliers=False, medianprops=dict(color="white", linewidth=2),
            whiskerprops=dict(color=col), capprops=dict(color=col),
        )
        for patch in bp["boxes"]:
            patch.set(facecolor=col, edgecolor=col)
        ax.plot([], [], color=col, linewidth=6, label=name)
    ax.set_xticks(range(len(labels)), labels)
    _style(ax, "Confidence vs geometric support", "support (# input views that see the point unmasked)",
           "depth-conf percentile" if conf_col.endswith("pct") else conf_col)
    _legend_above(ax)
    return ax


def plot_error_by_support(df: pd.DataFrame, err_col: str = "abs_rel", ax=None):
    ax = ax or plt.gca()
    b = _bin_col(df)
    labels = [support_label(lo, hi) for lo, hi in SUPPORT_BINS]
    w = 0.36
    for k, (sv, name, col) in enumerate([(True, "visible in own view", SERIES[0]), (False, "masked in own view", SERIES[1])]):
        med = [df.loc[(b == l) & (df.self_visible == sv), err_col].median() for l in labels]
        x = np.arange(len(labels)) + (k - 0.5) * w
        ax.bar(x, med, width=w - 0.04, color=col, label=name)
    ax.set_yscale("log")
    ax.set_xticks(range(len(labels)), labels)
    _style(ax, "Depth error vs geometric support", "support (# input views that see the point unmasked)",
           f"median {err_col} (log)")
    _legend_above(ax)
    return ax


def plot_sparsification(df: pd.DataFrame, err_col="abs_rel", conf_col="depth_conf", ax=None):
    ax = ax or plt.gca()
    fr, curve, oracle, ause = sparsification(df[err_col].to_numpy(), df[conf_col].to_numpy())
    ax.plot(fr, curve, color=SERIES[0], linewidth=2, label=f"by VGGT confidence (AUSE {ause:.3f})")
    ax.plot(fr, oracle, color=GRAY, linewidth=2, linestyle="--", label="oracle (by true error)")
    _style(ax, "Sparsification", "fraction of pixels removed (least confident first)", f"mean {err_col} of remaining")
    _legend_above(ax, ncol=2)
    return ax


def plot_region_deltas(
    deltas: pd.DataFrame,
    ax=None,
    col: str = "d_conf_pct",
    ylabel: str = "Δ conf percentile",
    title: str = "Region confidence change vs clean run",
    ci: pd.DataFrame | None = None,
    legend: bool = True,
):
    """Region-level change vs the clean run, by target support. Dots are regions, bars are
    means; if `ci` (from bootstrap_region_deltas) is given, whiskers show 95% scene-bootstrap CIs."""
    ax = ax or plt.gca()
    rng = np.random.default_rng(0)
    for k, (sv, name, color) in enumerate([(True, "visible in own view", SERIES[0]), (False, "masked in own view", SERIES[1])]):
        sub = deltas[deltas.self_visible == sv]
        for t, g in sub.groupby("target_support"):
            xc = t + (k - 0.5) * 0.3
            x = xc + rng.uniform(-0.06, 0.06, len(g))
            ax.scatter(x, g[col], s=12, color=color, alpha=0.35, linewidths=0)
            ax.plot([xc - 0.12, xc + 0.12], [g[col].mean()] * 2, color=color, linewidth=2.5)
            if ci is not None and f"{col}_lo" in ci:
                r = ci[(ci.target_support == t) & (ci.self_visible == sv)]
                if len(r):
                    ax.plot([xc, xc], [r[f"{col}_lo"].iloc[0], r[f"{col}_hi"].iloc[0]], color=TEXT, linewidth=1.5)
        ax.plot([], [], color=color, linewidth=2.5, label=f"{name} (bar = mean)")
    if ci is not None:
        ax.plot([], [], color=TEXT, linewidth=1.5, label="95% scene-bootstrap CI")
    ax.axhline(0, color=TEXT2, linewidth=1)
    ax.set_xticks(sorted(deltas.target_support.unique()))
    _style(ax, title, "target support of region", ylabel)
    if legend:
        _legend_above(ax, ncol=3 if ci is not None else 2)
    return ax


def plot_region_deltas_heads(deltas: pd.DataFrame, ci: pd.DataFrame | None = None):
    """2x2 small multiples: rows = confidence / error change, columns = depth / point head.
    Rows share a y-axis so the two heads are directly comparable."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey="row")
    panels = [
        (0, 0, "d_conf_pct", "Δ conf percentile", "Depth head: confidence"),
        (0, 1, "d_pconf_pct", "Δ conf percentile", "Point head: confidence"),
        (1, 0, "d_abs_rel", "Δ abs_rel", "Depth head: error"),
        (1, 1, "d_point_err", "Δ relative point error", "Point head: error"),
    ]
    for r, c, col, yl, t in panels:
        plot_region_deltas(deltas, ax=axes[r, c], col=col, ylabel=yl if c == 0 else None, title=t,
                           ci=ci, legend=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    h, l = axes[0, 0].get_legend_handles_labels()
    _fig_legend(fig, h, l, ncol=len(l), y=0.905)
    fig.suptitle("Masked regions vs the same pixels in the clean run", fontsize=TITLE_FS + 1, color=TEXT,
                 x=0.01, y=0.995, ha="left")
    return fig


def make_report_figures(pix: pd.DataFrame, deltas: pd.DataFrame | None, out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in [
        ("conf_by_support.png", lambda ax: plot_conf_by_support(pix, ax=ax)),
        ("error_by_support.png", lambda ax: plot_error_by_support(pix, ax=ax)),
        ("sparsification.png", lambda ax: plot_sparsification(pix, ax=ax)),
    ]:
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        fn(ax)
        fig.savefig(out_dir / name, dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths.append(out_dir / name)
    if deltas is not None and len(deltas):
        ci = bootstrap_region_deltas(deltas)
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        plot_region_deltas(deltas, ax=ax, ci=ci)
        fig.savefig(out_dir / "region_deltas.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths.append(out_dir / "region_deltas.png")
        if "d_pconf_pct" in deltas:
            fig = plot_region_deltas_heads(deltas, ci)
            fig.savefig(out_dir / "region_deltas_heads.png", dpi=140, bbox_inches="tight")
            plt.close(fig)
            paths.append(out_dir / "region_deltas_heads.png")
    return paths


# --------------------------------------------------------------------------- #
# Readouts: learned confidence head + support probe
# --------------------------------------------------------------------------- #
SOURCE_LABELS = {"vggt": "VGGT confidence", "conf_only": "head: VGGT conf only",
                 "dino": "head: + DINO (single-view)", "full": "head: + VGGT layers"}
SOURCE_COLORS = {"vggt": GRAY, "conf_only": SERIES[0], "dino": SERIES[1], "full": SERIES[2]}
# sequential single-hue ramp (light -> dark blue) for rank maps
RANK_CMAP = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.08, 1.0, 256)))


def plot_head_comparison(metrics: pd.DataFrame, target: str = "depth"):
    """Grouped bars per test split: within-condition Spearman(conf, -error) on all pixels and on
    pixels hidden in their own view, and AUROC for flagging hidden pixels. Higher = better.
    Splits without data for a panel (e.g. no hidden pixels in clean runs) are left out of it."""
    panels = [
        ("uniform", "spearman_within_condition", "Ranks error (all pixels)", True),
        ("hidden", "spearman_within_condition", "Ranks error (hidden pixels)", True),
        ("all", "auroc_flags_hidden", "Flags hidden pixels (AUROC)", False),
    ]
    m = metrics[metrics.target == target]
    all_splits = list(dict.fromkeys(m.split))
    sources = [s for s in ("vggt", "conf_only", "dino", "full") if s in set(m.source)]
    fig, axes = plt.subplots(1, len(panels), figsize=(15.5, 4.6),
                             gridspec_kw={"width_ratios": [max(1, len(all_splits))] + [2, 2]})
    w = 0.8 / len(sources)
    handles = {}
    for ax, (grp, met, title, neg) in zip(axes, panels):
        def value(sp, src):
            r = m[(m.split == sp) & (m.source == src) & (m.group == grp) & (m.metric == met)]
            v = r.value.iloc[0] if len(r) else None
            v = float(v) if v is not None and pd.notna(v) else np.nan
            return -v if neg else v  # Spearman(conf, err) is negative when good -> flip

        splits = [sp for sp in all_splits if any(np.isfinite(value(sp, s)) for s in sources)]
        for i, src in enumerate(sources):
            x = np.arange(len(splits)) + (i - (len(sources) - 1) / 2) * w
            b = ax.bar(x, [value(sp, src) for sp in splits], width=w - 0.03, color=SOURCE_COLORS[src])
            handles[src] = b
        if not neg:
            ax.axhline(0.5, color=TEXT2, linewidth=1, linestyle="--")
            ax.text(len(splits) - 0.5, 0.5, " chance", va="bottom", ha="right", fontsize=TICK_FS, color=TEXT2)
        ax.set_xticks(range(len(splits)), [sp.replace("_", " ") for sp in splits])
        _style(ax, title, None, "−Spearman(conf, error)" if neg else "AUROC")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _fig_legend(fig, [handles[s] for s in sources], [SOURCE_LABELS[s] for s in sources], ncol=len(sources), y=0.87)
    fig.suptitle(f"Confidence sources on held-out scenes ({target} head error)", fontsize=TITLE_FS + 1,
                 color=TEXT, x=0.01, y=0.995, ha="left")
    return fig


def plot_probe(probe: pd.DataFrame):
    """Left: balanced accuracy of the linear support probe per feature source.
    Right (if available): paired test — change in predicted support when a still-visible region is
    hidden in the *other* views, vs the true change. Per-frame sources (position, DINO) cannot move."""
    paired = "d_pred_support" in probe and probe.d_pred_support.notna().any()
    fig, axes = plt.subplots(1, 2 if paired else 1, figsize=(13 if paired else 6.6, 4.6), squeeze=False)
    ax = axes[0, 0]
    x = np.arange(len(probe))
    ax.bar(x, probe.balanced_acc, width=0.6, color=SERIES[0])
    ax.axhline(0.25, color=TEXT2, linewidth=1, linestyle="--", label="chance (4 classes)")
    ax.set_xticks(x, probe.source)
    _style(ax, "Support (1, 2, 3, 4+) read out linearly", "feature source", "balanced accuracy")
    _legend_above(ax, ncol=1)
    if paired:
        ax = axes[0, 1]
        ax.bar(x, probe.d_pred_support, width=0.6, color=SERIES[1], label="probe: Δ predicted support")
        ax.axhline(float(probe.d_true_support.iloc[0]), color=TEXT, linewidth=1.5, linestyle="--",
                   label=f"true Δ support ({float(probe.d_true_support.iloc[0]):+.2f})")
        ax.axhline(0, color=TEXT2, linewidth=1)
        ax.set_xticks(x, probe.source)
        _style(ax, "Region hidden in other views (pixel still visible)", "feature source",
               "Δ support, masked − clean")
        _legend_above(ax, ncol=2)
    fig.tight_layout()
    return fig


def _rank(a: np.ndarray) -> np.ndarray:
    from .metrics import percentile_rank

    return percentile_rank(a)


def plot_condition_maps(maps: dict, views: list[int] | None = None, title: str = ""):
    """Rows = views; columns = input | true error | VGGT uncertainty | head uncertainty | support.

    Error and both uncertainties are shown as percentile ranks within the condition, so the three
    maps are directly comparable: dark = ranked among the worst pixels. Panel titles give the
    per-view Spearman between confidence and error (more negative = better).
    """
    from .metrics import spearman

    imgs, err, vc, hc, sup = maps["images"], maps["err"], maps["vggt_conf"], maps["head_conf"], maps["support"]
    S = imgs.shape[0]
    views = views if views is not None else list(range(min(S, 3)))
    r_err, r_v, r_h = _rank(err), 1 - _rank(vc), 1 - _rank(hc)
    cols = ["input", "true error (rank)", "VGGT uncertainty", "head uncertainty", "support"]
    fig, axes = plt.subplots(len(views), 5, figsize=(16, 2.75 * len(views)), squeeze=False)
    for i, v in enumerate(views):
        sv = spearman(vc[v].ravel(), err[v].ravel())
        sh = spearman(hc[v].ravel(), err[v].ravel())
        panels = [
            (imgs[v], None, f"view {v}"),
            (r_err[v], RANK_CMAP, "true error (rank)"),
            (r_v[v], RANK_CMAP, f"VGGT uncertainty  ρ={sv:+.2f}"),
            (r_h[v], RANK_CMAP, f"head uncertainty  ρ={sh:+.2f}"),
            (np.minimum(sup[v], 5), SUPPORT_CMAP, "support (views)"),
        ]
        for j, (a, cmap, t) in enumerate(panels):
            ax = axes[i, j]
            if cmap is None:
                ax.imshow(a)
            elif cmap is SUPPORT_CMAP:
                ax.imshow(a, cmap=cmap, vmin=-0.5, vmax=5.5)
            else:
                ax.imshow(a, cmap=cmap, vmin=0, vmax=1)
            ax.set_title(t, fontsize=12, color=TEXT)
            ax.axis("off")
    fig.suptitle(title or "Where each confidence source expects errors (dark = worst-ranked pixels)",
                 fontsize=14, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return fig
