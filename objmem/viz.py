"""Plots: the answer on the floor plan, top matches, and evaluation charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .frames import frame_path  # noqa: E402
from .imageio import read_rgb  # noqa: E402


def load_floorplan(dataset_dir: str | Path):
    """floorplan.png + floorplan.json {"extent": [xmin, xmax, ymin, ymax]} (metres)."""
    d = Path(dataset_dir)
    if (d / "floorplan.png").exists() and (d / "floorplan.json").exists():
        return read_rgb(d / "floorplan.png"), json.loads((d / "floorplan.json").read_text())["extent"]
    return None, None


def plot_answer(result, dataset_dir=None, true_xy=None, title: str = "", ax=None):
    """Walk coloured by match score, top matches, sightings and the last-seen answer."""
    sc = result.scores
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 5.2))
    img, ext = load_floorplan(dataset_dir) if dataset_dir else (None, None)
    if img is not None:
        ax.imshow(img, extent=ext, origin="upper", alpha=0.6)
    ax.plot(sc["x"], sc["y"], color="0.75", lw=1, zorder=1, label="robot path")
    if getattr(result, "verified", False):
        col, lab = sc["inliers"], "verified keypoint matches (inliers)"
    else:
        col, lab = sc["score"], "match score"
    pts = ax.scatter(sc["x"], sc["y"], c=col, cmap="viridis", s=12, zorder=2)
    plt.colorbar(pts, ax=ax, fraction=0.04, label=lab)
    for i, s in enumerate(result.sightings):
        ax.annotate(f"{s['t_start']:.0f}-{s['t_end']:.0f}s", (s["x"], s["y"]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points", color="0.2")
        ax.scatter(s["x"], s["y"], s=60, facecolors="none", edgecolors="tab:orange", lw=1.5, zorder=3,
                   label="sighting" if i == 0 else None)
    if result.last_seen:
        ls = result.last_seen
        ax.scatter(ls["x"], ls["y"], marker="*", s=320, c="tab:red", edgecolors="k", zorder=4,
                   label="robot when last seen" + (" (verified)" if getattr(result, "verified", False) else ""))
    oe = getattr(result, "object_estimate", None)
    if oe is not None and result.last_seen:
        ax.plot([result.last_seen["x"], oe["x"]], [result.last_seen["y"], oe["y"]], color="tab:red", lw=1, ls=":", zorder=3)
        ax.scatter(oe["x"], oe["y"], marker="D", s=70, c="gold", edgecolors="k", zorder=5,
                   label=f"object estimate ({oe['method']})")
    if true_xy is not None:
        ax.scatter(*true_xy, marker="X", s=120, c="k", zorder=4, label="true object position")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(title or "Where was it last seen?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3, fontsize=7, frameon=False)
    return ax.figure


def plot_top_matches(result, query_rgb, dataset_dir, n: int = 5):
    top = result.top.head(n)
    fig, axes = plt.subplots(1, len(top) + 1, figsize=(3 * (len(top) + 1), 2.8))
    axes[0].imshow(query_rgb); axes[0].set_title("query"); axes[0].axis("off")
    for ax, r in zip(axes[1:], top.itertuples()):
        img = read_rgb(frame_path(dataset_dir, r.file))
        ax.imshow(img)
        if getattr(r, "kind", "frame") == "region":
            ax.add_patch(plt.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec="red", lw=2))
        ax.set_title(f"frame {r.frame_id}  t={r.t:.1f}s\nscore {r.score:.3f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_scores_over_time(result, labels: pd.DataFrame | None = None, obj: str | None = None):
    sc = result.scores
    fig, ax = plt.subplots(figsize=(9, 2.6))
    if labels is not None and obj is not None:
        fr = sc.set_index("frame_id")["t"]
        for r in labels[labels["object"] == obj].itertuples():
            ax.axvspan(fr.get(r.start_frame, np.nan), fr.get(r.end_frame, np.nan), color="tab:green", alpha=0.2)
    ax.plot(sc["t"], sc["score"], lw=1, label="score")
    ax.axhline(result.threshold, color="tab:red", ls="--", lw=1, label="threshold")
    ax.set_xlabel("time (s)"); ax.set_ylabel("score")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Match score along the walk (green = object really visible)", fontsize=9)
    fig.tight_layout()
    return fig


def plot_comparison(table: pd.DataFrame, metrics=("R@1", "R@5", "last_ok"), out: str | Path | None = None):
    """Bar chart from a summary table whose cells look like '0.83 [0.67, 0.94]'."""
    def mean_ci(cell):
        m = float(str(cell).split()[0])
        if "[" in str(cell):
            lo, hi = (float(v) for v in str(cell).split("[")[1].rstrip("]").split(","))
            return m, m - lo, hi - m
        return m, 0, 0
    fig, ax = plt.subplots(figsize=(1.6 + 1.4 * len(table), 3.2))
    width = 0.8 / len(metrics)
    x = np.arange(len(table))
    for i, met in enumerate(metrics):
        vals = [mean_ci(c) for c in table[met]]
        ax.bar(x + i * width, [v[0] for v in vals], width, yerr=np.array([[v[1] for v in vals], [v[2] for v in vals]]),
               capsize=3, label=met)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2, table["config"], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncols=len(metrics), loc="upper left")
    ax.set_ylabel("fraction of queries")
    ax.set_title("Mean with 95% bootstrap interval", fontsize=9)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150)
    return fig


def plot_threshold_sweep(sweeps: dict[str, pd.DataFrame], out=None):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for name, sw in sweeps.items():
        ax.plot(sw["rel_threshold"], sw["last_ok"], marker="o", ms=3, label=name)
    ax.set_xlabel("relative threshold"); ax.set_ylabel("last-seen correct")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=7)
    ax.set_title("How sensitive is 'last seen' to the threshold?", fontsize=9)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150)
    return fig


def plot_vsa(df: pd.DataFrame, metric: str = "R@1", out=None):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for method, g in df.groupby("method", sort=False):
        ax.plot(g["memory_bytes"] / 1e3, g[metric], marker="o", label=method)
    ax.set_xscale("log")
    ax.set_xlabel("memory (kB, log scale)"); ax.set_ylabel(metric)
    ax.set_ylim(0, 1.05); ax.legend(fontsize=7)
    ax.set_title(f"Accuracy vs memory ({metric}, place level)", fontsize=9)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150)
    return fig
