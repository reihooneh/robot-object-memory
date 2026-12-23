"""The full synthetic benchmark. Reproduces every number in results/benchmark/.

    python scripts/run_benchmark.py                          # classical descriptor, ~20 min on a laptop CPU
    python scripts/run_benchmark.py --extractor dinov2       # same benchmark with DINOv2 (downloads weights once)
    python scripts/run_benchmark.py --extractor dinov2:model_name=facebook/dinov2-base --tag dinov2_base

Protocol
--------
* Three different synthetic labs (seeds 0, 1, 2): different wall textures,
  noise, lighting jitter and query photos. Same layout and object moves.
* Seed 0 is the TUNING scene: every threshold in QueryParams was chosen
  there (see docs/RESULTS_BENCHMARK.md). Seeds 1 and 2 are TEST scenes:
  they are evaluated once, with the fixed settings, and their per-query
  results are pooled (2 scenes x 36 queries = 72 queries).
* Poses are what a real recording would have: positions interpolated from
  sparse keyframes, heading estimated from the video. Object localisation is
  also reported with exact "odometry" headings.

Systems compared
----------------
A  whole frames, global descriptor only            (place-recognition style)
B  frames + regions, global descriptor only
C  frames + regions + geometric verification       (full system)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from objmem.evaluate import aggregate, evaluate
import argparse

from objmem.features import make_extractor, parse_extractor_arg
from objmem.imageio import read_rgb
from objmem.memory import MemoryBank
from objmem.poses import interpolate_keyframes
from objmem.query import QueryParams, query_image
from objmem.synthetic import make_dataset, prepare_poses
from objmem.viz import plot_answer, plot_comparison, plot_scores_over_time, plot_top_matches, plot_vsa
from objmem.vsa import evaluate_compact

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bench"
BANKS = ROOT / "banks" / "bench"
OUT = ROOT / "results" / "benchmark"
EXTRACTOR = {"name": "classical"}
TUNE, TEST = [0], [1, 2]

SYSTEMS = {
    "A frame, global": ("frame", QueryParams(verify=False)),
    "B regions, global": ("both", QueryParams(verify=False)),
    "C regions + verification": ("both", QueryParams(verify=True)),
}


def scene(seed: int) -> Path:
    d = DATA / f"scene{seed}"
    if not (d / "frames.csv").exists():
        print(f"rendering scene {seed} ...")
        make_dataset(d, seed=seed, verbose=False)
    if not (d / "poses.csv").exists() or not (d / "poses_odometry.csv").exists():
        prepare_poses(d, visual=True)
    return d


def bank(seed: int, mode: str) -> MemoryBank:
    b = BANKS / f"scene{seed}_{mode}"
    if not (b / "config.json").exists():
        print(f"building memory scene {seed} / {mode} ...")
        MemoryBank.build(scene(seed), make_extractor(EXTRACTOR), mode=mode, local_features=(mode == "both"),
                         verbose=False).save(b)
    return MemoryBank.load(b)


def with_heading(bk: MemoryBank, poses_csv: Path) -> MemoryBank:
    h = pd.read_csv(poses_csv).set_index("frame_id")["heading"]
    bk.frames = bk.frames.assign(heading=bk.frames["frame_id"].map(h))
    return bk


def table(per_query: pd.DataFrame, group: str) -> pd.DataFrame:
    rows = []
    for name, g in per_query.groupby(group, sort=False):
        s = aggregate(g)
        row = {"system": name, "queries": s["n_queries"]}
        for c in ["R@1", "R@5", "AP", "last_ok", "robot_err_m", "object_err_m", "objloc_err_m",
                  "objloc_odo_err_m", "latency_ms"]:
            if c in s:
                m, (lo, hi) = s[c]["mean"], s[c]["ci95"]
                row[c] = f"{m:.0f}" if c == "latency_ms" else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for s in TUNE + TEST:
        scene(s)

    # heading accuracy (visual vs keyframe travel direction) per scene
    hrows = []
    for s in TUNE + TEST:
        d = DATA / f"scene{s}"
        gt = pd.read_csv(d / "gt_poses.csv")["heading"].to_numpy()
        trav = interpolate_keyframes(pd.read_csv(d / "frames.csv"), pd.read_csv(d / "keyframes.csv"))["heading"].to_numpy()
        vis = pd.read_csv(d / "poses.csv")["heading"].to_numpy()
        err = lambda a: np.degrees(np.abs(np.angle(np.exp(1j * (a - gt)))))  # noqa: E731
        pos = pd.read_csv(d / "poses.csv").merge(pd.read_csv(d / "gt_poses.csv"), on="frame_id", suffixes=("", "_gt"))
        perr = np.hypot(pos["x"] - pos["x_gt"], pos["y"] - pos["y_gt"])
        hrows.append({"scene": s, "role": "tune" if s in TUNE else "test",
                      "position_err_mean_m": perr.mean(), "position_err_max_m": perr.max(),
                      "heading_travel_mean_deg": err(trav).mean(), "heading_visual_mean_deg": err(vis).mean(),
                      "heading_visual_median_deg": np.median(err(vis))})
    pd.DataFrame(hrows).round(2).to_csv(OUT / "poses_accuracy.csv", index=False)

    # main comparison on the TEST scenes
    rows = []
    for s in TEST:
        d = DATA / f"scene{s}"
        for name, (mode, params) in SYSTEMS.items():
            for qset in ("insitu", "studio"):
                print(f"scene {s} | {name} | {qset}")
                bk = bank(s, mode)
                r = evaluate(bk, d, params, queries_file=f"queries_{qset}.csv", verbose=False, sweep=[0.85])
                pq = r["per_query"].assign(scene=s, system=name, queries=qset)
                if params.verify:   # same answers, object located with odometry heading
                    r2 = evaluate(with_heading(bank(s, mode), d / "poses_odometry.csv"), d, params,
                                  queries_file=f"queries_{qset}.csv", verbose=False, sweep=[0.85])
                    pq["objloc_odo_err_m"] = r2["per_query"]["objloc_err_m"].to_numpy()
                rows.append(pq)
    pq = pd.concat(rows, ignore_index=True)
    pq.to_csv(OUT / "per_query.csv", index=False)
    write_tables(pq)
    finish(pq)


def write_tables(pq: pd.DataFrame) -> None:
    tabs = {}
    for qset in ("insitu", "studio", "all"):
        sub = pq if qset == "all" else pq[pq["queries"] == qset]
        tabs[qset] = table(sub, "system")
        tabs[qset].to_csv(OUT / f"table_{qset}.csv", index=False)
        plot_comparison(tabs[qset].rename(columns={"system": "config"}), metrics=("R@1", "R@5", "last_ok"),
                        out=OUT / f"comparison_{qset}.png")
    with open(OUT / "tables.md", "w") as f:
        for k, t in tabs.items():
            f.write(f"### {k} queries (test scenes {TEST})\n\n{t.to_markdown(index=False)}\n\n")
    plt.close("all")


def finish(pq: pd.DataFrame) -> None:
    # per-object breakdown of the full system
    full = pq[pq["system"] == "C regions + verification"]
    full.groupby("object")[["R@1", "last_ok", "verified", "objloc_err_m", "objloc_odo_err_m"]].mean().round(2) \
        .to_csv(OUT / "per_object_full_system.csv")

    # compact memories on the test scenes (pooled)
    vs = []
    for s in TEST:
        df = evaluate_compact(bank(s, "both"), DATA / f"scene{s}", dims=(1024, 4096, 16384), verbose=False)
        vs.append(df.assign(scene=s))
    vs = pd.concat(vs)
    vsa = vs.groupby(["method", "D"], dropna=False, sort=False)[["memory_bytes", "R@1", "R@5", "last_ok",
                                                                   "robot_err_m", "ms_per_query"]].mean().reset_index()
    vsa.to_csv(OUT / "vsa.csv", index=False)
    plot_vsa(vsa[vsa["memory_bytes"] > 0], "R@1", out=OUT / "vsa_R1.png")

    # examples from test scene 1
    d = DATA / "scene1"
    objs = pd.read_csv(d / "objects.csv").set_index("object")
    labels = pd.read_csv(d / "labels.csv")
    ex = OUT / "examples"
    ex.mkdir(exist_ok=True)
    for qfile in ("queries/toolbox_studio_0.jpg", "queries/toolbox_insitu_0.jpg", "queries/cat_studio_0.jpg"):
        obj = Path(qfile).stem.split("_")[0]
        for name, (mode, params) in (("global", SYSTEMS["B regions, global"]), ("verified", SYSTEMS["C regions + verification"])):
            bk = bank(1, mode)
            rgb = read_rgb(d / qfile)
            res = query_image(bk, rgb, params)
            stem = ex / f"{Path(qfile).stem}_{name}"
            plot_answer(res, d, true_xy=tuple(objs.loc[obj, ["x", "y"]]),
                        title=f"{Path(qfile).name} - {name}").savefig(f"{stem}_floorplan.png", dpi=140, bbox_inches="tight")
            plot_top_matches(res, rgb, d).savefig(f"{stem}_top.png", dpi=110, bbox_inches="tight")
            plot_scores_over_time(res, labels, obj).savefig(f"{stem}_scores.png", dpi=110, bbox_inches="tight")
            plt.close("all")

    (OUT / "protocol.json").write_text(json.dumps({"tune_scenes": TUNE, "test_scenes": TEST,
                                                   "params": vars(QueryParams()) | {"query_views": list(QueryParams().query_views)}},
                                                  indent=2))
    print(open(OUT / "tables.md").read())
    print(vsa.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", default="classical", help="e.g. classical | dinov2 | dinov2:model_name=...")
    ap.add_argument("--tag", default=None, help="results go to results/benchmark_<tag> (default: extractor name)")
    ap.add_argument("--tables-only", action="store_true", help="rebuild tables/plots from saved per_query.csv")
    a = ap.parse_args()
    EXTRACTOR = parse_extractor_arg(a.extractor)
    tag = a.tag or (None if EXTRACTOR["name"] == "classical" else EXTRACTOR["name"])
    if tag:
        BANKS = ROOT / "banks" / f"bench_{tag}"
        OUT = ROOT / "results" / f"benchmark_{tag}"
    if a.tables_only:
        pq = pd.read_csv(OUT / "per_query.csv")
        write_tables(pq)
        finish(pq)
    else:
        main()
