"""Measure the system fairly.

Inputs (in the dataset folder)
------------------------------
labels.csv   object, start_frame, end_frame   (inclusive ranges of frames in
             which the object is visible; one row per continuous sighting)
queries.csv  file, object                      (query photos, path relative to
             the dataset folder)
objects.csv  object, x, y   (optional: where the object really is at the end of
             the recording, in floor-plan metres)

Metrics per query
-----------------
R@1, R@5, R@10  is any of the top-K frames one where the object is visible?
AP              average precision of the full frame ranking (how well ALL the
                frames showing the object are ranked above the others)
last_ok         does the predicted last sighting overlap the true last
                sighting in time (within `time_tol_s`)?
robot_err_m     distance from the reported position to the nearest robot
                position during the true last sighting (0 when the answer is
                one of those frames)
object_err_m    distance from the reported position to the object's true
                position (only if objects.csv exists) - how far you would
                still have to search
time_err_s      |predicted last-seen time - true last-seen time|
latency_ms      query time on this machine (embedding + search)

Aggregates are means with 95% bootstrap confidence intervals (resampling
queries), because with tens of queries a single number hides a lot of noise.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .frames import frame_path
from .imageio import read_rgb
from .memory import MemoryBank
from .query import QueryParams, embed_query, find_sightings, query_local, run_query, smooth_scores

KS = (1, 5, 10)


# ------------------------------------------------------------------ ground truth

def load_labels(path: str | Path) -> pd.DataFrame:
    lab = pd.read_csv(path)
    need = {"object", "start_frame", "end_frame"}
    if not need.issubset(lab.columns):
        raise ValueError(f"labels.csv needs columns {sorted(need)}")
    if (lab["end_frame"] < lab["start_frame"]).any():
        raise ValueError("labels.csv has end_frame < start_frame")
    return lab


def visible_frames(labels: pd.DataFrame, obj: str, difficult: bool = False) -> set[int]:
    """Frames where `obj` is clearly visible (difficult=False) or only barely
    visible (difficult=True: rows with difficult == 1, e.g. tiny or mostly hidden)."""
    rows = labels[labels["object"] == obj]
    if "difficult" in rows.columns:
        rows = rows[rows["difficult"].fillna(0).astype(int) == int(difficult)]
    elif difficult:
        return set()
    return {f for r in rows.itertuples() for f in range(int(r.start_frame), int(r.end_frame) + 1)}


def true_last_run(frames: pd.DataFrame, vis: set[int], max_gap_s: float) -> pd.DataFrame:
    """Frames of the last continuous sighting in the ground truth, grouped the
    same way as predictions (gaps > max_gap_s start a new sighting)."""
    v = frames[frames["frame_id"].isin(vis)].sort_values("t")
    if v.empty:
        return v
    new = v["t"].diff().fillna(np.inf) > max_gap_s
    groups = new.cumsum()
    return v[groups == groups.iloc[-1]]


# ------------------------------------------------------------------ metrics

def average_precision(ranked_ids: np.ndarray, relevant: set[int]) -> float:
    if not relevant:
        return float("nan")
    hits = np.isin(ranked_ids, list(relevant))
    if not hits.any():
        return 0.0
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(prec[hits].sum() / len(relevant))


def score_query(scores: pd.DataFrame, sightings: list[dict], vis: set[int], frames: pd.DataFrame,
                gt_last: pd.DataFrame, obj_xy: tuple[float, float] | None, time_tol_s: float,
                ignore: set[int] = frozenset(), rank_col: str = "score") -> dict:
    """`ignore` = 'difficult' frames (object barely visible). They are left out
    of the ranking metrics, and a last sighting that lands on one of them AFTER
    the last clear sighting also counts as correct (the object really was
    there, just hard to see)."""
    col = rank_col if rank_col in scores.columns else "score"
    ranked = scores.sort_values(col, ascending=False)["frame_id"].to_numpy()
    if ignore:
        ranked = ranked[~np.isin(ranked, list(ignore))]
    m = {f"R@{k}": float(bool(set(ranked[:k]) & vis)) for k in KS}
    m["AP"] = average_precision(ranked, vis)
    last = sightings[-1] if sightings else None
    if last is None or gt_last.empty:
        m.update(last_ok=0.0, robot_err_m=np.nan, object_err_m=np.nan, time_err_s=np.nan)
        return m
    g0, g1 = float(gt_last["t"].min()), float(gt_last["t"].max())
    ok = last["t_end"] >= g0 - time_tol_s and last["t_start"] <= g1 + time_tol_s
    late = frames[frames["frame_id"].isin(ignore) & (frames["t"] > g1)]
    if not ok and not late.empty:
        ok = bool(set(last["frame_ids"]) & set(late["frame_id"]))
    m["last_ok"] = float(ok)
    ref = pd.concat([gt_last, late]) if ok and not late.empty else gt_last
    d = np.hypot(ref["x"] - last["x"], ref["y"] - last["y"])
    m["robot_err_m"] = float(d.min())
    m["object_err_m"] = float(np.hypot(obj_xy[0] - last["x"], obj_xy[1] - last["y"])) if obj_xy else np.nan
    m["time_err_s"] = abs(last["t_end"] - g1)
    m["n_sightings"] = len(sightings)
    return m


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate(per_query: pd.DataFrame) -> dict:
    out = {"n_queries": int(len(per_query))}
    for col in ["R@1", "R@5", "R@10", "AP", "last_ok", "robot_err_m", "object_err_m", "objloc_err_m", "objloc_odo_err_m",
                "time_err_s", "verified", "latency_ms"]:
        if col not in per_query or per_query[col].isna().all():
            continue
        x = per_query[col].to_numpy(float)
        lo, hi = bootstrap_ci(x)
        out[col] = {"mean": float(np.nanmean(x)), "median": float(np.nanmedian(x)), "ci95": [lo, hi]}
    return out


# ------------------------------------------------------------------ driver

def evaluate(bank: MemoryBank, dataset_dir: str | Path, params: QueryParams | None = None,
             time_tol_s: float = 1.0, sweep=None, queries_file: str = "queries.csv",
             verbose: bool = True) -> dict:
    """Run every query in queries.csv against the bank. Returns a dict with
    per-query rows, aggregates and a threshold sweep."""
    p = params or QueryParams()
    dataset_dir = Path(dataset_dir)
    labels = load_labels(dataset_dir / "labels.csv")
    queries = pd.read_csv(dataset_dir / queries_file)
    objects = None
    if (dataset_dir / "objects.csv").exists():
        objects = pd.read_csv(dataset_dir / "objects.csv").set_index("object")
    frames = bank.frames

    rows, cache = [], []
    for q in queries.itertuples():
        vis = visible_frames(labels, q.object)
        if not vis:
            print(f"warning: no labelled frames for object {q.object!r}; skipping {q.file}")
            continue
        rgb = read_rgb(frame_path(dataset_dir, q.file), max_side=1024)
        t0 = time.perf_counter()
        qv = embed_query(bank, rgb, p)
        loc = query_local(bank, rgb) if p.verify else None
        res = run_query(bank, qv, p, loc)
        latency = (time.perf_counter() - t0) * 1000
        gt_last = true_last_run(frames, vis, p.max_gap_s)
        ign = visible_frames(labels, q.object, difficult=True)
        obj_xy = tuple(objects.loc[q.object, ["x", "y"]]) if objects is not None and q.object in objects.index else None
        m = score_query(res.scores, res.sightings, vis, frames, gt_last, obj_xy, time_tol_s, ign, "rank_score")
        oe = res.object_estimate
        m["objloc_err_m"] = (float(np.hypot(oe["x"] - obj_xy[0], oe["y"] - obj_xy[1]))
                             if oe is not None and obj_xy is not None and m["last_ok"] == 1 else np.nan)
        m["objloc_method"] = oe["method"] if oe else ""
        m["verified"] = float(res.verified)
        m.update(query=q.file, object=q.object, latency_ms=latency,
                 pred_frame=res.last_seen["frame_id"] if res.last_seen else -1,
                 true_last_frames=f"{int(gt_last['frame_id'].min())}-{int(gt_last['frame_id'].max())}",
                 top1_frame=int(res.top.iloc[0]["frame_id"]), top1_score=float(res.top.iloc[0]["score"]))
        rows.append(m)
        cache.append((res.scores[["frame_id", "t", "x", "y", "raw_score"]].copy(), vis, gt_last, obj_xy, ign))
        if verbose:
            print(f"  {q.file:<32} {q.object:<12} R@1={m['R@1']:.0f} R@5={m['R@5']:.0f} "
                  f"last_ok={m['last_ok']:.0f} err={m['robot_err_m']:.2f}m")

    per_query = pd.DataFrame(rows)
    result = {"params": vars(p) | {"query_views": list(p.query_views)}, "bank": bank.config,
              "memory_mb": bank.nbytes() / 1e6,
              "local_mb": (bank.local.nbytes() / 1e6) if (bank.local is not None and p.verify) else 0.0,
              "per_query": per_query, "summary": aggregate(per_query)}

    # How sensitive is the UNVERIFIED (stage-1) last-seen answer to the score
    # threshold? (scores are cached, so this is cheap)
    sweep = sweep if sweep is not None else np.round(np.arange(0.5, 1.001, 0.05), 2)
    sw = []
    for rel in sweep:
        lok, err = [], []
        for sc, vis, gt_last, obj_xy, ign in cache:
            s = sc.assign(score=smooth_scores(sc["raw_score"].to_numpy(), p.smooth))
            thr = max(p.min_score, rel * float(s["score"].max()))
            m = score_query(s, find_sightings(s, thr, p.max_gap_s), vis, frames, gt_last, obj_xy, time_tol_s, ign)
            lok.append(m["last_ok"]); err.append(m["robot_err_m"])
        sw.append({"rel_threshold": float(rel), "last_ok": float(np.mean(lok)), "robot_err_m": float(np.nanmean(err))})
    result["threshold_sweep"] = pd.DataFrame(sw)
    return result


def save_result(result: dict, out_dir: str | Path, name: str = "eval") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result["per_query"].to_csv(out / f"{name}_per_query.csv", index=False)
    result["threshold_sweep"].to_csv(out / f"{name}_threshold_sweep.csv", index=False)
    js = {k: v for k, v in result.items() if k not in ("per_query", "threshold_sweep")}
    (out / f"{name}_summary.json").write_text(json.dumps(js, indent=2, default=float))


def summary_table(results: dict[str, dict]) -> pd.DataFrame:
    """One row per named configuration, means with 95% CI."""
    rows = []
    for name, r in results.items():
        s = r["summary"]
        row = {"config": name, "queries": s["n_queries"]}
        for col in ["R@1", "R@5", "AP", "last_ok", "robot_err_m", "object_err_m", "objloc_err_m", "latency_ms"]:
            if col in s:
                lo, hi = s[col]["ci95"]
                fmt = "{:.2f}" if col.endswith(("_m",)) else ("{:.0f}" if col == "latency_ms" else "{:.2f}")
                row[col] = fmt.format(s[col]["mean"]) + (f" [{fmt.format(lo)}, {fmt.format(hi)}]" if col != "latency_ms" else "")
        row["memory_MB"] = f"{r['memory_mb'] + r.get('local_mb', 0.0):.2f}"
        rows.append(row)
    return pd.DataFrame(rows)
