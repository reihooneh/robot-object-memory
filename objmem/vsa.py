"""Compact memories with vector symbolic architectures (hyperdimensional computing).

Question: can we keep similar accuracy with far less memory?

Encoding
--------
A float descriptor x (D_in numbers) becomes a bipolar hypervector of D
elements in {-1, +1} by sign random projection: h = sign(P^T x), with P a fixed
Gaussian matrix. For two descriptors at angle theta, the expected normalised
dot product of their hypervectors is 1 - 2*theta/pi, so similarity is
preserved (Charikar, 2002). Each hypervector costs D bits.

The memory is split into *places*: consecutive chunks of `cell_frames` frames
along the walk. Each place gets a random bipolar "place" hypervector.

Methods (from largest to smallest memory)
-----------------------------------------
exact     float32 descriptors, cosine search, best frame per place (reference)
binary    every entry stored as its D-bit hypervector (N * D bits)
bundle    one hypervector per place: the majority vote (sign of the sum) of
          everything seen there  (n_places * D bits)
bind      ONE hypervector for the whole walk: sum over items of
          item (x) place, where (x) is element-wise multiplication (binding).
          Unbinding with the query, (M (x) q), gives a noisy place hypervector
          whose similarity to each place vector is that place's score.
          Stored binarised: D bits in total; the place vectors are regenerated
          from the random seed, so they cost nothing to store.
          Capacity is limited: noise grows like sqrt(items / D), so this works
          only when few items per frame are stored (items_per_frame).

This follows the idea of aggregating image descriptors with binding and
bundling (Neubert & Schubert, CVPR 2021) but is a simple, self-contained
version written for this project.
"""

from __future__ import annotations

import time
from math import comb
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import load_labels, true_last_run, visible_frames
from .frames import frame_path
from .imageio import read_rgb
from .memory import MemoryBank
from .query import QueryParams, embed_query


class HDEncoder:
    def __init__(self, d_in: int, D: int = 4096, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.P = rng.standard_normal((d_in, D)).astype(np.float32)
        self.D, self.seed = D, seed

    def encode(self, X: np.ndarray, chunk: int = 2048) -> np.ndarray:
        """[N, d_in] float -> [N, D] int8 in {-1, +1} (in chunks, to bound memory)."""
        X = np.atleast_2d(X).astype(np.float32)
        out = np.empty((len(X), self.D), np.int8)
        for a in range(0, len(X), chunk):
            out[a:a + chunk] = np.where(X[a:a + chunk] @ self.P >= 0, 1, -1)
        return out


def random_bipolar(n: int, D: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.where(rng.random((n, D)) < 0.5, -1, 1).astype(np.int8)


def bundle(hvs: np.ndarray, tie_breaker: np.ndarray) -> np.ndarray:
    """Majority vote; ties are broken by a fixed random hypervector."""
    s = hvs.astype(np.int32).sum(0)
    return np.where(s > 0, 1, np.where(s < 0, -1, tie_breaker)).astype(np.int8)


def place_cells(frames: pd.DataFrame, cell_frames: int) -> pd.DataFrame:
    """Split the time-ordered walk into places of `cell_frames` frames."""
    f = frames.sort_values("t").reset_index(drop=True)
    f["cell"] = np.arange(len(f)) // cell_frames
    return f


def select_items(bank: MemoryBank, items_per_frame: int | None) -> np.ndarray:
    """Indices of entries to put into a compact memory. With a limit, keep the
    frame entry (if any) plus the regions least similar to their whole frame
    (the most 'object-like', distinctive parts)."""
    e = bank.entries
    if items_per_frame is None:
        return e.index.to_numpy()
    keep = []
    for fid, g in e.groupby("frame_id"):
        fr = g[g["kind"] == "frame"]
        rg = g[g["kind"] == "region"]
        keep += fr.index.tolist()
        n = items_per_frame - len(fr)
        if n <= 0 or rg.empty:
            continue
        if len(fr):
            sim = bank.vectors[rg.index] @ bank.vectors[fr.index[0]]
            keep += rg.index[np.argsort(sim)[:n]].tolist()
        else:
            keep += rg.index[:n].tolist()
    return np.array(sorted(keep))


@dataclass
class CompactMemory:
    method: str
    D: int
    cells: pd.DataFrame        # frame_id, t, x, y, cell
    cell_pos: pd.DataFrame     # cell, t_start, t_end, x, y
    store: np.ndarray          # method-dependent
    entry_cell: np.ndarray | None
    place_hv: np.ndarray | None
    nbytes: int

    def scores(self, q_hv: np.ndarray) -> np.ndarray:
        """Score of every place for query hypervectors [views, D] (max over views)."""
        q = q_hv.astype(np.int32)
        if self.method == "binary":
            qf = q.T.astype(np.float32)
            ent = np.concatenate([(self.store[a:a + 2048].astype(np.float32) @ qf).max(1)
                                  for a in range(0, len(self.store), 2048)]) / self.D
            out = np.full(len(self.cell_pos), -np.inf)
            np.maximum.at(out, self.entry_cell, ent)
            return out
        if self.method == "bundle":
            return (self.store.astype(np.int32) @ q.T).max(1) / self.D
        if self.method == "bind":
            # (M (x) q) . p_c  ==  M . (q (x) p_c)
            u = self.store.astype(np.int32)[None, :] * q          # [views, D]
            return (u @ self.place_hv.astype(np.int32).T).max(0) / self.D
        raise ValueError(self.method)


def build_compact(bank: MemoryBank, enc: HDEncoder, method: str, cell_frames: int = 5,
                  items_per_frame: int | None = None, binarize_bind: bool = True) -> CompactMemory:
    cells = place_cells(bank.frames, cell_frames)
    cell_pos = cells.groupby("cell").agg(t_start=("t", "min"), t_end=("t", "max"), x=("x", "median"),
                                         y=("y", "median")).reset_index()
    # use the position of the middle frame of each place
    mid = cells.groupby("cell").apply(lambda g: g.iloc[len(g) // 2][["x", "y"]], include_groups=False)
    cell_pos[["x", "y"]] = mid.to_numpy()
    idx = select_items(bank, items_per_frame)
    ent = bank.entries.loc[idx]
    fid2cell = dict(zip(cells["frame_id"], cells["cell"]))
    ecell = ent["frame_id"].map(fid2cell).to_numpy()
    hv = enc.encode(bank.vectors[idx])
    n_cells, D = len(cell_pos), enc.D
    tie = random_bipolar(1, D, enc.seed + 1)[0]

    if method == "binary":
        return CompactMemory(method, D, cells, cell_pos, hv, ecell, None, len(hv) * D // 8)
    if method == "bundle":
        store = np.stack([bundle(hv[ecell == c], tie) if (ecell == c).any() else tie for c in range(n_cells)])
        return CompactMemory(method, D, cells, cell_pos, store, None, None, n_cells * D // 8)
    if method == "bind":
        P = random_bipolar(n_cells, D, enc.seed + 2)
        M = np.zeros(D, np.int64)
        for a in range(0, len(hv), 2048):
            M += (hv[a:a + 2048].astype(np.int32) * P[ecell[a:a + 2048]].astype(np.int32)).sum(0)
        if binarize_bind:
            M = np.where(M > 0, 1, np.where(M < 0, -1, tie)).astype(np.int8)
            nbytes = D // 8
        else:
            nbytes = D * 4
        return CompactMemory(method, D, cells, cell_pos, M, None, P, nbytes)
    raise ValueError(f"unknown method {method!r}")


def _cell_metrics(cell_scores: np.ndarray, cm_cells: pd.DataFrame, cell_pos: pd.DataFrame, vis: set[int],
                  gt_last: pd.DataFrame, rel: float, time_tol_s: float) -> dict:
    vis_cells = set(cm_cells.loc[cm_cells["frame_id"].isin(vis), "cell"])
    order = np.argsort(-cell_scores)
    m = {f"R@{k}": float(bool(set(order[:k]) & vis_cells)) for k in (1, 5)}
    thr = rel * cell_scores.max() if cell_scores.max() > 0 else cell_scores.max()
    above = np.flatnonzero(cell_scores >= thr)
    # sightings = runs of consecutive places; last run's best place is the answer
    runs = np.split(above, np.flatnonzero(np.diff(above) > 1) + 1)
    last = runs[-1]
    best = last[np.argmax(cell_scores[last])]
    cp = cell_pos.iloc[best]
    g0, g1 = gt_last["t"].min(), gt_last["t"].max()
    t_start, t_end = cell_pos.iloc[last[0]]["t_start"], cell_pos.iloc[last[-1]]["t_end"]
    m["last_ok"] = float(t_end >= g0 - time_tol_s and t_start <= g1 + time_tol_s)
    m["robot_err_m"] = float(np.hypot(gt_last["x"] - cp["x"], gt_last["y"] - cp["y"]).min())
    return m


def evaluate_compact(bank: MemoryBank, dataset_dir, dims=(1024, 4096, 16384), methods=("binary", "bundle", "bind"),
                     cell_frames: int = 5, items_per_frame: int | None = None, rel_threshold: float = 0.85,
                     params: QueryParams | None = None, seed: int = 0, time_tol_s: float = 1.0,
                     queries_file: str = "queries.csv", verbose: bool = True) -> pd.DataFrame:
    """Compare compact memories with the exact float memory at the level of
    places (all methods are scored on the same places, so it is a fair
    comparison). Returns one row per (method, D) with mean metrics."""
    p = params or QueryParams()
    dataset_dir = Path(dataset_dir)
    labels = load_labels(dataset_dir / "labels.csv")
    queries = pd.read_csv(dataset_dir / queries_file)

    # embed queries once
    qs = []
    for q in queries.itertuples():
        vis = visible_frames(labels, q.object)
        if not vis:
            continue
        qv = bank.prepare_query(embed_query(bank, read_rgb(frame_path(dataset_dir, q.file), 1024), p))
        qs.append((qv, vis, true_last_run(bank.frames, vis, p.max_gap_s)))

    cells = place_cells(bank.frames, cell_frames)
    cell_pos = cells.groupby("cell").agg(t_start=("t", "min"), t_end=("t", "max")).reset_index()
    mid = cells.groupby("cell").apply(lambda g: g.iloc[len(g) // 2][["x", "y"]], include_groups=False)
    cell_pos[["x", "y"]] = mid.to_numpy()
    fid2cell = dict(zip(cells["frame_id"], cells["cell"]))

    rows = []
    idx = select_items(bank, items_per_frame)
    V = bank.vectors[idx]
    # chance level: a random ranking of places
    n_cells = len(cell_pos)
    r1, r5 = [], []
    for _, vis, _ in qs:
        k = len(set(cells.loc[cells["frame_id"].isin(vis), "cell"]))
        r1.append(k / n_cells)
        r5.append(1 - comb(n_cells - k, 5) / comb(n_cells, 5))
    rows.append({"method": "random ranking", "D": None, "memory_bytes": 0, "R@1": np.mean(r1), "R@5": np.mean(r5),
                 "last_ok": np.nan, "robot_err_m": np.nan, "ms_per_query": 0.0})

    # exact float reference, scored per place exactly like the compact memories
    sels = [("exact float16", np.arange(len(bank.vectors)))]
    if items_per_frame is not None:
        sels.append((f"exact float16 ({items_per_frame} items/frame)", idx))
    for label, sel in sels:
        ec = bank.entries.loc[sel, "frame_id"].map(fid2cell).to_numpy()
        Vs = bank.vectors[sel]
        ms, t0 = [], time.perf_counter()
        for qv, vis, gt in qs:
            s = np.full(len(cell_pos), -np.inf)
            np.maximum.at(s, ec, (Vs @ qv.T).max(1))
            ms.append(_cell_metrics(s, cells, cell_pos, vis, gt, rel_threshold, time_tol_s))
        rows.append(_row(label, None, Vs.size * 2, ms, (time.perf_counter() - t0) / max(1, len(qs))))

    for D in dims:
        enc = HDEncoder(V.shape[1], D, seed)
        for method in methods:
            cm = build_compact(bank, enc, method, cell_frames, items_per_frame)
            ms, t0 = [], time.perf_counter()
            for qv, vis, gt in qs:
                s = cm.scores(enc.encode(qv))
                ms.append(_cell_metrics(s, cells, cell_pos, vis, gt, rel_threshold, time_tol_s))
            rows.append(_row(method, D, cm.nbytes, ms, (time.perf_counter() - t0) / max(1, len(qs))))
            if verbose:
                r = rows[-1]
                print(f"  {method:<7} D={D:<6} {r['memory_bytes'] / 1e3:9.1f} kB  R@1={r['R@1']:.2f} "
                      f"last_ok={r['last_ok']:.2f} err={r['robot_err_m']:.2f}m")
    return pd.DataFrame(rows)


def _row(method, D, nbytes, ms, sec):
    df = pd.DataFrame(ms)
    return {"method": method, "D": D, "memory_bytes": int(nbytes), "R@1": df["R@1"].mean(), "R@5": df["R@5"].mean(),
            "last_ok": df["last_ok"].mean(), "robot_err_m": df["robot_err_m"].mean(), "ms_per_query": sec * 1000}
