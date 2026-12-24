"""Answer "where did the robot last see this?" for a query photo.

Stage 1 - retrieval (fast, approximate)
  1. Describe the query photo (whole photo + optional centre crop; a frame's
     score is its best match to any query view).
  2. Score every frame of the memory (best entry per frame).

Stage 2 - geometric verification (optional, recommended; verify.py)
  3. RootSIFT + MAGSAC homography between the query and a shortlist of frames
     (top-N plus every frame within `loose_rel` of the best score).
  4. Frames with at least max(min_inliers, rel_inliers * best inliers) inliers
     are VERIFIED sightings. If nothing verifies, fall back to stage 1.

Stage 3 - sightings and the answer
  5. Candidate frames (verified frames, or frames scoring >= rel_threshold *
     best score in the fallback) are grouped into sightings: runs whose
     consecutive frames are at most `max_gap_s` apart.
  6. The last sighting is the answer. "Where the robot was" = the robot's
     position at that sighting's best frame. "Where the object is" = rays from
     every frame of that sighting triangulated (localise.py).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .imageio import read_rgb
from .memory import MemoryBank


@dataclass
class QueryParams:
    top_k: int = 5
    rel_threshold: float = 0.85
    min_score: float = 0.0
    max_gap_s: float = 2.0
    smooth: int = 1                  # odd window (frames) for a temporal opening filter; 1 = off
    query_views: tuple = ("full", "center")
    center_frac: float = 0.6
    verify: bool = True              # geometric verification, if the memory has local features
    min_inliers: int = 12
    rel_inliers: float = 0.0         # also require >= this fraction of the best inlier count
    shortlist: int = 40
    loose_rel: float = 0.5
    max_candidates: int = 200
    verify_all: bool = False
    localise: bool = True
    loc_window_s: float = 1.5        # also use frames this close in time to the last sighting ...
    loc_min_inliers: int = 6         # ... if they have at least this many inliers (more rays, more baseline)


@dataclass
class QueryResult:
    scores: pd.DataFrame             # every frame: score (global), inliers, rank_score
    top: pd.DataFrame                # top-k frames by rank_score
    sightings: list[dict]
    last_seen: dict | None
    threshold: float
    verified: bool = False
    object_estimate: dict | None = None
    latency_ms: float = 0.0
    params: QueryParams = field(default_factory=QueryParams)
    verification: dict = field(default_factory=dict)   # frame_id -> Verification, for every verified frame
    q_local: tuple | None = None                       # query keypoints, to look again at chosen frames

    def summary(self) -> str:
        lines = ["Top matches:"]
        for r in self.top.itertuples():
            inl = f"  inliers={int(r.inliers):3d}" if self.verified or r.inliers > 0 else ""
            lines.append(f"  frame {r.frame_id:5d}  t={r.t:7.1f}s  score={r.score:.3f}{inl}  "
                         f"robot at ({r.x:.2f}, {r.y:.2f}) m")
        how = "geometrically verified" if self.verified else f"score >= {self.threshold:.3f} (not verified)"
        lines.append(f"{len(self.sightings)} sighting(s), {how}")
        if self.last_seen:
            ls = self.last_seen
            lines.append(f"Last seen: t={ls['t_start']:.1f}-{ls['t_end']:.1f}s, best frame {ls['frame_id']}, "
                         f"robot at ({ls['x']:.2f}, {ls['y']:.2f}) m")
        if self.object_estimate:
            oe = self.object_estimate
            lines.append(f"Object estimated at ({oe['x']:.2f}, {oe['y']:.2f}) m "
                         f"[{oe['method']}, {oe['n_rays']} rays, spread {oe['spread_deg']:.0f} deg]")
        return "\n".join(lines)


def query_views(rgb: np.ndarray, views=("full", "center"), center_frac: float = 0.6) -> list[np.ndarray]:
    out = []
    h, w = rgb.shape[:2]
    for v in views:
        if v == "full":
            out.append(rgb)
        elif v == "center":
            ch, cw = int(h * center_frac), int(w * center_frac)
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            out.append(rgb[y0:y0 + ch, x0:x0 + cw])
        else:
            raise ValueError(f"unknown query view {v!r}")
    return out


def smooth_scores(scores: np.ndarray, window: int) -> np.ndarray:
    """Morphological opening (min then max filter) over time: removes isolated
    one-frame peaks narrower than `window` while keeping longer sightings."""
    if window <= 1:
        return scores
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    return maximum_filter1d(minimum_filter1d(scores, window, mode="nearest"), window, mode="nearest")


def find_sightings(scores: pd.DataFrame, threshold: float, max_gap_s: float, col: str = "score") -> list[dict]:
    """Group frames with scores[col] >= threshold into time-contiguous sightings."""
    s = scores[scores[col] >= threshold].sort_values("t")
    if s.empty:
        return []
    new = s["t"].diff().fillna(np.inf) > max_gap_s
    out = []
    for _, g in s.groupby(new.cumsum()):
        best = g.loc[g[col].idxmax()]
        out.append({
            "t_start": float(g["t"].min()), "t_end": float(g["t"].max()),
            "frame_ids": g["frame_id"].astype(int).tolist(),
            "frame_id": int(best["frame_id"]), "score": float(best[col]),
            "x": float(best["x"]), "y": float(best["y"]), "n_frames": int(len(g)),
        })
    return out


def _candidates(scores: pd.DataFrame, p: QueryParams) -> np.ndarray:
    if p.verify_all:
        return scores["frame_id"].to_numpy()
    top = scores.nlargest(p.shortlist, "score")["frame_id"]
    loose = scores[scores["score"] >= p.loose_rel * scores["score"].max()].nlargest(p.max_candidates, "score")["frame_id"]
    return np.unique(np.concatenate([top.to_numpy(), loose.to_numpy()]))


def run_query(bank: MemoryBank, qvecs: np.ndarray, params: QueryParams | None = None,
              q_local: tuple[np.ndarray, np.ndarray] | None = None) -> QueryResult:
    """Score the memory with precomputed query vectors ([views, D]) and,
    optionally, query keypoints (points, RootSIFT descriptors)."""
    p = params or QueryParams()
    t0 = time.perf_counter()
    scores = bank.frame_scores(qvecs)
    scores["raw_score"] = scores["score"]
    scores["score"] = smooth_scores(scores["raw_score"].to_numpy(), p.smooth)
    scores["inliers"] = 0
    ver = {}
    verified = False
    thr = max(p.min_score, p.rel_threshold * float(scores["score"].max()))

    if p.verify and q_local is not None and bank.local is not None:
        from .verify import VerifyParams, verify_frames
        vp = VerifyParams(shortlist=p.shortlist, loose_rel=p.loose_rel, max_candidates=p.max_candidates,
                          min_inliers=p.min_inliers, verify_all=p.verify_all)
        ver = verify_frames(q_local[0], q_local[1], bank.local, _candidates(scores, p), vp)
        scores["inliers"] = scores["frame_id"].map({k: v.inliers for k, v in ver.items()}).fillna(0).astype(int)
        inl_thr = max(p.min_inliers, p.rel_inliers * scores["inliers"].max())
        if (scores["inliers"] >= inl_thr).any():
            verified = True
            thr = float(inl_thr)

    if verified:
        ok = scores["inliers"] >= thr
        scores["rank_score"] = np.where(ok, 1000.0 + scores["inliers"], 0.0) + scores["score"]
        sightings = find_sightings(scores, thr, p.max_gap_s, col="inliers")
    else:
        scores["rank_score"] = scores["score"]
        sightings = find_sightings(scores, thr, p.max_gap_s)
    top = scores.nlargest(p.top_k, "rank_score")
    last = sightings[-1] if sightings else None

    obj = None
    if p.localise and last is not None:
        obj = _localise(bank, scores, last, ver, p)
    ms = (time.perf_counter() - t0) * 1000
    return QueryResult(scores, top, sightings, last, thr, verified, obj, ms, p, ver, q_local)


def _localise(bank: MemoryBank, scores: pd.DataFrame, sighting: dict, ver: dict, p: QueryParams) -> dict | None:
    from .localise import estimate_object_position
    hfov = bank.camera.get("hfov_deg") or bank.config.get("camera", {}).get("hfov_deg")
    if not hfov or "heading" not in bank.frames.columns:
        return None
    sc = scores.set_index("frame_id")
    fids = list(sighting["frame_ids"])
    if ver:
        near = scores[(scores["t"] >= sighting["t_start"] - p.loc_window_s) &
                      (scores["t"] <= sighting["t_end"] + p.loc_window_s) &
                      (scores["inliers"] >= p.loc_min_inliers)]["frame_id"].tolist()
        fids = sorted(set(fids) | set(near))
    obs = []
    for fid in fids:
        v = ver.get(fid)
        width = bank.local.get(fid)[2][1] if bank.local is not None else None
        if v is not None and v.inliers > 0:
            obs.append({"frame_id": fid, "u": float(np.median(v.frame_pts[:, 0])), "width": width, "weight": v.inliers})
        else:
            r = sc.loc[fid]
            if r["kind"] != "region":       # a whole-frame match says nothing about direction
                continue
            fw = r["x1"] if width is None else width
            obs.append({"frame_id": fid, "u": float((r["x0"] + r["x1"]) / 2), "width": fw,
                        "weight": max(float(r["score"]), 1e-3)})
    if not obs or any(o["width"] is None for o in obs):
        return None
    return estimate_object_position(bank.frames, obs, hfov)


def query_local(bank: MemoryBank, rgb: np.ndarray):
    if bank.local is None:
        return None
    from .verify import LocalFeatures
    return LocalFeatures()(rgb)


def embed_query(bank: MemoryBank, rgb: np.ndarray, params: QueryParams | None = None) -> np.ndarray:
    p = params or QueryParams()
    return bank.extractor.embed(query_views(rgb, p.query_views, p.center_frac))


def query_image(bank: MemoryBank, image: str | Path | np.ndarray, params: QueryParams | None = None) -> QueryResult:
    """Full query from an image path or RGB array."""
    p = params or QueryParams()
    rgb = read_rgb(image, max_side=1024) if not isinstance(image, np.ndarray) else image
    t0 = time.perf_counter()
    q = embed_query(bank, rgb, p)
    loc = query_local(bank, rgb) if p.verify else None
    res = run_query(bank, q, p, loc)
    res.latency_ms = (time.perf_counter() - t0) * 1000
    return res
