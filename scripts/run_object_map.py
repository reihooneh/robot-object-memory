"""Object-level map benchmark: one node per object instead of one per view.

    python scripts/run_object_map.py            # needs the DINOv2 memories from run_benchmark.py --extractor dinov2

For every query photo the full system (DINOv2 regions + geometric
verification) finds the verified frames; objectmap.py turns them into object
nodes. We count how many objects each method puts on the map for that one
object (truth: 1), check every placement against the true positions, and
check the change detection (toolbox moved, coffee poster removed, the rest
unchanged).

Set-ups: position from depth or from crossing rays (no depth), heading from
the video or from odometry. Lab 0 is the tuning lab; labs 1 and 2 are test
labs. The two association rules added while developing the object map (size-
aware merging and counting at most 3 looks per pass) were designed while
looking at 12 lab-1 queries, so lab 2 is also reported on its own as the
fully held-out lab.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from objmem.memory import MemoryBank
from objmem.objectmap import DepthReader, ObjectMapParams, build_object, frames_for_map
from objmem.query import QueryParams, query_image
from objmem.scenegraph import SceneGraph
from objmem.synthetic import Scene, add_depth

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bench"
BANKS = ROOT / "banks" / "bench_dinov2"
OUT = ROOT / "results" / "object_map"
LABS = {0: "tune", 1: "test", 2: "test"}
HEADING_SIGMA = {"odometry": 2.0, "video": 10.0}   # video: mean heading error measured on the TUNING lab (0)
SETUPS = {  # name: (use depth, heading source)
    "depth + odometry heading": (True, "odometry"),
    "depth + video heading": (True, "video"),
    "no depth + odometry heading": (False, "odometry"),
    "no depth + video heading": (False, "video"),
}
MATCH_M = 1.0


def truth(seed: int) -> dict:
    """True placements of each object: [(x, y, present at the end?)], and its true status."""
    sc = Scene(seed)
    l1, l2 = sc.object_positions("lap1"), sc.object_positions("lap2")
    out = {}
    for name in sorted(set(l1) | set(l2)):
        pls = []
        for pos, state in ((l1.get(name), "lap1"), (l2.get(name), "lap2")):
            if pos is None:
                continue
            if pls and math.hypot(pls[-1][0] - pos[0], pls[-1][1] - pos[1]) < 0.05:
                continue
            pls.append([pos[0], pos[1], True])
        if name not in l2:
            pls[-1][2] = False
        if len(pls) == 2:
            pls[0][2] = False
        status = "moved" if len(pls) == 2 else ("present" if pls[0][2] else "removed")
        current = next(((x, y) for x, y, pres in pls if pres), None)
        out[name] = {"placements": pls, "status": status, "current": current}
    return out


def score(node, tr: dict) -> dict:
    real = [p for p in node.placements if not p.lookalike]
    # greedy matching of predicted to true placements
    pairs = sorted(((math.hypot(p.x - t[0], p.y - t[1]), i, j) for i, p in enumerate(real)
                    for j, t in enumerate(tr["placements"])))
    used_p, used_t, matched = set(), set(), []
    for d, i, j in pairs:
        if d <= MATCH_M and i not in used_p and j not in used_t:
            used_p.add(i); used_t.add(j); matched.append((d, real[i], tr["placements"][j]))
    tp = len(matched)
    change_ok = [((p.vacated_at is None) == t[2]) for _, p, t in matched]
    cur = node.current
    if tr["current"] is None:
        cur_ok = cur is None
        cur_err = np.nan
    else:
        cur_err = math.hypot(cur.x - tr["current"][0], cur.y - tr["current"][1]) if cur is not None else np.nan
        cur_ok = cur is not None and cur_err <= MATCH_M
    return {"found": int(bool(real)), "n_objects": node.n_objects if real else 0,
            "count_ok": int(bool(real) and node.n_objects == 1),
            "placements_pred": len(real), "placements_true": len(tr["placements"]),
            "tp": tp, "fp": len(real) - tp, "fn": len(tr["placements"]) - tp,
            "placement_err_m": float(np.mean([d for d, _, _ in matched])) if matched else np.nan,
            "change_ok": float(np.mean(change_ok)) if change_ok else np.nan,
            "status_pred": node.status, "status_true": tr["status"], "status_ok": int(node.status == tr["status"]),
            "current_ok": int(cur_ok), "current_err_m": cur_err, "ambiguous": int(node.ambiguous),
            "lookalikes": len(node.placements) - len(real)}


def with_heading(bank: MemoryBank, d: Path, source: str) -> pd.DataFrame:
    fr = frames_for_map(bank)
    f = "poses_odometry.csv" if source == "odometry" else "poses.csv"
    h = pd.read_csv(d / f).set_index("frame_id")["heading"]
    return fr.assign(heading=fr["frame_id"].map(h))


def main():
    global LABS, OUT
    if "--tune-only" in sys.argv:          # develop on lab 0 without looking at the test labs
        LABS = {0: "tune"}
        OUT = OUT.parent / "object_map_tuning"
    OUT.mkdir(parents=True, exist_ok=True)
    params = ObjectMapParams()
    rows = []
    for seed, role in LABS.items():
        d = DATA / f"scene{seed}"
        if "depth_file" not in pd.read_csv(d / "frames.csv").columns:
            add_depth(d, seed)
        bank = MemoryBank.load(BANKS / f"scene{seed}_both")
        hfov = bank.camera.get("hfov_deg") or json.loads((d / "camera.json").read_text())["hfov_deg"]
        frames = {src: with_heading(bank, d, src) for src in ("odometry", "video")}
        depth = DepthReader(d)
        tr = truth(seed)
        q = pd.read_csv(d / "queries.csv")
        graph_nodes = {}
        for row in q.itertuples():
            res = query_image(bank, d / row.file, QueryParams())
            n_frames = int(sum(v.inliers >= params.min_inliers for v in res.verification.values()))
            for setup, (use_depth, src) in SETUPS.items():
                prm = dataclasses.replace(params, heading_sigma_deg=HEADING_SIGMA[src])
                node = build_object(row.object, frames[src], res, hfov, bank=bank,
                                    depth=depth if use_depth else None, params=prm)
                rows.append({"lab": seed, "role": role, "setup": setup, "query": row.file, "object": row.object,
                             "kind": row.kind, "per_frame_count": n_frames, "per_sighting_count": len(
                                 [s for s in res.sightings]) if res.verified else 0,
                             **score(node, tr[row.object])})
                if setup == "depth + video heading" and row.file.endswith("insitu_0.jpg"):
                    graph_nodes[row.object] = node
            print(f"lab {seed} {row.file}: {n_frames} verified frames")
        if seed == 1:   # example scene graph for the report
            g = SceneGraph.from_trajectory(frames["video"])
            for node in graph_nodes.values():
                g.add_object(node)
            g.save(OUT / "scene_graph_lab1.json")
            route = g.route_to("toolbox", (1.5, 1.4))
            (OUT / "route_lab1_toolbox.json").write_text(json.dumps(route, indent=1, default=float))
    pq = pd.DataFrame(rows)
    pq.to_csv(OUT / "per_query.csv", index=False)
    write_tables(pq)


def summarise(g: pd.DataFrame) -> dict:
    f = g[g["found"] == 1]
    tp, fp, fn = g["tp"].sum(), g["fp"].sum(), g["fn"].sum()
    return {"queries": len(g), "found": g["found"].mean(),
            "objects per query: per frame": g["per_frame_count"].mean(),
            "objects per query: per sighting": g["per_sighting_count"].mean(),
            "objects per query: object map": f["n_objects"].mean() if len(f) else np.nan,
            "count correct (found)": f["count_ok"].mean() if len(f) else np.nan,
            "placement precision": tp / max(tp + fp, 1), "placement recall": tp / max(tp + fn, 1),
            "placement error m": g["placement_err_m"].mean(),
            "change correct": g["change_ok"].mean(),
            "status correct": g["status_ok"].mean(),
            "current location correct": g["current_ok"].mean(),
            "current location error m": g["current_err_m"].mean()}


def write_tables(pq: pd.DataFrame) -> None:
    out = []
    for (role, setup), g in pq.groupby(["role", "setup"], sort=False):
        out.append({"labs": role, "setup": setup, **summarise(g)})
    for setup, g in pq[pq["lab"] == 2].groupby("setup", sort=False) if (pq["lab"] == 2).any() else []:
        out.append({"labs": "lab 2 only", "setup": setup, **summarise(g)})
    t = pd.DataFrame(out)
    t.round(3).to_csv(OUT / "summary.csv", index=False)
    role = "test" if (pq["role"] == "test").any() else "tune"
    main_setup = pq[(pq["role"] == role) & (pq["setup"] == "depth + video heading")]
    po = []
    for obj, g in main_setup.groupby("object", sort=False):
        po.append({"object": obj, "true status": g["status_true"].iloc[0], **summarise(g)})
    pd.DataFrame(po).round(3).to_csv(OUT / "per_object.csv", index=False)
    cm = pd.crosstab(main_setup["status_true"], main_setup["status_pred"])
    cm.to_csv(OUT / "status_confusion.csv")
    print(t.round(2).to_string())
    print(pd.DataFrame(po).round(2).to_string())
    print(cm)


if __name__ == "__main__":
    main()
