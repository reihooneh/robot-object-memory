"""The Booster K1 lab walks (walk 1, walk 2): poses, one map, memory, object map.

    python scripts/extract_k1_bag.py k1-walks/bags/walk1 data/k1/walk1 --fps 10
    python scripts/extract_k1_bag.py k1-walks/bags/walk2 data/k1/walk2 --fps 10
    python scripts/run_k1_walks.py data/k1 --queries data/k1/queries

Steps
1. Camera path of each walk: RGB-D odometry for distance, motion sensor (IMU yaw) plus the
   head's yaw joint for heading (walk 2's odometry position is frozen, so both walks use the
   same method). Walk 1's own odometry is kept as a cross-check.
2. One map: walk 2 is placed in walk 1's frame from places both walks saw (RGB-D relocalisation).
3. Memory: every 4th frame (2.5 per second) of both walks, DINOv2 regions + RootSIFT keypoints.
4. For every query photo: full query, then the object node (placements, moved / removed /
   present), and a scene graph of the lab with all objects.

Outputs go to <root>/results: poses, alignment, per-query object nodes, scene graph.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from objmem.memory import MemoryBank
from objmem.objectmap import DepthReader, ObjectMapParams, build_object, frames_for_map
from objmem.query import QueryParams, query_image
from objmem.rgbd_odometry import align_2d, apply_transform, relocalise_walk, run_vo
from objmem.scenegraph import SceneGraph

STEP = 4


def sensor(walk: Path, stamps: np.ndarray, name: str, col: str, angle: bool = False) -> np.ndarray:
    tab = pd.read_csv(walk / name)
    v = tab[col].to_numpy()
    return np.interp(stamps, tab["stamp"].to_numpy(), np.unwrap(v) if angle else v)


def walk_poses(walk: Path, out: Path) -> pd.DataFrame:
    f = out / f"poses_{walk.name}.csv"
    if f.exists():
        return pd.read_csv(f)
    fr = pd.read_csv(walk / "frames.csv")
    s = fr["stamp"].to_numpy()
    prior = sensor(walk, s, "imu.csv", "yaw", True) + sensor(walk, s, "joints.csv", "AAHead_Yaw")
    vo = run_vo(walk, verbose=True, heading_prior=prior)
    vo.to_csv(f, index=False)
    return vo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder with walk1/ and walk2/ (from extract_k1_bag.py)")
    ap.add_argument("--queries", required=True, help="folder of object photos, one object per file (name = object)")
    ap.add_argument("--bank-cache", default=None)
    ap.add_argument("--extractor", default='{"name": "dinov2", "pooling": "cls", "region_method": "crop"}',
                    help="extractor settings as JSON, or the path of a memory's config.json to copy them from")
    ap.add_argument("--heading-sigma-deg", type=float, default=3.0)
    a = ap.parse_args()
    root = Path(a.root); out = root / "results"; out.mkdir(parents=True, exist_ok=True)
    w1, w2 = root / "walk1", root / "walk2"

    # 1. poses
    p1, p2 = walk_poses(w1, out), walk_poses(w2, out)
    fr1 = pd.read_csv(w1 / "frames.csv")
    if (w1 / "odom.csv").exists():                   # cross-check against walk 1's own odometry
        s = fr1["stamp"].to_numpy()
        od = np.c_[sensor(w1, s, "odom.csv", "x"), sensor(w1, s, "odom.csv", "y")]
        yaw, t, rms = align_2d(p1[["x", "y"]].to_numpy(), od)
        check = {"walk1_vs_robot_odometry_rms_m": round(rms, 3),
                 "walk1_path_m_camera": round(float(np.hypot(*np.diff(p1[["x", "y"]].to_numpy()[::10], axis=0).T).sum()), 1),
                 "walk1_path_m_odometry": round(float(np.hypot(*np.diff(od[::10], axis=0).T).sum()), 1)}
        (out / "pose_check.json").write_text(json.dumps(check, indent=1))
        print(check)

    # 2. one map
    tf_file = out / "walk2_to_walk1.json"
    if tf_file.exists():
        tf = json.loads(tf_file.read_text())
    else:
        tf = relocalise_walk(w1, p1, w2, p2, verbose=True)
        tf_file.write_text(json.dumps(tf, indent=1))
    p2m = apply_transform(p2, tf)

    # 3. joined dataset for the memory
    ds = root / "lab_walks"
    (ds / "frames").mkdir(parents=True, exist_ok=True); (ds / "depth").mkdir(exist_ok=True)
    rows, poses = [], []
    t0 = float(fr1["stamp"].iloc[0])
    for k, (w, p) in enumerate([(w1, p1), (w2, p2m)], 1):
        fr = pd.read_csv(w / "frames.csv").merge(p, on="frame_id")
        for r in fr.iloc[::STEP].itertuples():
            name = f"w{k}_{r.frame_id:06d}"
            for sub, src, ext in (("frames", r.file, "jpg"), ("depth", r.depth_file, "png")):
                if isinstance(src, str):
                    dst = ds / sub / f"{name}.{ext}"
                    if not dst.exists():
                        os.symlink((w / src).resolve(), dst)
            fid = len(rows)
            rows.append({"frame_id": fid, "file": f"frames/{name}.jpg",
                         "depth_file": f"depth/{name}.png" if isinstance(r.depth_file, str) else "",
                         "t": round(float(r.stamp) - t0, 3), "walk": k, "src_frame": r.frame_id,
                         "sharpness": r.sharpness})
            poses.append({"frame_id": fid, "x": r.x, "y": r.y, "heading": r.heading, "pitch": r.pitch})
    pd.DataFrame(rows).to_csv(ds / "frames.csv", index=False)
    pd.DataFrame(poses).to_csv(ds / "poses.csv", index=False)
    cam = json.loads((w1 / "camera.json").read_text())
    (ds / "camera.json").write_text(json.dumps(cam, indent=1))

    bank_dir = root / "bank_lab_walks"
    if (bank_dir / "config.json").exists():
        bank = MemoryBank.load(bank_dir)
    else:
        from objmem.features import make_extractor
        spec = Path(a.extractor)
        cfg = json.loads(spec.read_text())["extractor"] if spec.suffix == ".json" and spec.exists() else json.loads(a.extractor)
        ex = make_extractor(cfg)
        bank = MemoryBank.build(ds, ex, mode="both", local_features=True, verbose=True,
                                cache_dir=a.bank_cache or root / "cache")
        bank.save(bank_dir)

    # 4. objects
    frames = frames_for_map(bank)
    frames = frames.drop(columns=[c for c in ("pitch", "walk") if c in frames.columns])
    frames = frames.merge(pd.DataFrame(poses)[["frame_id", "pitch"]], on="frame_id", how="left")
    frames = frames.merge(pd.DataFrame(rows)[["frame_id", "walk"]], on="frame_id", how="left")
    depth = DepthReader(ds)
    prm = ObjectMapParams(heading_sigma_deg=a.heading_sigma_deg, check_appeared=True, depth_confirms_removal=True)
    graph = SceneGraph.from_trajectory(frames)
    t_walk2 = float(frames.loc[frames["walk"] == 2, "t"].min())
    results = []
    for q in sorted(Path(a.queries).glob("*.jpg")):
        res = query_image(bank, q, QueryParams())
        node = build_object(q.stem, frames, res, cam["hfov_deg"], bank=bank, depth=depth, params=prm)
        graph.add_object(node)
        verified = {f: v.inliers for f, v in res.verification.items() if v.inliers >= prm.min_inliers}
        walks = frames.set_index("frame_id").loc[list(verified), "walk"].value_counts().to_dict() if verified else {}
        results.append({"query": q.stem, "status": node.status, "n_objects": node.n_objects,
                        "ambiguous": node.ambiguous, "verified_frames_walk1": int(walks.get(1, 0)),
                        "verified_frames_walk2": int(walks.get(2, 0)), **_place_cols(node, t_walk2)})
        (out / f"node_{q.stem}.json").write_text(json.dumps(node.to_dict(), indent=1, default=float))
        print(node.summary())
    pd.DataFrame(results).to_csv(out / "objects.csv", index=False)
    graph.save(out / "scene_graph.json")


def _place_cols(node, t_walk2):
    real = sorted([p for p in node.placements if not p.lookalike], key=lambda p: p.first_t)
    cols = {"placements": len(real)}
    for i, p in enumerate(real[:3]):
        seen = ("walk1" if p.first_t < t_walk2 else "walk2") + ("+walk2" if p.first_t < t_walk2 <= p.last_t else "")
        cols.update({f"p{i}_x": round(p.x, 2), f"p{i}_y": round(p.y, 2), f"p{i}_seen": seen,
                     f"p{i}_frames": len(p.detections), f"p{i}_vacated": p.vacated_at is not None,
                     f"p{i}_hit_rate": round(p.hit_rate, 2) if math.isfinite(p.hit_rate) else None,
                     f"p{i}_p_miss": float(f"{p.p_miss:.3g}") if math.isfinite(p.p_miss) else None})
    return cols


if __name__ == "__main__":
    main()
