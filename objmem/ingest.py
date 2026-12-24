"""Import a robot recording in the LeRobot dataset layout (Hugging Face).

Robot datasets on the Hugging Face Hub are usually stored in the LeRobot
layout: per-frame tables in Parquet (timestamp, joint/IMU state, ...) and one
MP4 per camera. Both layouts are read:

  v3.0  data/chunk-XXX/file-XXX.parquet, videos/<camera>/chunk-XXX/file-XXX.mp4,
        meta/episodes/... gives each episode's row range and video time span
  v2.x  data/chunk-XXX/episode_XXXXXX.parquet, videos/chunk-XXX/<camera>/episode_XXXXXX.mp4

`ingest_lerobot` turns one episode (one walk) into this project's dataset
folder: frames/ + frames.csv (+ depth/ if there is a depth stream), camera.json,
and poses.csv when the state vector has odometry/IMU entries. Column and
camera names differ between robots, so everything can be named explicitly;
`describe_lerobot` lists what a dataset contains to choose from.

    python -m objmem.cli ingest-lerobot <dataset dir> <out dir> --episode 0 --fps 4
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .imageio import resize_max_side, sharpness, write_rgb

DEPTH_HINTS = ("depth", "disparity")
RGB_HINTS = ("rgb", "color", "colour", "left", "head", "front", "image", "cam")
YAW_HINTS = ("yaw", "heading", "theta")
QUAT_HINTS = ("quat", "orientation", "imu_q")


def _info(root: Path) -> dict:
    return json.loads((root / "meta" / "info.json").read_text())


def describe_lerobot(root: str | Path) -> dict:
    """Cameras, state vectors (with their element names) and episodes of a dataset."""
    root = Path(root)
    info = _info(root)
    feats = info.get("features", {})
    cams = {k: v for k, v in feats.items() if v.get("dtype") in ("video", "image")}
    vecs = {k: _names(v) for k, v in feats.items() if v.get("dtype", "").startswith("float")}
    return {"version": info.get("codebase_version"), "fps": info.get("fps"), "episodes": info.get("total_episodes"),
            "cameras": {k: v.get("shape") for k, v in cams.items()}, "vectors": vecs}


def _names(feat: dict) -> list[str]:
    n = feat.get("names")
    if isinstance(n, dict):                     # {"motors": [...]} or {"axes": [...]}
        n = next(iter(n.values()), None)
    if isinstance(n, list) and n and isinstance(n[0], str):
        return n
    shape = feat.get("shape") or [1]
    return [f"{i}" for i in range(int(np.prod(shape)))]


def pick_camera(info: dict, depth: bool = False) -> str | None:
    cams = [k for k, v in info.get("features", {}).items() if v.get("dtype") in ("video", "image")]
    is_depth = [any(h in k.lower() for h in DEPTH_HINTS) for k in cams]
    pool = [k for k, d in zip(cams, is_depth) if d == depth]
    if not pool:
        return None
    for h in RGB_HINTS if not depth else DEPTH_HINTS:
        for k in pool:
            if h in k.lower():
                return k
    return pool[0]


def _episode_table(root: Path, info: dict, episode: int) -> tuple[pd.DataFrame, dict]:
    """Rows of one episode, and for each video key the file + time offset of the episode in it."""
    version = str(info.get("codebase_version", "v3.0"))
    feats = info.get("features", {})
    vkeys = [k for k, v in feats.items() if v.get("dtype") == "video"]
    if version.startswith("v2"):
        chunk = episode // int(info.get("chunks_size", 1000))
        data = root / info["data_path"].format(episode_chunk=chunk, episode_index=episode)
        rows = pd.read_parquet(data)
        vids = {k: (root / info["video_path"].format(episode_chunk=chunk, video_key=k, episode_index=episode), 0.0)
                for k in vkeys}
        return rows, vids
    eps = pd.concat([pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").rglob("*.parquet"))])
    ep = eps[eps["episode_index"] == episode].iloc[0]
    data = root / info["data_path"].format(chunk_index=int(ep["data/chunk_index"]), file_index=int(ep["data/file_index"]))
    rows = pd.read_parquet(data)
    rows = rows[rows["episode_index"] == episode]
    vids = {}
    for k in vkeys:
        c, f = int(ep[f"videos/{k}/chunk_index"]), int(ep[f"videos/{k}/file_index"])
        vids[k] = (root / info["video_path"].format(video_key=k, chunk_index=c, file_index=f),
                   float(ep[f"videos/{k}/from_timestamp"]))
    return rows.reset_index(drop=True), vids


def _decode(video: Path, times: np.ndarray, size: tuple[int, int] | None = None, gray16: bool = False):
    """Yield (time, frame) for each requested time (seconds into the video file), in order.
    ffmpeg decodes (AV1/H.264/HEVC); frames are matched by presentation time."""
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "json", str(video)], capture_output=True, text=True, check=True).stdout)["streams"][0]
    w, h = int(probe["width"]), int(probe["height"])
    num, den = (int(x) for x in probe["r_frame_rate"].split("/"))
    vfps = num / den
    t0, t1 = float(times.min()), float(times.max()) + 2 / vfps
    pix = "gray16le" if gray16 else "rgb24"
    bpp = 2 if gray16 else 3
    start = max(t0 - 0.5, 0.0)
    k0 = int(round(start * vfps))
    start = k0 / vfps
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.4f}", "-i", str(video), "-t", f"{t1 - start + 0.5:.3f}",
           "-f", "rawvideo", "-pix_fmt", pix, "-fps_mode", "passthrough", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    want = iter(sorted(times))
    nxt = next(want, None)
    k = k0
    n = w * h * bpp
    try:
        while nxt is not None:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            t = k / vfps
            k += 1
            while nxt is not None and abs(t - nxt) <= 0.5 / vfps:
                arr = np.frombuffer(buf, np.uint16 if gray16 else np.uint8).reshape(h, w, *(() if gray16 else (3,)))
                yield nxt, arr
                nxt = next(want, None)
            while nxt is not None and nxt < t - 0.5 / vfps:   # requested time before the first decoded frame
                nxt = next(want, None)
    finally:
        proc.stdout.close()
        proc.kill()


def _vector(rows: pd.DataFrame, info: dict, hints, key: str | None = None) -> tuple[str, int] | None:
    """Find (feature, element index) of a state element whose name matches one of the hints."""
    feats = info.get("features", {})
    cands = [key] if key else [k for k, v in feats.items() if v.get("dtype", "").startswith("float")]
    for h in hints:                       # most specific hint first
        for k in cands:
            if k not in rows.columns:
                continue
            for i, name in enumerate(_names(feats[k])):
                if name.lower() == h or re.search(rf"(^|[_./ ]){re.escape(h)}($|[_./ ])", name.lower()):
                    return k, i
    return None


def ingest_lerobot(root: str | Path, out_dir: str | Path, episode: int = 0, fps: float = 4.0,
                   camera: str | None = None, depth_camera: str | None = None, hfov_deg: float | None = None,
                   yaw: str | None = None, x: str | None = None, y: str | None = None,
                   depth_scale: float = 0.001, max_side: int = 640, verbose: bool = True) -> Path:
    """One episode -> a dataset folder for MemoryBank.build.

    yaw / x / y: "feature:element" (e.g. "observation.state:imu_yaw"), or
    found automatically from element names containing yaw/heading or x/y.
    Heading from a quaternion element set (qw, qx, qy, qz) is also recognised."""
    root, out = Path(root), Path(out_dir)
    info = _info(root)
    camera = camera or pick_camera(info)
    depth_camera = depth_camera if depth_camera is not None else pick_camera(info, depth=True)
    if camera is None:
        raise ValueError(f"no camera stream found; features: {list(info.get('features', {}))}")
    rows, vids = _episode_table(root, info, episode)
    src_fps = float(info.get("fps", 30))
    ts = rows["timestamp"].to_numpy(float)
    step = max(1, int(round(src_fps / fps)))
    sel = rows.iloc[::step].reset_index(drop=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    def stream(key, gray16=False):
        """(time, frame) for the selected rows, from an MP4 or from images stored in the table."""
        if key in vids:
            v, off = vids[key]
            for t, im in _decode(v, sel["timestamp"].to_numpy(float) + off, gray16=gray16):
                yield t - off, im
            return
        flag = cv2.IMREAD_UNCHANGED if gray16 else cv2.IMREAD_COLOR
        for t, cell in zip(sel["timestamp"].to_numpy(float), sel[key]):
            b = cell.get("bytes") if isinstance(cell, dict) else cell
            if b is None and isinstance(cell, dict) and cell.get("path"):
                b = (root / cell["path"]).read_bytes()
            im = cv2.imdecode(np.frombuffer(b, np.uint8), flag)
            yield t, (im if gray16 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB))

    recs, shape = [], None
    for i, (t, img) in enumerate(stream(camera)):
        img = resize_max_side(img, max_side)
        shape = img.shape
        rel = f"frames/{i:06d}.jpg"
        write_rgb(out / rel, img)
        recs.append({"frame_id": i, "file": rel, "t": round(t - ts[0], 4), "sharpness": round(sharpness(img), 1),
                     "src_index": int(sel.loc[i, "index"]) if "index" in sel else i})
    frames = pd.DataFrame(recs)

    if depth_camera:
        (out / "depth").mkdir(exist_ok=True)
        files = []
        for i, (_, d) in enumerate(stream(depth_camera, gray16=True)):
            if i >= len(frames):
                break
            d = cv2.resize(d, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) if d.shape[:2] != shape[:2] else d
            rel = f"depth/{i:06d}.png"
            cv2.imwrite(str(out / rel), d)
            files.append(rel)
        frames["depth_file"] = files + [None] * (len(frames) - len(files))
    frames.to_csv(out / "frames.csv", index=False)

    cam = {"width": int(shape[1]), "height": int(shape[0]), "source": str(root), "episode": episode,
           "camera": camera, "depth_camera": depth_camera, "depth_scale": depth_scale}
    if hfov_deg:
        cam["hfov_deg"] = hfov_deg
    (out / "camera.json").write_text(json.dumps(cam, indent=1))

    def resolve(spec, hints):
        if spec:
            k, e = spec.split(":", 1)
            names = _names(info["features"][k])
            return k, names.index(e) if e in names else int(e)
        return _vector(rows, info, hints)

    sel = sel.iloc[:len(frames)]
    poses = pd.DataFrame({"frame_id": frames["frame_id"]})
    yk = resolve(yaw, YAW_HINTS)
    if yk:
        poses["heading"] = np.unwrap(np.stack(sel[yk[0]].to_numpy())[:, yk[1]].astype(float))
    else:
        q = [_vector(rows, info, (h,)) for h in ("qw", "qx", "qy", "qz")]
        if all(q):
            Q = np.stack([np.stack(sel[k].to_numpy())[:, i] for k, i in q], 1).astype(float)
            w_, x_, y_, z_ = Q.T
            poses["heading"] = np.unwrap(np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ ** 2 + z_ ** 2)))
    xk, yk2 = (resolve(x, ("odom_x", "base_x", "pos_x", "position_x", "x")),
               resolve(y, ("odom_y", "base_y", "pos_y", "position_y", "y")))
    if xk and yk2:
        poses["x"] = np.stack(sel[xk[0]].to_numpy())[:, xk[1]].astype(float)
        poses["y"] = np.stack(sel[yk2[0]].to_numpy())[:, yk2[1]].astype(float)
    if len(poses.columns) > 1:
        poses.round(5).to_csv(out / "poses_robot.csv", index=False)
    if verbose:
        print(f"{len(frames)} frames from episode {episode} ({camera}{', depth ' + depth_camera if depth_camera else ''})"
              f" -> {out}; robot poses: {[c for c in poses.columns if c != 'frame_id'] or 'none'}")
    return out


# ------------------------------------------------------------------ several walks -> one map

def _rigid_fit(src: np.ndarray, dst: np.ndarray, yaw: float) -> np.ndarray:
    """Translation for a known rotation (least squares): dst ~ R(yaw) src + t."""
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return (dst - src @ R.T).mean(0)


def estimate_alignment(walk_a: Path, walk_b: Path, poses_a: pd.DataFrame, poses_b: pd.DataFrame,
                       extractor=None, max_pairs: int = 60, min_inliers: int = 25, verbose: bool = True) -> dict:
    """Pose of walk B's odometry frame in walk A's frame, from places both walks saw.

    Every 4th frame of B is matched to its most similar frame of A (global
    descriptor), confirmed with RootSIFT + homography (>= `min_inliers`). For
    confirmed pairs the two robots were at nearly the same spot looking the same
    way, so heading differences give the rotation (circular median) and
    position differences the translation (median after rotating). A RANSAC-
    style check keeps pairs that agree within 1 m / 15 degrees."""
    from .features import make_extractor
    from .imageio import read_rgb
    from .verify import LocalFeatures, VerifyParams, verify_pair
    ex = extractor or make_extractor({"name": "classical"})
    fa, fb = pd.read_csv(walk_a / "frames.csv"), pd.read_csv(walk_b / "frames.csv")
    fb = fb.iloc[::4]
    A = ex.embed([read_rgb(walk_a / f) for f in fa["file"]])
    B = ex.embed([read_rgb(walk_b / f) for f in fb["file"]])
    A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True)
    mu = A.mean(0)
    A, B = A - mu, B - mu
    sims = B @ A.T
    lf = LocalFeatures()
    vp = VerifyParams()
    pa = poses_a.set_index("frame_id"); pb = poses_b.set_index("frame_id")
    pairs = []
    for i in np.argsort(-sims.max(1))[:max_pairs * 2]:
        fid_b = int(fb.iloc[i]["frame_id"])
        best = None
        for j in np.argsort(-sims[i])[:3]:
            fid_a = int(fa.iloc[j]["frame_id"])
            ib, ia = read_rgb(walk_b / fb.iloc[i]["file"]), read_rgb(walk_a / fa.iloc[j]["file"])
            qb, qa = lf(ib), lf(ia)
            v = verify_pair(qb[0], qb[1], qa[0], qa[1], ia.shape[:2], vp)
            if v.inliers >= min_inliers and (best is None or v.inliers > best[1]):
                best = (fid_a, v.inliers)
        if best is not None:
            pairs.append((fid_b, best[0], best[1]))
        if len(pairs) >= max_pairs:
            break
    if len(pairs) < 3:
        raise ValueError(f"only {len(pairs)} places matched between the walks; give the alignment by hand")
    P = np.array([[pb.loc[b, "x"], pb.loc[b, "y"], pb.loc[b, "heading"], pa.loc[a, "x"], pa.loc[a, "y"],
                   pa.loc[a, "heading"], w] for b, a, w in pairs], float)
    dyaw = np.angle(np.exp(1j * (P[:, 5] - P[:, 2])))
    best_inl, best_model = None, None
    for k in range(len(P)):                          # each pair proposes a model; keep the most agreed one
        yaw = dyaw[k]
        t = _rigid_fit(P[k:k + 1, :2], P[k:k + 1, 3:5], yaw)
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        res = np.linalg.norm(P[:, :2] @ R.T + t - P[:, 3:5], axis=1)
        ok = (res < 1.0) & (np.degrees(np.abs(np.angle(np.exp(1j * (dyaw - yaw))))) < 15)
        if best_inl is None or ok.sum() > best_inl.sum():
            best_inl, best_model = ok, (yaw, t)
    ok = best_inl
    yaw = float(np.angle(np.exp(1j * dyaw[ok]).mean()))
    t = _rigid_fit(P[ok, :2], P[ok, 3:5], yaw)
    out = {"x": float(t[0]), "y": float(t[1]), "yaw": yaw, "pairs": int(len(P)), "agreeing_pairs": int(ok.sum())}
    if verbose:
        print(f"walk alignment: shift ({t[0]:.2f}, {t[1]:.2f}) m, rotation {math.degrees(yaw):.1f} deg "
              f"from {ok.sum()}/{len(P)} matched places")
    return out


def merge_walks(walks: list[str | Path], out_dir: str | Path, align: str | list = "auto", gap_s: float = 10.0,
                extractor=None, verbose: bool = True) -> Path:
    """Join several recorded walks into one dataset (one time axis, one map frame).

    Each walk folder needs frames.csv and poses_robot.csv (x, y, heading from
    the robot's odometry/IMU). Walk k is placed after walk k-1 with `gap_s`
    seconds between them, and its poses are moved into walk 1's frame:
    align="auto" estimates the move from places both walks saw; "none" keeps
    the odometry as it is (the robot started from the same spot); or give one
    "x,y,yaw_deg" per extra walk."""
    import shutil
    walks = [Path(w) for w in walks]
    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows, poses, t_off, fid = [], [], 0.0, 0
    has_depth = all("depth_file" in pd.read_csv(w / "frames.csv").columns for w in walks)
    if has_depth:
        (out / "depth").mkdir(exist_ok=True)
    base_poses = pd.read_csv(walks[0] / "poses_robot.csv")
    transforms = [{"x": 0.0, "y": 0.0, "yaw": 0.0}]
    for k, w in enumerate(walks):
        fr = pd.read_csv(w / "frames.csv")
        ps = pd.read_csv(w / "poses_robot.csv")
        if k > 0:
            if align == "auto":
                tf = estimate_alignment(walks[0], w, base_poses, ps, extractor, verbose=verbose)
            elif align == "none":
                tf = {"x": 0.0, "y": 0.0, "yaw": 0.0}
            else:
                x_, y_, a_ = (float(v) for v in align[k - 1].split(","))
                tf = {"x": x_, "y": y_, "yaw": math.radians(a_)}
            transforms.append(tf)
            c, s_ = math.cos(tf["yaw"]), math.sin(tf["yaw"])
            ps = ps.assign(x=c * ps["x"] - s_ * ps["y"] + tf["x"], y=s_ * ps["x"] + c * ps["y"] + tf["y"],
                           heading=ps["heading"] + tf["yaw"])
        for r in fr.itertuples():
            rel = f"frames/{fid:06d}.jpg"
            shutil.copyfile(w / r.file, out / rel)
            rec = {"frame_id": fid, "file": rel, "t": round(r.t + t_off, 4), "sharpness": r.sharpness, "walk": k + 1}
            if has_depth:
                d = f"depth/{fid:06d}.png"
                shutil.copyfile(w / r.depth_file, out / d)
                rec["depth_file"] = d
            rows.append(rec)
            p = ps[ps["frame_id"] == r.frame_id].iloc[0]
            poses.append({"frame_id": fid, "x": p["x"], "y": p["y"], "heading": p["heading"]})
            fid += 1
        t_off = rows[-1]["t"] + gap_s
    pd.DataFrame(rows).to_csv(out / "frames.csv", index=False)
    pd.DataFrame(poses).round(5).to_csv(out / "poses.csv", index=False)
    shutil.copyfile(walks[0] / "camera.json", out / "camera.json")
    (out / "walks.json").write_text(json.dumps({"walks": [str(w) for w in walks], "transforms": transforms,
                                                "gap_s": gap_s}, indent=1))
    if verbose:
        print(f"{len(rows)} frames from {len(walks)} walks -> {out}")
    return out
