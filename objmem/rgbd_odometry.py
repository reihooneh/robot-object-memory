"""Camera path from colour + depth (RGB-D visual odometry).

Some recordings have no usable odometry position (walk 2 of the K1 lab walks:
in the robot's custom walking mode its position stays frozen). With a depth
camera the motion between two pictures can be measured directly:

1. Keypoints (SIFT) in picture A, with their depth -> 3D points in A's camera.
2. The same keypoints found in picture B (ratio test).
3. Perspective-n-Point with RANSAC: the camera motion that best maps A's
   3D points onto B's pixels (cv2.solvePnPRansac, then Levenberg-Marquardt on
   the inliers).

Motions are chained against KEYFRAMES rather than every frame: a picture is
compared with the last keyframe, and becomes the new keyframe once the camera
has moved or turned enough, or the match gets weak. That keeps drift down.

The chained path lives in the first camera's 3D frame. To get a floor plan the
floor itself is found in the depth images (RANSAC plane fit on points below the
horizon), which gives the "up" direction; the path and the camera's viewing
direction are then projected onto the floor: x, y (metres), heading (rad,
anticlockwise) and pitch (rad, positive = looking down).

Where a pair cannot be matched (blur, a blank wall), the last motion is reused
for that step and the frame is flagged (`vo_ok = 0`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


@dataclass
class VOParams:
    n_features: int = 1500
    ratio: float = 0.8
    min_depth_m: float = 0.25
    max_depth_m: float = 6.0
    reproj_px: float = 2.0
    min_inliers: int = 25
    key_trans_m: float = 0.25        # new keyframe after this much movement ...
    key_rot_deg: float = 10.0        # ... or this much turning ...
    key_min_inliers: int = 80        # ... or when the match to the keyframe weakens below this


def intrinsics(cam: dict) -> np.ndarray:
    if "fx" in cam:
        return np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]], float)
    f = (cam["width"] / 2) / math.tan(math.radians(cam["hfov_deg"]) / 2)
    return np.array([[f, 0, cam["width"] / 2], [0, f, cam["height"] / 2], [0, 0, 1]], float)


class _Features:
    def __init__(self, p: VOParams):
        self.sift = cv2.SIFT_create(nfeatures=p.n_features, contrastThreshold=0.02)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __call__(self, bgr):
        g = self.clahe.apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        kp, d = self.sift.detectAndCompute(g, None)
        if d is None:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        d = d / (d.sum(1, keepdims=True) + 1e-7)
        return np.array([k.pt for k in kp], np.float32), np.sqrt(d).astype(np.float32)


_bf = cv2.BFMatcher(cv2.NORM_L2)


def relative_pose(kp_a, d_a, depth_a, kp_b, d_b, K, p: VOParams):
    """Pose of camera B in camera A's frame (4x4), and the number of inliers."""
    if len(kp_a) < 8 or len(kp_b) < 8:
        return None, 0
    knn = _bf.knnMatch(d_a, d_b, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < p.ratio * m[1].distance]
    if len(good) < p.min_inliers:
        return None, 0
    ia = np.array([m.queryIdx for m in good]); ib = np.array([m.trainIdx for m in good])
    pa = kp_a[ia]
    h, w = depth_a.shape
    xi = np.clip(np.round(pa[:, 0]).astype(int), 0, w - 1); yi = np.clip(np.round(pa[:, 1]).astype(int), 0, h - 1)
    z = depth_a[yi, xi]
    ok = (z > p.min_depth_m) & (z < p.max_depth_m)
    if ok.sum() < p.min_inliers:
        return None, 0
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    X = np.stack([(pa[ok, 0] - cx) * z[ok] / fx, (pa[ok, 1] - cy) * z[ok] / fy, z[ok]], 1).astype(np.float64)
    uv = kp_b[ib[ok]].astype(np.float64)
    succ, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=300, reprojectionError=p.reproj_px,
                                               confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not succ or inl is None or len(inl) < p.min_inliers:
        return None, 0 if inl is None else len(inl)
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    T_ba = np.eye(4); T_ba[:3, :3] = R; T_ba[:3, 3] = tvec.ravel()      # maps A-frame points into B's frame
    return np.linalg.inv(T_ba), len(inl)                                 # pose of B in A


def floor_normal(depth: np.ndarray, K: np.ndarray, rng: np.random.Generator, step: int = 6):
    """Unit normal of the dominant floor plane, in camera coordinates (pointing up, towards the camera)."""
    h, w = depth.shape
    ys, xs = np.mgrid[int(h * 0.55):h:step, 0:w:step]
    z = depth[ys, xs]
    ok = (z > 0.3) & (z < 4.0)
    if ok.sum() < 150:
        return None
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.stack([(xs[ok] - cx) * z[ok] / fx, (ys[ok] - cy) * z[ok] / fy, z[ok]], 1)
    best, best_n = None, 0
    for _ in range(150):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        dist = np.abs((P - s[0]) @ n)
        cnt = int((dist < 0.02).sum())
        if cnt > best_n:
            best, best_n = (n, s[0]), cnt
    if best is None or best_n < 0.2 * len(P):
        return None
    n, p0 = best
    inl = P[np.abs((P - p0) @ n) < 0.02]
    c = inl.mean(0)
    _, _, vt = np.linalg.svd(inl - c)
    n = vt[2]
    if n @ (-c) < 0:                 # point from the floor towards the camera
        n = -n
    if n[1] > -0.3:                  # camera y points down: the floor's up-normal must have a clear -y part
        return None
    return n


def run_vo(dataset_dir: str | Path, params: VOParams | None = None, verbose: bool = True,
           heading_prior: np.ndarray | None = None) -> pd.DataFrame:
    """Estimate x, y, heading, pitch for every frame of a dataset with frames.csv (file, depth_file).

    heading_prior: optional camera heading per frame from the robot's own sensors (IMU yaw plus
    the head's yaw joint; any constant offset is fine). When given, the camera supplies only how
    far the robot moved in each step (in the camera's own floor frame) and the prior supplies the
    direction, so a badly matched step can no longer bend the rest of the path."""
    p = params or VOParams()
    d = Path(dataset_dir)
    fr = pd.read_csv(d / "frames.csv")
    cam = json.loads((d / "camera.json").read_text())
    K = intrinsics(cam)
    scale = float(cam.get("depth_scale", 0.001))
    feat = _Features(p)
    rng = np.random.default_rng(0)

    def load(i):
        r = fr.iloc[i]
        bgr = cv2.imread(str(d / r["file"]))
        dep = cv2.imread(str(d / r["depth_file"]), cv2.IMREAD_UNCHANGED) if isinstance(r["depth_file"], str) else None
        dep = None if dep is None else dep.astype(np.float32) * scale
        return bgr, dep

    poses = [np.eye(4)]
    oks, inls = [1], [0]
    normals = []
    bgr, dep = load(0)
    key_kp, key_d = feat(bgr); key_dep = dep; key_T = np.eye(4); key_i = 0
    prev = (key_kp, key_d, dep)
    last_rel = np.eye(4)
    if dep is not None:
        n = floor_normal(dep, K, rng)
        if n is not None:
            normals.append(n)
    for i in range(1, len(fr)):
        bgr, dep = load(i)
        kp, des = feat(bgr)
        T_kc, n_inl = (relative_pose(key_kp, key_d, key_dep, kp, des, K, p) if key_dep is not None else (None, 0))
        if T_kc is None and key_i != i - 1 and prev[2] is not None:   # second chance: the previous picture
            T_pc, n_inl = relative_pose(prev[0], prev[1], prev[2], kp, des, K, p)
            if T_pc is not None:
                T_kc = np.linalg.inv(key_T) @ poses[-1] @ T_pc
        if T_kc is None:                       # fall back: repeat the last frame-to-frame motion
            T = poses[-1] @ last_rel
            oks.append(0)
        else:
            T = key_T @ T_kc
            oks.append(1)
            last_rel = np.linalg.inv(poses[-1]) @ T
        poses.append(T)
        inls.append(n_inl)
        if dep is not None and i % 3 == 0:
            n = floor_normal(dep, K, rng)
            if n is not None:
                normals.append(T[:3, :3] @ n)  # into the first camera's frame
        # keyframe update
        rel = np.linalg.inv(key_T) @ T
        ang = math.degrees(math.acos(np.clip((np.trace(rel[:3, :3]) - 1) / 2, -1, 1)))
        if T_kc is None or np.linalg.norm(rel[:3, 3]) > p.key_trans_m or ang > p.key_rot_deg or n_inl < p.key_min_inliers:
            key_kp, key_d, key_dep, key_T, key_i = kp, des, dep, T, i
        prev = (kp, des, dep)
        if verbose and i % 200 == 0:
            print(f"  VO {i}/{len(fr)}  ok {np.mean(oks):.2f}")
    if not normals:                            # no floor seen: assume the first camera was level
        if verbose:
            print("  no floor plane found; assuming the first picture was taken with a level camera")
        normals = [np.array([0.0, -1.0, 0.0])]
    N = np.array(normals)
    up = np.median(N, 0); up /= np.linalg.norm(up)
    for _ in range(3):                         # robust mean: drop normals far from the median
        keep = N @ up > math.cos(math.radians(8))
        up = N[keep].mean(0); up /= np.linalg.norm(up)
    # floor frame: x = first camera's forward projected on the floor, y = up x x (anticlockwise)
    f0 = np.array([0, 0, 1.0]); xa = f0 - (f0 @ up) * up; xa /= np.linalg.norm(xa)
    ya = np.cross(up, xa)
    rows = []
    for i, T in enumerate(poses):
        c = T[:3, 3]
        fwd = T[:3, :3] @ np.array([0, 0, 1.0])
        rows.append({"frame_id": int(fr.iloc[i]["frame_id"]), "x": float(c @ xa), "y": float(c @ ya),
                     "height": float(c @ up), "heading": math.atan2(fwd @ ya, fwd @ xa),
                     "pitch": -math.asin(np.clip(fwd @ up, -1, 1)), "vo_ok": oks[i], "vo_inliers": inls[i]})
    out = pd.DataFrame(rows)
    out["heading"] = np.unwrap(out["heading"].to_numpy())
    if heading_prior is not None:
        out = _fuse_heading(out, poses, xa, ya, up, np.unwrap(np.asarray(heading_prior, float)))
    if verbose:
        print(f"VO: {len(out)} frames, matched {np.mean(oks):.1%}, path {np.hypot(*np.diff(out[['x', 'y']].to_numpy(), axis=0).T).sum():.1f} m, "
              f"{len(normals)} floor fits, camera height above floor {np.median(-out['height'] + 0):.2f} (relative)")
    return out


def _fuse_heading(out: pd.DataFrame, poses, xa, ya, up, prior: np.ndarray) -> pd.DataFrame:
    """Re-integrate the path with the prior heading: each step's floor displacement is taken in
    the previous camera's own floor frame (forward, left) and rotated by the prior heading."""
    prior = prior - prior[0] + out["heading"].iloc[0]          # same starting direction as the camera path
    xy = np.zeros((len(poses), 2))
    for i in range(1, len(poses)):
        T0, T1 = poses[i - 1], poses[i]
        d = T1[:3, 3] - T0[:3, 3]
        f0 = T0[:3, :3] @ np.array([0, 0, 1.0])
        f0 = f0 - (f0 @ up) * up; f0 /= np.linalg.norm(f0)
        l0 = np.cross(up, f0)
        fwd, left = float(d @ f0), float(d @ l0)               # motion in the previous camera's floor frame
        h = prior[i - 1]
        xy[i] = xy[i - 1] + fwd * np.array([math.cos(h), math.sin(h)]) + left * np.array([-math.sin(h), math.cos(h)])
    out = out.copy()
    out["x"], out["y"], out["heading"] = xy[:, 0], xy[:, 1], prior
    return out


def align_2d(src_xy: np.ndarray, dst_xy: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Rigid 2D fit dst ~ R(yaw) src + t (no scale). Returns yaw, t, RMS error."""
    ms, md = src_xy.mean(0), dst_xy.mean(0)
    H = (src_xy - ms).T @ (dst_xy - md)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1] *= -1; R = Vt.T @ U.T
    t = md - R @ ms
    rms = float(np.sqrt((((src_xy @ R.T + t) - dst_xy) ** 2).sum(1).mean()))
    return math.atan2(R[1, 0], R[0, 0]), t, rms


# ------------------------------------------------------------------ joining two walks

def _floor_offset(T_ab: np.ndarray, pose_a: dict) -> tuple[float, float, float]:
    """Floor-plan pose of camera B, given B's 3D pose in camera A (4x4) and A's floor pose
    (x, y, heading, pitch). Camera axes: x right, y down, z forward."""
    p = float(pose_a.get("pitch", 0.0) or 0.0)
    h = float(pose_a["heading"])
    def level(v):                                   # camera-A vector -> (forward, left) on the floor
        fwd = v[2] * math.cos(p) - v[1] * math.sin(p)
        return fwd, -v[0]
    f, l = level(T_ab[:3, 3])
    X = pose_a["x"] + f * math.cos(h) - l * math.sin(h)
    Y = pose_a["y"] + f * math.sin(h) + l * math.cos(h)
    ff, fl = level(T_ab[:3, :3] @ np.array([0, 0, 1.0]))
    return X, Y, h + math.atan2(fl, ff)


def relocalise_walk(walk_a: str | Path, poses_a: pd.DataFrame, walk_b: str | Path, poses_b: pd.DataFrame,
                    step_b: int = 4, top_k: int = 3, max_pairs: int = 80, min_inliers: int = 40,
                    params: VOParams | None = None, verbose: bool = True) -> dict:
    """Rigid floor-plan transform (x, y, yaw) that puts walk B's poses into walk A's map.

    Places both walks saw are found with a global descriptor; for each candidate pair the
    exact 3D pose of B's camera in A's camera comes from A's depth + PnP (as in the odometry).
    Every confirmed pair then gives one estimate of the transform; the answer is the
    consensus (RANSAC: within 0.3 m and 5 degrees), refined by averaging the agreeing pairs."""
    from .features import make_extractor
    p = params or VOParams()
    wa, wb = Path(walk_a), Path(walk_b)
    fa, fb = pd.read_csv(wa / "frames.csv"), pd.read_csv(wb / "frames.csv")
    fa = fa[fa["frame_id"].isin(poses_a["frame_id"])].iloc[::2]
    fb = fb[fb["frame_id"].isin(poses_b["frame_id"])].iloc[::step_b]
    cam = json.loads((wa / "camera.json").read_text())
    K = intrinsics(cam); scale = float(cam.get("depth_scale", 0.001))
    ex = make_extractor({"name": "classical"})
    rd = lambda d, f: cv2.cvtColor(cv2.imread(str(d / f)), cv2.COLOR_BGR2RGB)  # noqa: E731
    A = ex.embed([rd(wa, f) for f in fa["file"]]); B = ex.embed([rd(wb, f) for f in fb["file"]])
    A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True)
    mu = A.mean(0); S = (B - mu) @ (A - mu).T
    feat = _Features(p)
    PA, PB = poses_a.set_index("frame_id"), poses_b.set_index("frame_id")
    samples = []
    order = np.argsort(-S.max(1))
    for i in order:
        rb = fb.iloc[i]
        kb, db = feat(cv2.imread(str(wb / rb["file"])))
        best = None
        for j in np.argsort(-S[i])[:top_k]:
            ra = fa.iloc[j]
            if not isinstance(ra["depth_file"], str):
                continue
            ka, da = feat(cv2.imread(str(wa / ra["file"])))
            dep = cv2.imread(str(wa / ra["depth_file"]), cv2.IMREAD_UNCHANGED).astype(np.float32) * scale
            T, n = relative_pose(ka, da, dep, kb, db, K, p)
            if T is not None and n >= min_inliers and (best is None or n > best[1]):
                best = (T, n, int(ra["frame_id"]))
        if best is None:
            continue
        T, n, fid_a = best
        X, Y, H = _floor_offset(T, PA.loc[fid_a].to_dict())
        pb = PB.loc[int(rb["frame_id"])]
        yaw = math.atan2(math.sin(H - pb["heading"]), math.cos(H - pb["heading"]))
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        t = np.array([X, Y]) - R @ np.array([pb["x"], pb["y"]])
        samples.append((yaw, t[0], t[1], n, int(rb["frame_id"]), fid_a))
        if len(samples) >= max_pairs:
            break
    if len(samples) < 3:
        raise ValueError(f"only {len(samples)} shared places confirmed; cannot join the walks")
    Sm = np.array(samples, float)
    best_ok = None
    for k in range(len(Sm)):
        dy = np.degrees(np.abs(np.angle(np.exp(1j * (Sm[:, 0] - Sm[k, 0])))))
        ok = (dy < 5) & (np.hypot(Sm[:, 1] - Sm[k, 1], Sm[:, 2] - Sm[k, 2]) < 0.3)
        if best_ok is None or ok.sum() > best_ok.sum():
            best_ok = ok
    G = Sm[best_ok]
    w = G[:, 3]
    yaw = float(np.angle((w * np.exp(1j * G[:, 0])).sum()))
    out = {"x": float(np.average(G[:, 1], weights=w)), "y": float(np.average(G[:, 2], weights=w)), "yaw": yaw,
           "pairs": int(len(Sm)), "agreeing_pairs": int(best_ok.sum()),
           "spread_m": float(np.sqrt(np.average((G[:, 1] - np.average(G[:, 1], weights=w)) ** 2 +
                                                (G[:, 2] - np.average(G[:, 2], weights=w)) ** 2, weights=w))),
           "spread_deg": float(np.degrees(np.sqrt(np.average(np.angle(np.exp(1j * (G[:, 0] - yaw))) ** 2, weights=w))))}
    if verbose:
        print(f"walks joined from {out['agreeing_pairs']}/{out['pairs']} shared places: shift ({out['x']:.2f}, "
              f"{out['y']:.2f}) m, rotation {math.degrees(yaw):.1f} deg; agreement {out['spread_m']:.2f} m / "
              f"{out['spread_deg']:.1f} deg")
    return out


def apply_transform(poses: pd.DataFrame, tf: dict) -> pd.DataFrame:
    c, s = math.cos(tf["yaw"]), math.sin(tf["yaw"])
    return poses.assign(x=c * poses["x"] - s * poses["y"] + tf["x"], y=s * poses["x"] + c * poses["y"] + tf["y"],
                        heading=poses["heading"] + tf["yaw"])
