"""Give every frame a 2D floor-plan position (x, y in metres).

Three ways, from simplest to most accurate:

1. Keyframes: you mark where the camera was for a handful of frames on the
   floor plan (keyframes.csv) and positions in between are interpolated
   linearly in time. Good enough if you walk at a steady pace along straight
   segments; put a keyframe at every corner.
2. Robot odometry: if the robot logs its pose, just write poses.csv yourself
   with columns frame_id, x, y (and optionally heading in radians).
3. COLMAP: run structure-from-motion on the frames, then align the
   reconstructed camera path to the floor plan with >= 3 control points.

poses.csv columns: frame_id, x, y, heading
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# 1. Keyframe interpolation
# --------------------------------------------------------------------------

def interpolate_keyframes(frames: pd.DataFrame, keyframes: pd.DataFrame) -> pd.DataFrame:
    """Linear interpolation of x, y over time between keyframes.

    `keyframes` needs x, y and either frame_id or t. Frames before the first /
    after the last keyframe are held at the end positions (no extrapolation).
    Heading is the direction of travel.
    """
    kf = keyframes.copy()
    if "t" not in kf.columns:
        if "frame_id" not in kf.columns:
            raise ValueError("keyframes need a 'frame_id' or 't' column")
        kf = kf.merge(frames[["frame_id", "t"]], on="frame_id", how="left")
        if kf["t"].isna().any():
            bad = kf.loc[kf["t"].isna(), "frame_id"].tolist()
            raise ValueError(f"keyframe frame_ids not in frames.csv: {bad}")
    kf = kf.sort_values("t")
    if len(kf) < 2:
        raise ValueError("need at least 2 keyframes")
    if kf["t"].duplicated().any():
        raise ValueError("two keyframes have the same time")

    t = frames["t"].to_numpy(float)
    x = np.interp(t, kf["t"], kf["x"])
    y = np.interp(t, kf["t"], kf["y"])
    out = pd.DataFrame({"frame_id": frames["frame_id"].to_numpy(), "x": x, "y": y})
    out["heading"] = travel_heading(out["x"].to_numpy(), out["y"].to_numpy())
    return out


def travel_heading(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Direction of motion (radians, 0 = +x, counter-clockwise), carried
    forward/backward through stationary stretches."""
    dx, dy = np.gradient(x), np.gradient(y)
    moving = np.hypot(dx, dy) > 1e-9
    h = np.full(len(x), np.nan)
    h[moving] = np.arctan2(dy[moving], dx[moving])
    return pd.Series(h).ffill().bfill().fillna(0.0).to_numpy()


# --------------------------------------------------------------------------
# 3. COLMAP import + alignment to the floor plan
# --------------------------------------------------------------------------

def quat_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], float)
    qw, qx, qy, qz = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def read_colmap_images_txt(path: str | Path) -> pd.DataFrame:
    """Parse COLMAP's text-format images.txt.

    COLMAP stores the world-to-camera transform (R, t); the camera centre in the
    world is C = -R^T t and the viewing direction is R^T [0, 0, 1].
    Returns columns: name, cx, cy, cz, vx, vy, vz.
    """
    lines = [ln.strip() for ln in Path(path).read_text().splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    rows = []
    # Each image uses two lines; the second (2D points) may be empty, which we
    # dropped above, so detect header lines by their field count instead.
    for ln in lines:
        parts = ln.split()
        if len(parts) != 10:
            continue
        try:
            int(parts[0]); int(parts[8])
            qw, qx, qy, qz, tx, ty, tz = map(float, parts[1:8])
        except ValueError:
            continue
        R = quat_to_rotmat(qw, qx, qy, qz)
        C = -R.T @ np.array([tx, ty, tz])
        v = R.T @ np.array([0.0, 0.0, 1.0])
        rows.append({"name": parts[9], "cx": C[0], "cy": C[1], "cz": C[2],
                     "vx": v[0], "vy": v[1], "vz": v[2]})
    if not rows:
        raise ValueError(f"No images parsed from {path}")
    return pd.DataFrame(rows)


def floor_projection(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D camera centres onto their best-fit plane (the camera moves at
    roughly constant height, so the centres lie close to a plane parallel to the
    floor). Returns (2D coordinates, plane origin, 2x3 basis)."""
    mu = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - mu, full_matrices=False)
    basis = vt[:2]
    return (points - mu) @ basis.T, mu, basis


@dataclass
class Similarity2D:
    """dst = scale * R @ src + t  (R may include a reflection)."""
    scale: float
    R: np.ndarray
    t: np.ndarray
    rmse: float

    def apply(self, pts: np.ndarray) -> np.ndarray:
        return self.scale * pts @ self.R.T + self.t


def fit_similarity_2d(src: np.ndarray, dst: np.ndarray, allow_reflection: bool = True) -> Similarity2D:
    """Least-squares similarity transform (Umeyama, 1991).

    With allow_reflection=True both the proper and the mirrored solution are
    tried and the one with lower error is returned. This is needed because the
    floor projection of a COLMAP model has an arbitrary handedness.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.shape[0] < 2:
        raise ValueError("need >= 2 matching 2D points")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s_c, d_c = src - mu_s, dst - mu_d
    var_s = (s_c ** 2).sum() / len(src)
    cov = d_c.T @ s_c / len(src)
    U, D, Vt = np.linalg.svd(cov)

    # d makes R = U S Vt a proper rotation (det +1); -d gives a reflection.
    d = 1.0 if np.linalg.det(U) * np.linalg.det(Vt) > 0 else -1.0
    signs = [d, -d] if allow_reflection else [d]

    best = None
    for sgn in signs:
        S = np.diag([1.0, sgn])
        R = U @ S @ Vt
        scale = np.trace(np.diag(D) @ S) / var_s
        if scale <= 0:
            continue
        t = mu_d - scale * R @ mu_s
        pred = scale * src @ R.T + t
        rmse = float(np.sqrt(((pred - dst) ** 2).sum(1).mean()))
        if best is None or rmse < best.rmse:
            best = Similarity2D(float(scale), R, t, rmse)
    if best is None:
        raise ValueError("could not fit a similarity transform")
    return best


def colmap_to_poses(
    frames: pd.DataFrame,
    colmap_images: pd.DataFrame,
    control_points: pd.DataFrame,
) -> tuple[pd.DataFrame, Similarity2D]:
    """Convert a COLMAP reconstruction to floor-plan poses.

    control_points: columns frame_id, x, y (floor-plan metres) for >= 3 frames
    that COLMAP registered, spread around the route (not all on one line).
    Frames COLMAP failed to register are interpolated in time.
    """
    names = frames["file"].map(lambda f: Path(f).name)
    cm = colmap_images.assign(name=colmap_images["name"].map(lambda f: Path(f).name))
    merged = frames.assign(name=names).merge(cm, on="name", how="left")
    reg = merged["cx"].notna().to_numpy()
    if reg.sum() < 3:
        raise ValueError("fewer than 3 frames registered by COLMAP")

    xyz = merged.loc[reg, ["cx", "cy", "cz"]].to_numpy()
    uv, mu, basis = floor_projection(xyz)
    view_uv = merged.loc[reg, ["vx", "vy", "vz"]].to_numpy() @ basis.T

    cp = control_points.merge(merged[["frame_id"]].assign(row=np.arange(len(merged))), on="frame_id")
    reg_rows = np.flatnonzero(reg)
    pos_in_reg = {r: i for i, r in enumerate(reg_rows)}
    cp = cp[cp["row"].isin(pos_in_reg)]
    if len(cp) < 3:
        raise ValueError("need >= 3 control points on COLMAP-registered frames")
    src = uv[[pos_in_reg[r] for r in cp["row"]]]
    tf = fit_similarity_2d(src, cp[["x", "y"]].to_numpy())

    xy = np.full((len(merged), 2), np.nan)
    xy[reg] = tf.apply(uv)
    heading = np.full(len(merged), np.nan)
    hv = view_uv @ tf.R.T
    heading[reg] = np.arctan2(hv[:, 1], hv[:, 0])

    t = merged["t"].to_numpy(float)
    for k in range(2):
        xy[~reg, k] = np.interp(t[~reg], t[reg], xy[reg, k])
    heading = pd.Series(heading).interpolate(limit_direction="both").to_numpy()
    out = pd.DataFrame({"frame_id": merged["frame_id"], "x": xy[:, 0], "y": xy[:, 1], "heading": heading})
    return out, tf


# --------------------------------------------------------------------------
# Heading (where the camera points) from the video itself
# --------------------------------------------------------------------------

def relative_yaw(pts1: np.ndarray, pts2: np.ndarray, K: np.ndarray) -> tuple[float, int]:
    """Yaw change (radians, counter-clockwise seen from above = positive) of the
    camera between two frames, from matched pixel points. Uses the essential
    matrix (Nister's 5-point method inside RANSAC) and recovers the rotation.
    Returns (yaw, number of inliers); yaw is NaN if the estimate failed."""
    import cv2
    if len(pts1) < 8:
        return float("nan"), 0
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None or E.shape != (3, 3):
        return float("nan"), 0
    n, R, _, mask2 = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
    # Camera axes: x right, y down, z forward. R maps frame-1 camera coordinates
    # to frame-2 coordinates; a left turn (CCW from above) of angle psi gives
    # R[0, 2] = +sin(psi) in this convention (checked against ground truth in
    # the tests).
    yaw = float(np.arctan2(R[0, 2], R[2, 2]))
    return yaw, int(mask.sum()) if mask is not None else 0


def reject_yaw_outliers(dyaw: np.ndarray, outlier_deg: float = 4.0, half_window: int = 2) -> np.ndarray:
    """Replace single-step yaw estimates that disagree with their neighbours.

    Turning is smooth, so a step that differs from the median of the
    surrounding steps by more than `outlier_deg` is almost certainly a failed
    essential-matrix estimate (e.g. too little translation, or mismatches).
    A handful of these would otherwise add up to tens of degrees of drift."""
    out = dyaw.copy()
    n = len(dyaw)
    for i in range(n):
        lo, hi = max(0, i - half_window), min(n, i + half_window + 1)
        nb = np.concatenate([dyaw[lo:i], dyaw[i + 1:hi]])
        if len(nb) == 0:
            continue
        med = np.median(nb)
        if abs(dyaw[i] - med) > np.radians(outlier_deg):
            out[i] = med
    return out


def visual_heading(dataset_dir, frames: pd.DataFrame, poses: pd.DataFrame, hfov_deg: float,
                   window_s: float = 10.0, min_inliers: int = 15, outlier_deg: float = 4.0) -> pd.DataFrame:
    """Camera heading for every frame, without a compass or odometry.

    1. Integrate the frame-to-frame yaw from the video (accurate over seconds,
       but drifts slowly and has an unknown starting direction).
    2. Correct it with the direction of travel from the poses (correct on
       average over a longer window, because a person or robot scanning the
       room looks left and right around the way it is walking, but wrong at
       any single moment).
    The correction is the circular mean of (travel heading - integrated yaw)
    over a sliding `window_s` window, so short head turns are kept from the
    video and slow drift is removed. Returns poses with the 'heading' column
    replaced and 'heading_travel' keeping the old one.
    """
    import cv2
    from pathlib import Path
    from .frames import frame_path
    from .imageio import read_rgb
    from .verify import LocalFeatures

    lf = LocalFeatures(nfeatures=2000)
    fr = frames.sort_values("t").reset_index(drop=True)
    first = read_rgb(frame_path(dataset_dir, fr.loc[0, "file"]))
    h, w = first.shape[:2]
    f = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    bf = cv2.BFMatcher(cv2.NORM_L2)

    feats = [lf(read_rgb(frame_path(dataset_dir, r.file))) for r in fr.itertuples()]
    dyaw = np.zeros(len(fr))
    for i in range(1, len(fr)):
        (p1, d1), (p2, d2) = feats[i - 1], feats[i]
        if len(p1) < 8 or len(p2) < 8:
            dyaw[i] = np.nan
            continue
        m = [a for a, b in bf.knnMatch(d1, d2, k=2) if a.distance < 0.8 * b.distance]
        y, n = relative_yaw(p1[[x.queryIdx for x in m]], p2[[x.trainIdx for x in m]], K) if len(m) >= 8 else (np.nan, 0)
        dyaw[i] = y if n >= min_inliers else np.nan

    po = poses.set_index("frame_id").loc[fr["frame_id"]].reset_index()
    travel = po["heading"].to_numpy(float)
    # where the video failed, borrow the change in travel direction
    dtravel = np.angle(np.exp(1j * np.diff(travel, prepend=travel[0])))
    dyaw = np.where(np.isnan(dyaw), dtravel, dyaw)
    dyaw = reject_yaw_outliers(dyaw, outlier_deg)
    Y = np.cumsum(dyaw)

    t = fr["t"].to_numpy(float)
    diff = np.exp(1j * (travel - Y))
    corr = np.empty(len(t))
    for i in range(len(t)):
        sel = np.abs(t - t[i]) <= window_s / 2
        corr[i] = np.angle(diff[sel].mean())
    heading = np.angle(np.exp(1j * (Y + corr)))
    out = po.copy()
    out["heading_travel"] = travel
    out["heading"] = heading
    return out
