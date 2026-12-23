"""Where is the object itself? (not only where the robot was)

Each frame of a sighting gives a *ray* on the floor plan: it starts at the
robot's position and points in the direction of the object, which we know from
where the object appears in the image:

    bearing = camera heading - atan((u - W/2) / f),   f = (W/2) / tan(hfov/2)

(u = horizontal pixel of the object's centre; image right = clockwise, so the
angle is subtracted). As the robot walks past, the rays from different frames
cross at the object. The crossing point is the least-squares point closest to
all rays:

    minimise  sum_i w_i * || (I - d_i d_i^T) (X - p_i) ||^2

which is a 2x2 linear system. It is only well-posed when the rays are not
nearly parallel (the walk must provide some *baseline*), so the angular spread
of the rays is checked; with too little spread, or a solution behind the
camera or implausibly far away, the estimate falls back to a point
`default_range_m` along the best ray, and says so (method = "ray").
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def focal_px(width: int, hfov_deg: float) -> float:
    return (width / 2) / math.tan(math.radians(hfov_deg) / 2)


def pixel_bearing(u: float, width: int, hfov_deg: float, heading: float) -> float:
    return heading - math.atan((u - width / 2) / focal_px(width, hfov_deg))


def triangulate(origins: np.ndarray, bearings: np.ndarray, weights: np.ndarray | None = None,
                min_spread_deg: float = 4.0, max_range_m: float = 8.0, default_range_m: float = 1.5) -> dict:
    p = np.asarray(origins, float).reshape(-1, 2)
    th = np.asarray(bearings, float).ravel()
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float).ravel()
    d = np.stack([np.cos(th), np.sin(th)], 1)
    best = int(np.argmax(w))
    fallback = {"x": float(p[best, 0] + default_range_m * d[best, 0]),
                "y": float(p[best, 1] + default_range_m * d[best, 1]),
                "method": "ray", "n_rays": int(len(p)), "spread_deg": 0.0, "range_m": default_range_m}
    if len(p) < 2:
        return fallback
    # angular spread of the rays (circular, robust to wrap-around)
    mean_dir = np.arctan2((w * d[:, 1]).sum(), (w * d[:, 0]).sum())
    dev = np.degrees(np.abs(np.angle(np.exp(1j * (th - mean_dir)))))
    spread = float(dev.max() * 2)
    fallback["spread_deg"] = spread
    if spread < min_spread_deg:
        return fallback
    A = np.zeros((2, 2)); b = np.zeros(2)
    for pi, di, wi in zip(p, d, w):
        P = np.eye(2) - np.outer(di, di)
        A += wi * P; b += wi * P @ pi
    if np.linalg.cond(A) > 1e6:
        return fallback
    X = np.linalg.solve(A, b)
    t = ((X - p) * d).sum(1)                     # distance along each ray
    if (t <= 0.2).mean() > 0.25 or np.median(t) > max_range_m:
        return fallback
    resid = np.sqrt((((X - p) - t[:, None] * d) ** 2).sum(1))
    return {"x": float(X[0]), "y": float(X[1]), "method": "triangulated", "n_rays": int(len(p)),
            "spread_deg": spread, "range_m": float(np.median(t)), "residual_m": float(np.average(resid, weights=w))}


def estimate_object_position(frames: pd.DataFrame, observations: list[dict], hfov_deg: float) -> dict | None:
    """observations: [{frame_id, u (object centre x in pixels), width, weight}].
    frames: needs frame_id, x, y, heading."""
    if not observations or "heading" not in frames.columns:
        return None
    f = frames.set_index("frame_id")
    rows = [o for o in observations if o["frame_id"] in f.index and np.isfinite(f.loc[o["frame_id"], "heading"])]
    if not rows:
        return None
    origins = np.array([[f.loc[o["frame_id"], "x"], f.loc[o["frame_id"], "y"]] for o in rows])
    bearings = np.array([pixel_bearing(o["u"], o["width"], hfov_deg, f.loc[o["frame_id"], "heading"]) for o in rows])
    weights = np.array([max(o.get("weight", 1.0), 1e-3) for o in rows])
    return triangulate(origins, bearings, weights)
