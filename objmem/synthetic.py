"""A synthetic lab with exact ground truth, for testing the pipeline end to end.

A small ray-casting renderer draws a 10 m x 7 m room with a central bench
"island", textured walls, a checkered floor and flat objects mounted on the
walls (toolbox, a similar-looking red bin, posters, ...). A camera walks two
laps around the island. Between the laps the toolbox is MOVED and the coffee
mug is REMOVED, so "where was it last seen?" has a non-trivial answer.

Because the scene is rendered, we know exactly which object is visible in
which frame (labels.csv) and where the camera was (gt_poses.csv). Only a few
keyframes are written to keyframes.csv, so the keyframe-interpolation step is
exercised exactly as it would be on a real recording.

Two kinds of query photos are made for every object:
  in-situ  a new viewpoint in the room (not on the walk), different lighting
  studio   the object alone, warped and re-lit, on an unrelated background.
           Harder and more honest: the background cannot give the answer away.

This is a test harness, not a substitute for real data: textures are flat,
there is no motion blur or real lens, and objects are 2D panels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import skimage.data as skd

from .imageio import write_rgb

PX_PER_M = 100        # wall texture resolution
WALL_H = 2.6
CAM_H = 1.2


@dataclass
class Segment:
    p: np.ndarray          # start (x, y)
    q: np.ndarray          # end (x, y)
    tex: np.ndarray        # H x W x 3 uint8; width spans the segment, height spans [z0, z1]
    z0: float = 0.0
    z1: float = WALL_H
    name: str = "wall"


# ------------------------------------------------------------------ textures

def _noise(rng, h, w, scale):
    n = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)


def wall_texture(rng: np.random.Generator, length_m: float, base) -> np.ndarray:
    h, w = int(WALL_H * PX_PER_M), max(4, int(length_m * PX_PER_M))
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    img *= (0.85 + 0.3 * _noise(rng, h, w, 40))[..., None]
    img[h - 12:] *= 0.55                                # skirting board
    # random features: doors, cupboards, windows, stripes
    for _ in range(max(1, int(length_m / 1.5))):
        kind = rng.integers(4)
        x0 = int(rng.uniform(0, max(1, w - 120)))
        if kind == 0:   # door
            ww, hh = 90, 210
            col = rng.uniform(40, 200, 3)
            cv2.rectangle(img, (x0, h - hh), (x0 + ww, h - 1), col.tolist(), -1)
            cv2.circle(img, (x0 + ww - 12, h - 105), 4, (230, 230, 230), -1)
        elif kind == 1:  # cupboard with shelves
            ww, hh = int(rng.integers(80, 160)), int(rng.integers(60, 120))
            y = int(rng.integers(20, 80))
            col = rng.uniform(60, 220, 3)
            cv2.rectangle(img, (x0, y), (x0 + ww, y + hh), col.tolist(), -1)
            for k in range(1, 3):
                yy = y + k * hh // 3
                cv2.line(img, (x0, yy), (x0 + ww, yy), (col * 0.5).tolist(), 2)
        elif kind == 2:  # window
            ww, hh = int(rng.integers(80, 140)), 80
            y = 40
            cv2.rectangle(img, (x0, y), (x0 + ww, y + hh), (200, 225, 245), -1)
            cv2.rectangle(img, (x0, y), (x0 + ww, y + hh), (90, 90, 90), 3)
            cv2.line(img, (x0 + ww // 2, y), (x0 + ww // 2, y + hh), (90, 90, 90), 2)
        else:            # coloured stripe
            y = int(rng.integers(90, 150))
            cv2.rectangle(img, (0, y), (w - 1, y + int(rng.integers(6, 18))), rng.uniform(30, 230, 3).tolist(), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def toolbox_texture(variant: str = "toolbox") -> np.ndarray:
    """Procedurally drawn objects at 400 px/m. 'toolbox': red box, black handle,
    silver latches, label. 'red_bin': a similar red container without handle or
    latches - a deliberate look-alike distractor."""
    w, h = 220, 160
    img = np.full((h, w, 3), 0, np.uint8)
    img[:] = (205, 205, 200)                         # neutral backing
    if variant == "toolbox":
        cv2.rectangle(img, (10, 50), (210, 155), (200, 30, 25), -1)
        cv2.rectangle(img, (10, 50), (210, 75), (170, 20, 20), -1)          # lid
        cv2.rectangle(img, (70, 15), (150, 30), (25, 25, 25), -1)           # handle
        cv2.rectangle(img, (70, 15), (80, 55), (25, 25, 25), -1)
        cv2.rectangle(img, (140, 15), (150, 55), (25, 25, 25), -1)
        for x in (35, 170):
            cv2.rectangle(img, (x, 68), (x + 16, 90), (190, 190, 195), -1)  # latches
        cv2.rectangle(img, (85, 100), (135, 125), (240, 240, 235), -1)
        cv2.putText(img, "TOOLS", (88, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (20, 45), (200, 155), (195, 35, 30), -1)
        for y in range(60, 150, 18):
            cv2.line(img, (25, y), (195, y), (160, 25, 25), 3)               # ribs
        cv2.rectangle(img, (20, 40), (200, 52), (120, 120, 125), -1)          # grey rim
    return img


def poster(img: np.ndarray, width_px: int) -> np.ndarray:
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3]
    h = int(img.shape[0] * width_px / img.shape[1])
    out = cv2.resize(img, (width_px, h), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(out, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(245, 245, 245))


def object_library() -> dict[str, np.ndarray]:
    return {
        "toolbox": toolbox_texture("toolbox"),
        "red_bin": toolbox_texture("red_bin"),
        "coffee": poster(skd.coffee(), 220),
        "cat": poster(skd.chelsea(), 240),
        "rocket": poster(skd.rocket(), 260),
        "colorwheel": poster(skd.colorwheel(), 180),
    }


# ------------------------------------------------------------------ scene

class Scene:
    """Room 10 x 7 m, island bench from (3.5, 2.5) to (6.5, 4.5)."""

    W, D = 10.0, 7.0
    ISLAND = (3.5, 2.5, 6.5, 4.5)

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        W, D = self.W, self.D
        x0, y0, x1, y1 = self.ISLAND
        walls = [  # outer walls (counter-clockwise), island faces
            ((0, 0), (W, 0)), ((W, 0), (W, D)), ((W, D), (0, D)), ((0, D), (0, 0)),
            ((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)),
        ]
        bases = [(200, 190, 170), (170, 190, 210), (210, 200, 160), (180, 205, 180),
                 (150, 140, 130), (140, 150, 160), (160, 150, 140), (145, 140, 150)]
        self.walls = []
        for (p, q), base in zip(walls, bases):
            p, q = np.array(p, float), np.array(q, float)
            self.walls.append(Segment(p, q, wall_texture(rng, np.linalg.norm(q - p), np.array(base, float))))
        self.lib = object_library()

    # objects are panels on a wall: (wall index, position along wall in m, z bottom, phys width m)
    PLACEMENTS = {
        "toolbox@A": (0, 3.0, 0.75, 0.55),     # south wall, lap 1
        "toolbox@B": (6, 1.2, 0.95, 0.55),     # north face of the island, lap 2
        "red_bin": (2, 7.3, 0.70, 0.55),       # north wall
        "coffee": (1, 3.2, 1.00, 0.55),        # east wall, lap 1 only
        "cat": (2, 3.5, 1.05, 0.70),           # north wall
        "rocket": (3, 3.0, 1.00, 0.75),        # west wall
        "colorwheel": (4, 1.4, 1.00, 0.50),    # south face of the island
    }

    def panel(self, key: str) -> Segment:
        wi, along, zb, width = self.PLACEMENTS[key]
        name = key.split("@")[0]
        wall = self.walls[wi]
        d = (wall.q - wall.p) / np.linalg.norm(wall.q - wall.p)
        nrm = np.array([-d[1], d[0]])     # left normal: points into the room for CCW outer walls
        if wi >= 4:                       # island faces are listed CCW around the island: normal points inward
            nrm = -nrm
        c = wall.p + d * along + nrm * 0.02
        tex = self.lib[name]
        height = width * tex.shape[0] / tex.shape[1]
        # orient the panel so its texture reads left-to-right for a viewer facing the wall
        right = np.array([-nrm[1], nrm[0]])
        return Segment(c - right * width / 2, c + right * width / 2, tex, zb, zb + height, name)

    def panels(self, state: str) -> list[Segment]:
        keys = ["red_bin", "cat", "rocket", "colorwheel"]
        keys += ["toolbox@A", "coffee"] if state == "lap1" else ["toolbox@B"]
        return [self.panel(k) for k in keys]

    def object_positions(self, state: str) -> dict[str, tuple[float, float]]:
        out = {}
        for s in self.panels(state):
            c = (s.p + s.q) / 2
            out[s.name] = (float(c[0]), float(c[1]))
        return out


# ------------------------------------------------------------------ renderer

def _intersect(o, dirs, seg: Segment):
    """Ray (o + r * dir) vs segment; returns r (inf if miss) and s in [0, 1]."""
    e = seg.q - seg.p
    denom = dirs[:, 0] * e[1] - dirs[:, 1] * e[0]
    w = seg.p - o
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (w[0] * e[1] - w[1] * e[0]) / denom
        s = (w[0] * dirs[:, 1] - w[1] * dirs[:, 0]) / denom
    ok = (np.abs(denom) > 1e-12) & (r > 1e-6) & (s >= 0) & (s <= 1)
    return np.where(ok, r, np.inf), s


def render(scene: Scene, panels: list[Segment], x: float, y: float, heading: float,
           size=(320, 240), hfov_deg: float = 70.0, supersample: int = 2,
           brightness: float = 1.0, tint=(1.0, 1.0, 1.0), rng: np.random.Generator | None = None,
           return_visibility: bool = False):
    W, H = size[0] * supersample, size[1] * supersample
    f = (W / 2) / np.tan(np.radians(hfov_deg) / 2)
    cols = np.arange(W) + 0.5 - W / 2
    ang = heading - np.arctan(cols / f)                       # image x grows to the right = clockwise
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    o = np.array([x, y])
    cosf = np.cos(ang - heading)

    # nearest wall per column
    best_r = np.full(W, np.inf); best_w = np.zeros(W, int); best_s = np.zeros(W)
    for i, seg in enumerate(scene.walls):
        r, s = _intersect(o, dirs, seg)
        m = r < best_r
        best_r[m], best_w[m], best_s[m] = r[m], i, s[m]
    zdepth = best_r * cosf
    rows = np.arange(H)[:, None] + 0.5
    Z = CAM_H + (H / 2 - rows) * zdepth[None, :] / f          # world height seen by each pixel on the wall plane

    img = np.zeros((H, W, 3), np.float32)
    # floor (checker 0.5 m) and ceiling
    below = rows > H / 2
    with np.errstate(divide="ignore"):
        dist = np.where(below, CAM_H * f / (rows - H / 2), np.inf) / cosf[None, :]
    fx = x + dist * dirs[None, :, 0]; fy = y + dist * dirs[None, :, 1]
    with np.errstate(invalid="ignore"):
        checker = ((np.floor(fx / 0.5) + np.floor(fy / 0.5)) % 2)
    floor = np.where(checker[..., None] > 0, np.array([120, 118, 112], np.float32), np.array([150, 148, 140], np.float32))
    img[:] = np.array([225, 225, 228], np.float32)
    fm = (Z < 0)
    img[fm] = floor[fm]

    shade = 1.0 / (1.0 + 0.04 * zdepth)
    for i, seg in enumerate(scene.walls):
        cm = best_w == i
        if not cm.any():
            continue
        L = np.linalg.norm(seg.q - seg.p)
        u = np.clip((best_s[cm] * L * PX_PER_M).astype(int), 0, seg.tex.shape[1] - 1)
        zz = Z[:, cm]
        inside = (zz >= 0) & (zz <= WALL_H)
        v = np.clip(((WALL_H - zz) / WALL_H * (seg.tex.shape[0] - 1)).astype(int), 0, seg.tex.shape[0] - 1)
        sub = seg.tex[v, u[None, :]].astype(np.float32) * shade[cm][None, :, None]
        block = img[:, cm]
        block[inside] = sub[inside]
        img[:, cm] = block

    vis = {}
    order = sorted(panels, key=lambda s: -np.linalg.norm((s.p + s.q) / 2 - o))
    for seg in order:
        r, s = _intersect(o, dirs, seg)
        cm = r < best_r
        n_pix = 0
        if cm.any():
            zd = r[cm] * cosf[cm]
            zz = CAM_H + (H / 2 - rows) * zd[None, :] / f
            inside = (zz >= seg.z0) & (zz <= seg.z1)
            L = np.linalg.norm(seg.q - seg.p)
            u = np.clip((s[cm] * (seg.tex.shape[1] - 1)).astype(int), 0, seg.tex.shape[1] - 1)
            v = np.clip(((seg.z1 - zz) / (seg.z1 - seg.z0) * (seg.tex.shape[0] - 1)).astype(int), 0, seg.tex.shape[0] - 1)
            sub = seg.tex[v, u[None, :]].astype(np.float32) * (1.0 / (1.0 + 0.04 * zd))[None, :, None]
            block = img[:, cm]
            block[inside] = sub[inside]
            img[:, cm] = block
            n_pix = int(inside.sum())
        vis[seg.name] = n_pix / (W * H)

    img *= brightness * np.array(tint, np.float32)
    out = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), size, interpolation=cv2.INTER_AREA)
    if rng is not None:
        out = np.clip(out.astype(np.int16) + rng.normal(0, 3, out.shape).round().astype(np.int16), 0, 255).astype(np.uint8)
    return (out, vis) if return_visibility else out


def render_depth(scene: Scene, panels: list[Segment], x: float, y: float, heading: float,
                 size=(640, 480), hfov_deg: float = 70.0) -> np.ndarray:
    """Depth image (metres along the optical axis, float32) for the same camera
    as `render`: what a stereo depth camera would measure, before noise."""
    W, H = size
    f = (W / 2) / np.tan(np.radians(hfov_deg) / 2)
    cols = np.arange(W) + 0.5 - W / 2
    ang = heading - np.arctan(cols / f)
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    o = np.array([x, y])
    cosf = np.cos(ang - heading)
    rows = (np.arange(H) + 0.5)[:, None]
    best_r = np.full(W, np.inf)
    for seg in scene.walls:
        r, _ = _intersect(o, dirs, seg)
        best_r = np.minimum(best_r, r)
    zw = best_r * cosf                                        # z-depth of the wall in each column
    Z = CAM_H + (H / 2 - rows) * zw[None, :] / f              # world height seen on the wall
    with np.errstate(divide="ignore"):
        floor = np.where(rows > H / 2, CAM_H * f / (rows - H / 2), np.inf)
        ceil = np.where(rows < H / 2, (WALL_H - CAM_H) * f / (H / 2 - rows), np.inf)
    depth = np.broadcast_to(zw[None, :], (H, W)).copy()
    depth = np.where(Z < 0, np.broadcast_to(floor, (H, W)), depth)
    depth = np.where(Z > WALL_H, np.broadcast_to(ceil, (H, W)), depth)
    for seg in panels:
        r, _ = _intersect(o, dirs, seg)
        cm = r < best_r
        if not cm.any():
            continue
        zd = r[cm] * cosf[cm]
        zz = CAM_H + (H / 2 - rows) * zd[None, :] / f
        inside = (zz >= seg.z0) & (zz <= seg.z1)
        block = depth[:, cm]
        block[inside] = np.broadcast_to(zd[None, :], inside.shape)[inside]
        depth[:, cm] = block
    return depth.astype(np.float32)


def add_depth(out_dir: str | Path, seed: int, max_range_m: float = 8.0, verbose: bool = False) -> None:
    """Write depth/NNNNNN.png (uint16, millimetres; 0 = no measurement) for a
    rendered dataset and add a `depth_file` column to frames.csv.

    Noise follows a stereo camera: the error grows with the square of the
    distance (sigma = 3 mm + 0.8 % * z^2 per metre), and nothing is measured
    beyond `max_range_m`. The noise has its own random stream, so the colour
    frames are unchanged."""
    out = Path(out_dir)
    scene = Scene(seed)
    cam = json.loads((out / "camera.json").read_text())
    gt = pd.read_csv(out / "gt_poses.csv")
    frames = pd.read_csv(out / "frames.csv")
    rng = np.random.default_rng(10_000 + seed)
    (out / "depth").mkdir(exist_ok=True)
    files = []
    for r in gt.itertuples():
        state = "lap1" if r.lap < 1 else "lap2"
        d = render_depth(scene, scene.panels(state), r.x, r.y, r.heading, size=(cam["width"], cam["height"]),
                         hfov_deg=cam["hfov_deg"])
        d = d + rng.normal(0, 1, d.shape).astype(np.float32) * (0.003 + 0.008 * d ** 2)
        d[(d > max_range_m) | ~np.isfinite(d) | (d < 0.1)] = 0
        rel = f"depth/{r.frame_id:06d}.png"
        cv2.imwrite(str(out / rel), np.round(d * 1000).astype(np.uint16))
        files.append(rel)
    frames["depth_file"] = files
    frames.to_csv(out / "frames.csv", index=False)
    cam["depth_scale"] = 0.001
    (out / "camera.json").write_text(json.dumps(cam))
    if verbose:
        print(f"depth written for {len(files)} frames in {out}")


# ------------------------------------------------------------------ trajectory

def walk(laps: int = 2, speed: float = 0.6, fps: float = 4.0, yaw_amp_deg: float = 35.0,
         yaw_period_s: float = 7.0) -> pd.DataFrame:
    """Rectangular loop around the island; heading follows the path with a slow
    side-to-side look (so the camera sees the walls beside it, like a person
    or a robot scanning the room)."""
    wps = np.array([(1.5, 1.4), (8.5, 1.4), (8.6, 5.6), (1.5, 5.6), (1.5, 1.4)])
    seg_len = np.linalg.norm(np.diff(wps, axis=0), axis=1)
    lap_len = seg_len.sum()
    T = laps * lap_len / speed
    t = np.arange(0, T, 1.0 / fps)
    dist = (t * speed) % lap_len
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    k = np.clip(np.searchsorted(cum, dist, side="right") - 1, 0, len(seg_len) - 1)
    a = (dist - cum[k]) / seg_len[k]
    xy = wps[k] + a[:, None] * (wps[k + 1] - wps[k])
    # heading: direction to a look-ahead point 0.8 m further along the path (smooth corners)
    dist2 = (dist + 0.8) % lap_len
    k2 = np.clip(np.searchsorted(cum, dist2, side="right") - 1, 0, len(seg_len) - 1)
    a2 = (dist2 - cum[k2]) / seg_len[k2]
    xy2 = wps[k2] + a2[:, None] * (wps[k2 + 1] - wps[k2])
    head = np.arctan2(xy2[:, 1] - xy[:, 1], xy2[:, 0] - xy[:, 0])
    head = head + np.radians(yaw_amp_deg) * np.sin(2 * np.pi * t / yaw_period_s)
    lap = (t * speed // lap_len).astype(int)
    return pd.DataFrame({"frame_id": np.arange(len(t)), "t": np.round(t, 3), "x": xy[:, 0], "y": xy[:, 1],
                         "heading": head, "lap": lap})


# ------------------------------------------------------------------ queries

def studio_photo(tex: np.ndarray, rng: np.random.Generator, size=(320, 240)) -> np.ndarray:
    """Object alone on an unrelated, cluttered background, with a perspective
    warp, scale change, small rotation and different lighting."""
    W, H = size
    bg = (rng.uniform(60, 200, 3) * (0.7 + 0.6 * _noise(rng, H, W, 24))[..., None]).astype(np.float32)
    for _ in range(6):  # clutter blobs
        c = (int(rng.integers(W)), int(rng.integers(H)))
        cv2.circle(bg, c, int(rng.integers(10, 45)), rng.uniform(30, 230, 3).tolist(), -1)
    th, tw = tex.shape[:2]
    scale = rng.uniform(0.55, 0.8) * min(W / tw, H / th)
    ow, oh = tw * scale, th * scale
    cx, cy = W / 2 + rng.uniform(-0.12, 0.12) * W, H / 2 + rng.uniform(-0.1, 0.1) * H
    jit = lambda: rng.uniform(-0.08, 0.08) * ow  # noqa: E731
    dst = np.float32([[cx - ow / 2 + jit(), cy - oh / 2 + jit()], [cx + ow / 2 + jit(), cy - oh / 2 + jit()],
                      [cx + ow / 2 + jit(), cy + oh / 2 + jit()], [cx - ow / 2 + jit(), cy + oh / 2 + jit()]])
    src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(tex.astype(np.float32), M, (W, H))
    mask = cv2.warpPerspective(np.ones((th, tw), np.float32), M, (W, H))[..., None]
    img = bg * (1 - mask) + warped * mask
    img *= rng.uniform(0.75, 1.25) * rng.uniform(0.9, 1.1, 3)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0.6)


def insitu_photo(scene: Scene, panels, target: Segment, rng: np.random.Generator, size=(320, 240)) -> np.ndarray:
    """A new viewpoint 1.0-1.8 m in front of the object, off to one side,
    looking at it, under different lighting."""
    c = (target.p + target.q) / 2
    d = (target.q - target.p) / np.linalg.norm(target.q - target.p)
    x0, y0, x1, y1 = scene.ISLAND

    def free(pt):
        inside_room = 0.3 < pt[0] < scene.W - 0.3 and 0.3 < pt[1] < scene.D - 0.3
        in_island = x0 - 0.3 < pt[0] < x1 + 0.3 and y0 - 0.3 < pt[1] < y1 + 0.3
        return inside_room and not in_island

    # the visible side of the panel is the side whose nearby point is free space
    n = np.array([-d[1], d[0]])
    if not free(c + 0.5 * n):
        n = -n
    for _ in range(200):
        dist, side = rng.uniform(1.0, 1.8), rng.uniform(-0.6, 0.6)
        pos = c + n * dist + d * side
        if not free(pos):
            continue
        head = np.arctan2(c[1] - pos[1], c[0] - pos[0]) + rng.uniform(-0.1, 0.1)
        img, vis = render(scene, panels, pos[0], pos[1], head, size, hfov_deg=60,
                          brightness=rng.uniform(0.75, 1.25), tint=tuple(rng.uniform(0.9, 1.1, 3)), rng=rng,
                          return_visibility=True)
        if vis.get(target.name, 0.0) >= 0.02:   # the object must really be in the photo
            return img
    raise RuntimeError(f"no viewpoint shows {target.name}")


# ------------------------------------------------------------------ dataset writer

def runs_from_bool(frame_ids: np.ndarray, mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) frame-id ranges where mask is True."""
    runs: list[tuple[int, int]] = []
    start = prev = None
    for fid, m in zip(frame_ids, mask):
        if m and start is None:
            start = fid
        elif not m and start is not None:
            runs.append((int(start), int(prev)))
            start = None
        prev = fid
    if start is not None:
        runs.append((int(start), int(prev)))
    return runs


def make_dataset(out_dir: str | Path, seed: int = 0, fps: float = 4.0, laps: int = 2,
                 min_visible_frac: float = 0.01, queries_per_object: int = 3,
                 keyframe_every_s: float = 2.0, size=(640, 480), hfov_deg: float = 70.0,
                 lap2_light: float = 0.8, lap2_tint=(1.06, 1.0, 0.88), verbose: bool = True) -> Path:
    """Render a walk + ground truth + query photos into `out_dir`.

    lap2_light / lap2_tint: the lights are dimmer and warmer during lap 2, so
    the memory has to cope with a lighting change (1.0 / (1, 1, 1) = off)."""
    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "queries").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scene = Scene(seed)
    traj = walk(laps=laps, fps=fps)
    lap_of_change = 1  # objects change after lap 0 (the first lap)

    rows, vis_rows = [], []
    for r in traj.itertuples():
        state = "lap1" if r.lap < lap_of_change else "lap2"
        light = 1.0 if state == "lap1" else lap2_light
        tint = (1.0, 1.0, 1.0) if state == "lap1" else lap2_tint
        img, vis = render(scene, scene.panels(state), r.x, r.y, r.heading, size=size, hfov_deg=hfov_deg,
                          brightness=light * rng.uniform(0.93, 1.07), tint=tint, rng=rng, return_visibility=True)
        rel = f"frames/{r.frame_id:06d}.jpg"
        write_rgb(out / rel, img)
        rows.append({"frame_id": r.frame_id, "file": rel, "t": r.t, "sharpness": 0.0})
        vis_rows.append({"frame_id": r.frame_id, **vis})
        if verbose and (r.frame_id + 1) % 100 == 0:
            print(f"  rendered {r.frame_id + 1}/{len(traj)} frames")
    frames = pd.DataFrame(rows)
    frames.to_csv(out / "frames.csv", index=False)
    traj[["frame_id", "t", "x", "y", "heading", "lap"]].to_csv(out / "gt_poses.csv", index=False)

    # keyframes: every `keyframe_every_s` seconds plus the last frame
    step = max(1, int(round(keyframe_every_s * fps)))
    kf = traj.iloc[list(range(0, len(traj), step)) + [len(traj) - 1]].drop_duplicates("frame_id")
    kf[["frame_id", "x", "y"]].round(3).to_csv(out / "keyframes.csv", index=False)

    vis = pd.DataFrame(vis_rows).fillna(0.0)
    vis.to_csv(out / "visibility.csv", index=False)
    lab = []
    for obj in scene.lib:
        if obj not in vis:
            continue
        v = vis[obj].to_numpy()
        for a, b in runs_from_bool(vis["frame_id"].to_numpy(), v >= min_visible_frac):
            lab.append({"object": obj, "start_frame": a, "end_frame": b, "difficult": 0})
        # barely visible (a sliver at the image edge or far away): neither right nor wrong
        for a, b in runs_from_bool(vis["frame_id"].to_numpy(), (v >= 0.001) & (v < min_visible_frac)):
            lab.append({"object": obj, "start_frame": a, "end_frame": b, "difficult": 1})
    pd.DataFrame(lab).to_csv(out / "labels.csv", index=False)

    # objects.csv: where each object is at the END of the recording (or when last present)
    final = scene.object_positions("lap1")
    final.update(scene.object_positions("lap2"))
    pd.DataFrame([{"object": k, "x": round(v[0], 3), "y": round(v[1], 3)} for k, v in final.items()]).to_csv(
        out / "objects.csv", index=False)

    # queries
    q = []
    for obj in scene.lib:
        state = "lap1" if obj == "coffee" else "lap2"
        panels = scene.panels(state)
        target = next(s for s in panels if s.name == obj)
        for k in range(queries_per_object):
            p = f"queries/{obj}_insitu_{k}.jpg"
            write_rgb(out / p, insitu_photo(scene, panels, target, rng, size=size))
            q.append({"file": p, "object": obj, "kind": "insitu"})
            p = f"queries/{obj}_studio_{k}.jpg"
            write_rgb(out / p, studio_photo(scene.lib[obj], rng, size=size))
            q.append({"file": p, "object": obj, "kind": "studio"})
    qdf = pd.DataFrame(q)
    qdf.to_csv(out / "queries.csv", index=False)
    qdf[qdf["kind"] == "insitu"].to_csv(out / "queries_insitu.csv", index=False)
    qdf[qdf["kind"] == "studio"].to_csv(out / "queries_studio.csv", index=False)

    write_floorplan(scene, out)
    (out / "camera.json").write_text(json.dumps({"hfov_deg": hfov_deg, "width": size[0], "height": size[1]}))
    (out / "README.txt").write_text(
        "Synthetic dataset made by objmem.synthetic.\n"
        f"{len(frames)} frames at {fps} fps, {laps} laps. After lap 1 the toolbox moves from the south wall "
        "to the island and the coffee poster is removed.\n"
        "gt_poses.csv = exact camera poses; keyframes.csv = a few of them for interpolation; "
        "visibility.csv = fraction of each frame covered by each object; labels.csv = runs where the "
        f"object covers >= {min_visible_frac:.1%} of the frame.\n")
    if verbose:
        print(f"dataset written to {out}: {len(frames)} frames, {len(qdf)} queries, {len(lab)} labelled sightings")
    return out


def write_floorplan(scene: Scene, out: Path, px_per_m: int = 60) -> None:
    W, H = int(scene.W * px_per_m), int(scene.D * px_per_m)
    img = np.full((H, W, 3), 250, np.uint8)
    to_px = lambda p: (int(p[0] * px_per_m), int(H - p[1] * px_per_m))  # noqa: E731
    x0, y0, x1, y1 = scene.ISLAND
    cv2.rectangle(img, to_px((x0, y1)), to_px((x1, y0)), (200, 200, 200), -1)
    for w in scene.walls:
        cv2.line(img, to_px(w.p), to_px(w.q), (40, 40, 40), 3)
    cv2.putText(img, "bench", to_px((x0 + 1.0, y0 + 0.9)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
    write_rgb(out / "floorplan.png", img)
    (out / "floorplan.json").write_text(json.dumps({"extent": [0, scene.W, 0, scene.D]}))


def prepare_poses(out: str | Path, visual: bool = True) -> None:
    """poses.csv the way a real recording would get it: positions interpolated
    from the sparse keyframes, heading estimated from the video. Also writes
    poses_odometry.csv with the exact poses (what a robot's odometry/IMU
    would provide) so both can be compared."""
    from .poses import interpolate_keyframes, visual_heading
    out = Path(out)
    frames = pd.read_csv(out / "frames.csv")
    poses = interpolate_keyframes(frames, pd.read_csv(out / "keyframes.csv"))
    if visual:
        hfov = json.loads((out / "camera.json").read_text())["hfov_deg"]
        poses = visual_heading(out, frames, poses, hfov).drop(columns="heading_travel")
    poses.round(4).to_csv(out / "poses.csv", index=False)
    gt = pd.read_csv(out / "gt_poses.csv")
    gt[["frame_id", "x", "y", "heading"]].round(4).to_csv(out / "poses_odometry.csv", index=False)
