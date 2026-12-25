"""Object-level map: one node per physical object, not one per view.

Labelling the walk image by image puts an object on the map once for every
frame it appears in: a chair seen from 20 angles becomes 20 chairs. Scene-graph
mapping systems (ConceptGraphs, HOV-SG, Hydra, Clio) avoid this by fusing
detections from many views into a single object node, using where the
detections are in 3D as well as what they look like. This module does the same
for the objects the user asks about, in three steps:

1. Detections -> tracks. Every frame that passes geometric verification is a
   detection: a bearing from the robot (from where the object is in the image)
   and, if the recording has depth, a range. Detections close in time are one
   track (one pass of the robot past the object).

2. Tracks -> placements. Each track gets a floor-plan position: from depth
   (the median of the per-frame 3D points) or, without depth, by crossing the
   viewing rays. Tracks whose positions agree (or whose rays pass through an
   existing placement) are the same placement, and its position is refitted
   from all of their views, which gives a longer baseline than any one pass.
   Association is greedy and in time order, as in ConceptGraphs.

3. Placements -> objects, with change detection. A placement is VACATED when
   the robot later looked straight at it, close enough to have recognised the
   object before, with a clear line of sight (checked with depth), verified
   those frames, and found nothing. One object with an old vacated placement
   and a newer one has MOVED; a single vacated placement means it was REMOVED
   (or moved somewhere the robot did not see); two placements that were both
   occupied at the same time are TWO objects. Placements whose best match is
   much weaker than the strongest one are kept but flagged as look-alikes and
   not counted.

The result is a list of object nodes, each with its current position, when it
was last seen, and its history; `scenegraph.py` links them to places.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .localise import focal_px, pixel_bearing, triangulate


@dataclass
class ObjectMapParams:
    min_inliers: int = 12            # a verified frame counts as a detection
    max_gap_s: float = 2.0           # detections closer than this in time form one track
    assoc_radius_m: float = 0.8      # two placement estimates closer than this = the same placement
    ray_assoc_m: float = 0.5         # a bearing-only track joins a placement if its ray passes this close
    depth_min_m: float = 0.3
    depth_max_m: float = 6.0
    min_empty_views: int = 3         # at least this many empty looks before a placement can be vacated
    miss_prob: float = 0.05          # ... and P(missing it on every one of them | still there) below this
    max_looks_per_pass: int = 3      # looks in one pass are correlated (same light, same angle): count at most this many
    view_angle_deg: float = 30.0     # a "look" = a view from within this angle of a detecting viewpoint
    view_range_rel: float = 0.35     # ... at a distance within this fraction (+ 0.3 m) of that viewpoint's
    fov_margin_deg: float = 6.0      # ... with the placement this far inside the image edge
    occlusion_tol_m: float = 0.35    # depth this much shorter than the placement = something in the way
    lookalike_rel: float = 0.35      # placements whose best match < this x the best = look-alike, not counted
    size_merge: float = 0.6          # placements closer than this x their summed widths are one placement
    check_appeared: bool = False     # also run the miss test BEFORE the first sighting: was the spot empty earlier?
    depth_confirms_removal: bool = False   # "removed" only if depth sees past the spot in the empty looks
    free_margin_m: float = 0.3       # ... depth this much beyond the placement = the spot is free
    heading_sigma_deg: float = 2.0   # heading uncertainty (2 = odometry/IMU; ~10 for heading from video):
                                     # the merge distance grows by 2 sigma x range, as in a Mahalanobis gate


@dataclass
class Detection:
    frame_id: int
    t: float
    x: float                          # robot position (m)
    y: float
    heading: float                    # camera heading (rad)
    u: float                          # object centre in the image (px)
    v: float
    width: int
    inliers: int
    range_m: float | None = None      # horizontal distance to the object, from depth
    px: float | None = None           # 3D point on the floor plan, from depth
    py: float | None = None
    size_m: float | None = None       # width of the matched area in metres, from depth


@dataclass
class Placement:
    id: int
    x: float
    y: float
    method: str                       # depth | triangulated | ray
    detections: list[Detection] = field(default_factory=list)
    tracks: int = 0
    vacated_at: float | None = None   # time of the first empty view after the last detection
    empty_views: int = 0
    looks: int = 0                    # looks while it was being seen (similar viewpoints, in view)
    hit_rate: float = float("nan")    # fraction of those looks that recognised it
    p_miss: float = float("nan")      # P(all later empty looks miss it | it is still there)
    lookalike: bool = False
    appeared_at: float | None = None  # first sighting, when earlier looks found the spot empty (check_appeared)
    looks_before: int = 0             # empty looks before the first sighting
    p_miss_before: float = float("nan")
    geometry: str = "unknown"         # empty looks, according to depth: "free" | "surface" | "unknown"

    @property
    def size_m(self) -> float:
        s = [d.size_m for d in self.detections if d.size_m is not None]
        return float(np.median(s)) if s else 0.0

    @property
    def first_t(self) -> float:
        return min(d.t for d in self.detections)

    @property
    def last_t(self) -> float:
        return max(d.t for d in self.detections)

    @property
    def best_inliers(self) -> int:
        return max(d.inliers for d in self.detections)

    def summary(self) -> dict:
        return {"id": self.id, "x": round(self.x, 3), "y": round(self.y, 3), "method": self.method,
                "first_seen_t": round(self.first_t, 2), "last_seen_t": round(self.last_t, 2),
                "frames": len(self.detections), "tracks": self.tracks, "best_inliers": self.best_inliers,
                "vacated_at_t": None if self.vacated_at is None else round(self.vacated_at, 2),
                "empty_views": self.empty_views, "looks": self.looks,
                "hit_rate": None if not np.isfinite(self.hit_rate) else round(self.hit_rate, 3),
                "p_miss": None if not np.isfinite(self.p_miss) else float(f"{self.p_miss:.3g}"),
                "size_m": round(self.size_m, 2), "lookalike": self.lookalike,
                "appeared_at_t": None if self.appeared_at is None else round(self.appeared_at, 2),
                "empty_looks_before": self.looks_before, "geometry_after": self.geometry}


@dataclass
class ObjectNode:
    name: str
    status: str                       # present | moved | removed | multiple
    current: Placement | None         # where it is now (None if removed)
    placements: list[Placement]
    n_objects: int                    # physical objects implied by the placements
    ambiguous: bool = False           # an old placement was never re-checked: moved, or a second copy?

    @property
    def last_seen_t(self) -> float | None:
        ts = [p.last_t for p in self.placements if not p.lookalike]
        return max(ts) if ts else None

    def history(self) -> list[str]:
        out = []
        for p in sorted([p for p in self.placements if not p.lookalike], key=lambda p: p.first_t):
            s = f"at ({p.x:.2f}, {p.y:.2f}) m, seen {p.first_t:.1f}-{p.last_t:.1f} s in {len(p.detections)} frames"
            if p.appeared_at is not None:
                s += f", new: {p.looks_before} empty looks before (P(missed) = {p.p_miss_before:.2g})"
            if p.vacated_at is not None:
                s += (f" [depth after: {p.geometry}]" if p.geometry != "unknown" else "")
                s += (f", gone by {p.vacated_at:.1f} s ({p.empty_views} empty looks; recognised on "
                      f"{p.hit_rate:.0%} of looks before, so P(missed | still there) = {p.p_miss:.2g})")
            out.append(s)
        return out

    def summary(self) -> str:
        head = {"present": "is here", "moved": "was moved", "removed": "is no longer where it was seen",
                "multiple": f"appears to be {self.n_objects} separate objects",
                "not_found": "was not recognised anywhere on the walk",
                "appeared": "is new: the spot was seen empty earlier",
                "uncertain": "was not recognised again, but depth shows something still at the spot "
                             "(a recognition failure, or a flat object replaced)"}[self.status]
        lines = [f"{self.name} {head}" + (" (an old placement was never re-checked)" if self.ambiguous else "")]
        lines += ["  " + h for h in self.history()]
        if self.current is not None:
            lines.append(f"  now at ({self.current.x:.2f}, {self.current.y:.2f}) m, last seen at "
                         f"{self.current.last_t:.1f} s")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "n_objects": self.n_objects, "ambiguous": self.ambiguous,
                "current": None if self.current is None else self.current.summary(),
                "placements": [p.summary() for p in self.placements]}


# ------------------------------------------------------------------ depth

class DepthReader:
    """Reads depth images listed in frames.csv (`depth_file`, uint16, scale in camera.json)."""

    def __init__(self, dataset_dir: str | Path):
        import json
        d = Path(dataset_dir)
        fr = pd.read_csv(d / "frames.csv")
        self.ok = "depth_file" in fr.columns
        self.files = dict(zip(fr["frame_id"], fr["depth_file"])) if self.ok else {}
        cam = json.loads((d / "camera.json").read_text()) if (d / "camera.json").exists() else {}
        self.scale = float(cam.get("depth_scale", 0.001))
        self.dir = d
        self._cache: dict[int, np.ndarray] = {}

    def __call__(self, frame_id: int) -> np.ndarray | None:
        if not self.ok or frame_id not in self.files or not isinstance(self.files[frame_id], str):
            return None
        if frame_id not in self._cache:
            im = cv2.imread(str(self.dir / self.files[frame_id]), cv2.IMREAD_UNCHANGED)
            self._cache[frame_id] = None if im is None else im.astype(np.float32) * self.scale
        return self._cache[frame_id]

    @staticmethod
    def sample(depth: np.ndarray, pts: np.ndarray, r: int = 2) -> float | None:
        """Median depth over small windows around the given pixels (0 = no data)."""
        h, w = depth.shape
        vals = []
        for x, y in np.asarray(pts).reshape(-1, 2):
            xi, yi = int(round(x)), int(round(y))
            win = depth[max(0, yi - r):min(h, yi + r + 1), max(0, xi - r):min(w, xi + r + 1)]
            win = win[win > 0]
            if win.size:
                vals.append(float(np.median(win)))
        return float(np.median(vals)) if vals else None


def floor_point(x: float, y: float, heading: float, u: float, z: float, width: int, hfov_deg: float,
                v: float | None = None, pitch: float = 0.0, height_px: int | None = None):
    """Camera pixel (u, v) at optical-axis depth z -> floor-plan point and horizontal range.

    pitch: camera tilt below the horizon (rad). For a tilted camera the point's forward distance
    on the floor is Z cos(pitch) - Y sin(pitch), with Y the camera's downward coordinate."""
    f = focal_px(width, hfov_deg)
    lateral = (u - width / 2) * z / f                     # metres to the right of the optical axis
    forward = z
    if pitch and v is not None and height_px is not None and math.isfinite(pitch):
        Y = (v - height_px / 2) * z / f
        forward = z * math.cos(pitch) - Y * math.sin(pitch)
    fwd = np.array([math.cos(heading), math.sin(heading)])
    right = np.array([math.cos(heading - math.pi / 2), math.sin(heading - math.pi / 2)])
    p = np.array([x, y]) + forward * fwd + lateral * right
    return float(p[0]), float(p[1]), float(math.hypot(forward, lateral))


# ------------------------------------------------------------------ building

def detections_from_result(frames: pd.DataFrame, result, hfov_deg: float, depth: DepthReader | None = None,
                           min_inliers: int = 12, depth_range=(0.3, 6.0)) -> list[Detection]:
    """Every verified frame of a query becomes a Detection."""
    f = frames.set_index("frame_id")
    out = []
    for fid, v in (result.verification or {}).items():
        if v.inliers < min_inliers or fid not in f.index or not np.isfinite(f.loc[fid, "heading"]):
            continue
        r = f.loc[fid]
        width = int(r["width"]) if "width" in r and np.isfinite(r.get("width", np.nan)) else None
        if width is None:
            raise ValueError("frames need a 'width' column (image width in px)")
        det = Detection(int(fid), float(r["t"]), float(r["x"]), float(r["y"]), float(r["heading"]),
                        float(np.median(v.frame_pts[:, 0])), float(np.median(v.frame_pts[:, 1])), width, int(v.inliers))
        if depth is not None:
            dm = depth(int(fid))
            if dm is not None:
                sx = dm.shape[1] / width                    # depth may be stored at another resolution
                z = DepthReader.sample(dm, v.frame_pts * sx)
                if z is not None and depth_range[0] <= z <= depth_range[1]:
                    pitch = float(r["pitch"]) if "pitch" in r and np.isfinite(r.get("pitch", np.nan)) else 0.0
                    hpx = int(r["height_px"]) if "height_px" in r and np.isfinite(r.get("height_px", np.nan)) else None
                    det.px, det.py, det.range_m = floor_point(det.x, det.y, det.heading, det.u, z, width, hfov_deg,
                                                              det.v, pitch, hpx)
                    det.size_m = float(np.ptp(v.frame_pts[:, 0]) * z / focal_px(width, hfov_deg))
        out.append(det)
    return sorted(out, key=lambda d: d.t)


def split_tracks(dets: list[Detection], max_gap_s: float) -> list[list[Detection]]:
    tracks: list[list[Detection]] = []
    for d in dets:
        if tracks and d.t - tracks[-1][-1].t <= max_gap_s:
            tracks[-1].append(d)
        else:
            tracks.append([d])
    return tracks


def _wmedian(vals: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(vals)
    c = np.cumsum(w[o])
    return float(vals[o][np.searchsorted(c, c[-1] / 2)])


def fit_position(dets: list[Detection], hfov_deg: float) -> tuple[float, float, str]:
    """Depth points if there are any (weighted median), else crossing rays."""
    dd = [d for d in dets if d.px is not None]
    if dd:
        w = np.array([d.inliers for d in dd], float)
        return _wmedian(np.array([d.px for d in dd]), w), _wmedian(np.array([d.py for d in dd]), w), "depth"
    tri = triangulate(np.array([[d.x, d.y] for d in dets]),
                      np.array([pixel_bearing(d.u, d.width, hfov_deg, d.heading) for d in dets]),
                      np.array([d.inliers for d in dets], float))
    return tri["x"], tri["y"], tri["method"]


def _ray_distance(px: float, py: float, dets: list[Detection], hfov_deg: float) -> float:
    """Median distance from a point to the viewing rays of some detections (inf if behind the camera)."""
    ds = []
    for d in dets:
        th = pixel_bearing(d.u, d.width, hfov_deg, d.heading)
        v = np.array([px - d.x, py - d.y]); u = np.array([math.cos(th), math.sin(th)])
        t = float(v @ u)
        ds.append(float(np.linalg.norm(v - t * u)) if t > 0.2 else math.inf)
    return float(np.median(ds))


def _gate(a_dets: list[Detection], a_size: float, b_dets: list[Detection], b_size: float, ax: float, ay: float,
          bx: float, by: float, p: ObjectMapParams) -> float:
    """Largest distance at which two position estimates can still be the same object: the base
    radius, the objects' size, and how far a heading error moves points seen from that range."""
    def rng(dets, x, y):
        return float(np.median([math.hypot(d.x - x, d.y - y) for d in dets]))
    sig = math.radians(p.heading_sigma_deg)
    head = 2 * sig * math.hypot(rng(a_dets, ax, ay), rng(b_dets, bx, by))
    return max(math.hypot(p.assoc_radius_m, head), p.size_merge * (a_size + b_size))


def build_placements(dets: list[Detection], hfov_deg: float, p: ObjectMapParams) -> list[Placement]:
    placements: list[Placement] = []
    for tr in split_tracks(dets, p.max_gap_s):
        x, y, method = fit_position(tr, hfov_deg)
        best, best_d = None, math.inf
        for pl in placements:
            if method == "ray" or pl.method == "ray":
                # weak geometry on one side: does the joint fit hold together?
                jx, jy, jm = fit_position(pl.detections + tr, hfov_deg)
                if jm == "ray":
                    continue
                d = max(_ray_distance(jx, jy, tr, hfov_deg), _ray_distance(jx, jy, pl.detections, hfov_deg))
                r = float(np.median([math.hypot(q.x - jx, q.y - jy) for q in pl.detections + tr]))
                ok = d < max(p.ray_assoc_m, 2 * math.radians(p.heading_sigma_deg) * r)
            else:
                d = math.hypot(x - pl.x, y - pl.y)
                tsz = [q.size_m for q in tr if q.size_m is not None]
                lim = _gate(tr, float(np.median(tsz)) if tsz else 0.0, pl.detections, pl.size_m, x, y, pl.x, pl.y, p)
                ok = d < lim
            if ok and d < best_d:
                best, best_d = pl, d
        if best is None:
            placements.append(Placement(len(placements), x, y, method, list(tr), tracks=1))
        else:
            best.detections += tr
            best.tracks += 1
            best.x, best.y, best.method = fit_position(best.detections, hfov_deg)
    # final pass: placements that ended up overlapping (one object seen from two sides, partial views)
    merged = True
    while merged:
        merged = False
        for i in range(len(placements)):
            for j in range(i + 1, len(placements)):
                a, b = placements[i], placements[j]
                if "ray" in (a.method, b.method):
                    continue
                lim = _gate(a.detections, a.size_m, b.detections, b.size_m, a.x, a.y, b.x, b.y, p)
                if math.hypot(a.x - b.x, a.y - b.y) < lim:
                    a.detections += b.detections
                    a.tracks += b.tracks
                    a.x, a.y, a.method = fit_position(a.detections, hfov_deg)
                    placements.pop(j)
                    merged = True
                    break
            if merged:
                break
    for k, pl in enumerate(placements):
        pl.id = k
    return placements


def check_vacated(pl: Placement, frames: pd.DataFrame, hfov_deg: float, p: ObjectMapParams,
                  verify_fn=None, depth: DepthReader | None = None) -> None:
    """Is the object still at this placement?

    A "look" is a frame from roughly where the robot stood when it DID
    recognise the object (similar direction and distance), with the placement
    inside the image and, when there is depth, nothing in the way. Every look
    is verified with the query's keypoints. While the object was being seen,
    the fraction of looks that recognised it estimates how reliable a look is
    (r, with a +1/+2 prior). After the last detection, k empty looks in a row
    would happen with probability (1 - r)^k if it were still there; when that
    is below `miss_prob` (and k >= `min_empty_views`) the placement is vacated.
    Looks within one pass of the robot are not independent (same light, same
    angle, same blur), so each pass counts for at most `max_looks_per_pass`
    looks. A lighting change that stops recognition for a whole pass can still
    look like an empty placement; more passes (more walks) are the remedy."""
    half = math.radians(hfov_deg / 2 - p.fov_margin_deg)
    vps = [(math.atan2(d.y - pl.y, d.x - pl.x), math.hypot(d.x - pl.x, d.y - pl.y)) for d in pl.detections]
    cos_lim = math.cos(math.radians(p.view_angle_deg))
    det_ids = {d.frame_id for d in pl.detections}
    looks = []
    z_beyond: dict[int, float | None] = {}
    for r in frames[frames["heading"].notna()].itertuples():
        dx, dy = pl.x - r.x, pl.y - r.y
        dist = math.hypot(dx, dy)
        if dist < 0.4:
            continue
        back = math.atan2(-dy, -dx)                  # direction object -> robot
        if not any(math.cos(back - a) >= cos_lim and abs(dist - rr) <= p.view_range_rel * rr + 0.3 for a, rr in vps):
            continue
        rel = math.atan2(dy, dx) - r.heading
        rel = math.atan2(math.sin(rel), math.cos(rel))
        if abs(rel) > half:
            continue
        z_seen = None
        if depth is not None and r.frame_id not in det_ids:
            dm = depth(int(r.frame_id))
            if dm is not None:                       # line of sight: nothing much closer in that direction
                width = int(r.width)
                u = width / 2 - math.tan(rel) * focal_px(width, hfov_deg)
                v_med = float(np.nanmedian([d.v for d in pl.detections]))
                sx = dm.shape[1] / width
                z = DepthReader.sample(dm, np.array([[u * sx, v_med * sx]]), r=3)
                pitch = float(getattr(r, "pitch", 0.0) or 0.0)
                pitch = pitch if math.isfinite(pitch) else 0.0
                if z is None or z < dist * math.cos(rel) * math.cos(pitch) - p.occlusion_tol_m:
                    continue
                z_seen = z - dist * math.cos(rel) * math.cos(pitch)     # >0: depth sees beyond the spot
        looks.append((int(r.frame_id), float(r.t)))
        z_beyond[int(r.frame_id)] = z_seen
    if not looks:
        return
    inl = verify_fn([f for f, _ in looks]) if verify_fn is not None else {f: (p.min_inliers if f in det_ids else 0)
                                                                         for f, _ in looks}
    for f in det_ids:
        inl[f] = max(inl.get(f, 0), p.min_inliers)
    hit = {f: inl.get(f, 0) >= p.min_inliers for f, _ in looks}
    last = max([t for f, t in looks if hit[f]] + [pl.last_t])
    before = [f for f, t in looks if t <= last]
    after = [(f, t) for f, t in looks if t > last]
    hits = sum(hit[f] for f in before)
    pl.looks = len(before)
    pl.hit_rate = (hits + 1) / (len(before) + 2)
    pl.empty_views = len(after)
    k_eff, run, prev = 0, 0, None                    # effective number of independent empty looks
    for _, t in after:
        if prev is not None and t - prev > p.max_gap_s:
            k_eff += min(run, p.max_looks_per_pass)
            run = 0
        run += 1
        prev = t
    k_eff += min(run, p.max_looks_per_pass)
    pl.p_miss = (1 - pl.hit_rate) ** k_eff
    # what depth saw at the spot during the empty looks
    zs = [z_beyond[f] for f, _ in after if z_beyond.get(f) is not None]
    if zs:
        free = np.mean(np.array(zs) > p.free_margin_m)
        pl.geometry = "free" if free >= 0.5 else "surface"
    if p.check_appeared:                             # the same test, run backwards from the first sighting
        first = min(t for f, t in looks if hit[f]) if any(hit.values()) else pl.first_t
        before_empty = [(f, t) for f, t in looks if t < first - p.max_gap_s and not hit[f]]
        before_hit = [f for f, t in looks if t < first - p.max_gap_s and hit[f]]
        if not before_hit:
            k_b, run, prev = 0, 0, None
            for _, t in before_empty:
                if prev is not None and t - prev > p.max_gap_s:
                    k_b += min(run, p.max_looks_per_pass); run = 0
                run += 1; prev = t
            k_b += min(run, p.max_looks_per_pass)
            pl.looks_before = len(before_empty)
            pl.p_miss_before = (1 - pl.hit_rate) ** k_b
            if len(before_empty) >= p.min_empty_views and pl.p_miss_before < p.miss_prob:
                pl.appeared_at = first
    if len(after) >= p.min_empty_views and pl.p_miss < p.miss_prob:
        # report the first empty look of a LATER pass (looks right after the last detection are the same pass)
        later = [t for _, t in after if t > last + p.max_gap_s]
        pl.vacated_at = later[0] if later else after[0][1]


def resolve_objects(name: str, placements: list[Placement], p: ObjectMapParams) -> ObjectNode:
    if not placements:
        return ObjectNode(name, "not_found", None, [], 0)
    top = max(pl.best_inliers for pl in placements)
    for pl in placements:
        pl.lookalike = pl.best_inliers < p.lookalike_rel * top
    real = sorted([pl for pl in placements if not pl.lookalike], key=lambda pl: pl.first_t)
    # interval each placement is KNOWN to be occupied: first seen -> last seen if it was later found empty,
    # otherwise -> the end of the walk. (When it was found empty only bounds when it left, so it is not used.)
    iv = [(pl.first_t, pl.last_t if pl.vacated_at is not None else math.inf) for pl in real]
    events = sorted([(a, 1) for a, _ in iv] + [(b, -1) for _, b in iv if b != math.inf])
    n = cur = 0
    for _, e in events:
        cur += e
        n = max(n, cur)
    # an old placement that was never re-checked could be a second copy or the same object moved
    ambiguous = any(pl.vacated_at is None and pl.last_t < real[-1].first_t for pl in real[:-1])
    present = [pl for pl in real if pl.vacated_at is None]
    if n >= 2 and not ambiguous:
        status = "multiple"
    elif len(real) >= 2:
        status = "moved"
    elif present:
        status = "appeared" if p.check_appeared and present[0].appeared_at is not None else "present"
    else:
        status = "removed"
        if p.depth_confirms_removal and real[0].geometry == "surface":
            status = "uncertain"                     # not recognised again, but something is still at the spot
    current = max(present, key=lambda pl: pl.last_t) if present else None
    return ObjectNode(name, status, current, placements, max(1, n) if not ambiguous else 1, ambiguous)


def build_object(name: str, frames: pd.DataFrame, result, hfov_deg: float, bank=None,
                 depth: DepthReader | None = None, params: ObjectMapParams | None = None) -> ObjectNode:
    """One query result -> one object node (with every placement and its history).

    `frames` needs frame_id, t, x, y, heading, width. With `bank` (which holds
    the RootSIFT features of every frame) candidate empty views are verified
    with the query's own keypoints before a placement is called vacated."""
    p = params or ObjectMapParams()
    dets = detections_from_result(frames, result, hfov_deg, depth, p.min_inliers, (p.depth_min_m, p.depth_max_m))
    pls = build_placements(dets, hfov_deg, p)
    verify_fn = None
    if bank is not None and bank.local is not None and result.q_local is not None:
        from .verify import VerifyParams, verify_frames
        vp = VerifyParams(min_inliers=p.min_inliers)

        def verify_fn(fids):
            known = {f: result.verification[f].inliers for f in fids if f in result.verification}
            todo = [f for f in fids if f not in known]
            got = verify_frames(result.q_local[0], result.q_local[1], bank.local, todo, vp) if todo else {}
            return {**known, **{k: v.inliers for k, v in got.items()}}
    for pl in pls:
        check_vacated(pl, frames, hfov_deg, p, verify_fn, depth)
    return resolve_objects(name, pls, p)


def frames_for_map(bank) -> pd.DataFrame:
    """Bank frames with the image width the detections were measured in."""
    fr = bank.frames.copy()
    if "width" not in fr.columns:
        if bank.local is not None:
            fr["width"] = [bank.local.get(int(f))[2][1] for f in fr["frame_id"]]
            fr["height_px"] = [bank.local.get(int(f))[2][0] for f in fr["frame_id"]]
        else:
            fr["width"] = bank.camera.get("width")
            fr["height_px"] = bank.camera.get("height")
    return fr
