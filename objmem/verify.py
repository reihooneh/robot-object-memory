"""Geometric verification: is it really the same object?

Global descriptors say "these look alike". A look-alike red bin can score as
high as the toolbox. Geometric verification asks a stricter question: can
many distinctive keypoints of the query photo be mapped onto the frame by ONE
consistent geometric transformation? A different object (or a random patch of
wall) almost never can.

Steps (classic, well understood, no training):
1. RootSIFT keypoints (Lowe 2004; Arandjelovic & Zisserman 2012) for every
   memory frame, computed once when the memory is built.
2. For a query: nearest-neighbour matching with Lowe's ratio test.
3. A homography fitted with MAGSAC++ (a robust RANSAC variant; Barath et al.,
   2020). A homography is exact for flat things (labels, posters, the front of
   a toolbox) and a good local approximation for a box seen from the front.
4. Sanity checks reject degenerate fits (all inliers on a line or a tiny spot,
   or an implausible scale/flip).
The number of inliers is the verification score. Frames with at least
`min_inliers` inliers are "verified sightings".

The inliers also tell us WHERE in the frame the object is, which is used to
triangulate the object's position on the floor plan (localise.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .imageio import resize_max_side


@dataclass
class VerifyParams:
    shortlist: int = 40            # always verify the top-N frames by global score
    loose_rel: float = 0.5         # ... and every frame scoring >= loose_rel * best (capped below)
    max_candidates: int = 200
    ratio: float = 0.8             # Lowe's ratio test
    reproj_px: float = 6.0         # RANSAC inlier threshold (pixels, frame resolution)
    min_inliers: int = 12          # verified sighting threshold
    verify_all: bool = False       # verify every frame (slow, most thorough)


class LocalFeatures:
    """RootSIFT keypoints + descriptors."""

    def __init__(self, nfeatures: int = 1500, max_side: int = 640, contrast_threshold: float = 0.02,
                 clahe: bool = True):
        self.nfeatures, self.max_side = nfeatures, max_side
        # CLAHE (local contrast normalisation) before detection keeps keypoints
        # when the lights are dimmer than during the walk
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None
        # a lower contrast threshold than OpenCV's 0.04 keeps more keypoints on
        # low-texture indoor surfaces
        self.sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=contrast_threshold)

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns points [N, 2] in the INPUT image's pixel coordinates and
        RootSIFT descriptors [N, 128] float32."""
        h = rgb.shape[0]
        small = resize_max_side(rgb, self.max_side)
        s = h / small.shape[0]
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        if self.clahe is not None:
            gray = self.clahe.apply(gray)
        kps, desc = self.sift.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        desc = desc / (np.abs(desc).sum(1, keepdims=True) + 1e-7)
        desc = np.sqrt(desc).astype(np.float32)              # RootSIFT (Hellinger)
        pts = np.array([k.pt for k in kps], np.float32) * s
        return pts, desc


class LocalStore:
    """Keypoints of every memory frame, in one flat array with offsets."""

    def __init__(self, frame_ids, pts, desc, offsets, sizes_hw):
        self.frame_ids = np.asarray(frame_ids)
        self.pts, self.desc, self.offsets = pts, desc, offsets
        self.sizes_hw = np.asarray(sizes_hw)
        self.index = {int(f): i for i, f in enumerate(self.frame_ids)}

    @classmethod
    def build(cls, items: list[tuple[int, np.ndarray, np.ndarray, tuple[int, int]]]) -> "LocalStore":
        fids = [i[0] for i in items]
        counts = [len(i[1]) for i in items]
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        pts = np.concatenate([i[1] for i in items]) if items else np.zeros((0, 2), np.float32)
        desc = np.concatenate([i[2] for i in items]) if items else np.zeros((0, 128), np.float32)
        return cls(fids, pts, desc, offsets, [i[3] for i in items])

    def get(self, frame_id: int):
        i = self.index[int(frame_id)]
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.pts[a:b], self.desc[a:b], tuple(self.sizes_hw[i])

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, frame_ids=self.frame_ids, pts=self.pts.astype(np.float32),
                            desc=self.desc.astype(np.float16), offsets=self.offsets, sizes_hw=self.sizes_hw)

    @classmethod
    def load(cls, path: str | Path) -> "LocalStore":
        z = np.load(path)
        return cls(z["frame_ids"], z["pts"], z["desc"].astype(np.float32), z["offsets"], z["sizes_hw"])

    def nbytes(self) -> int:
        return int(self.pts.size * 4 + self.desc.size * 2)


@dataclass
class Verification:
    inliers: int
    H: np.ndarray | None
    frame_pts: np.ndarray        # inlier keypoints in the frame
    box: tuple | None            # bounding box of inliers in the frame (x0, y0, x1, y1)


_matcher = cv2.BFMatcher(cv2.NORM_L2)


def verify_pair(q_pts, q_desc, f_pts, f_desc, frame_hw, p: VerifyParams) -> Verification:
    empty = Verification(0, None, np.zeros((0, 2), np.float32), None)
    if len(q_pts) < 4 or len(f_pts) < 4:
        return empty
    knn = _matcher.knnMatch(q_desc, f_desc, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < p.ratio * m[1].distance]
    if len(good) < 4:
        return empty
    # one query keypoint per frame keypoint (keep the best)
    best: dict[int, cv2.DMatch] = {}
    for m in good:
        if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
            best[m.trainIdx] = m
    good = list(best.values())
    if len(good) < 4:
        return empty
    src = q_pts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
    dst = f_pts[[m.trainIdx for m in good]].reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, p.reproj_px, maxIters=2000, confidence=0.999)
    if H is None or mask is None:
        return empty
    inl = mask.ravel().astype(bool)
    fp = dst.reshape(-1, 2)[inl]
    if not _plausible(H, fp, frame_hw):
        return empty
    box = (float(fp[:, 0].min()), float(fp[:, 1].min()), float(fp[:, 0].max()), float(fp[:, 1].max()))
    return Verification(int(inl.sum()), H, fp, box)


def _plausible(H: np.ndarray, frame_pts: np.ndarray, frame_hw) -> bool:
    """Reject degenerate or physically implausible homographies."""
    if len(frame_pts) < 4:
        return False
    A = H[:2, :2] / H[2, 2] if abs(H[2, 2]) > 1e-12 else H[:2, :2]
    det = np.linalg.det(A)
    if det <= 0 or not (1e-3 < det < 1e3):     # a mirror image or absurd scale change
        return False
    sv = np.linalg.svd(A, compute_uv=False)
    if sv[0] / max(sv[1], 1e-9) > 8:            # extreme shear/stretch
        return False
    h, w = frame_hw
    spread = frame_pts.std(0)
    if spread.min() < 0.005 * min(h, w):        # inliers on a line or in one spot
        return False
    return True


def verify_frames(q_pts, q_desc, store: LocalStore, frame_ids, p: VerifyParams) -> dict[int, Verification]:
    out = {}
    for fid in frame_ids:
        f_pts, f_desc, hw = store.get(fid)
        out[int(fid)] = verify_pair(q_pts, q_desc, f_pts, f_desc, hw, p)
    return out
