"""Turn a recorded walk (video file or folder of images) into frames.csv.

frames.csv columns
------------------
frame_id   0..N-1, in time order
file       image path relative to the dataset folder
t          seconds since the start of the recording
sharpness  variance of the Laplacian (higher = sharper)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd

from .imageio import read_rgb, resize_max_side, sharpness, write_rgb

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_frames(
    video: str | Path,
    out_dir: str | Path,
    fps: float = 3.0,
    max_side: int = 640,
    min_sharpness: float | None = None,
) -> pd.DataFrame:
    """Sample a video at `fps` frames per second and save JPEGs.

    Frames are taken at the source frame closest to each sample time, so the
    timestamps stay correct for variable-frame-rate phone videos. OpenCV applies
    the phone's rotation metadata automatically.

    If `min_sharpness` is given, blurry frames below it are skipped (their time
    slot is simply missing; frame_id stays consecutive).
    """
    video, out_dir = Path(video), Path(out_dir)
    img_dir = out_dir / "frames"
    img_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video}")

    rows, next_t, src_idx = [], 0.0, 0
    period = 1.0 / fps
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        src_idx += 1
        if t + 1e-6 < next_t:
            continue
        next_t += period
        while next_t <= t:  # catch up after dropped frames
            next_t += period
        rgb = resize_max_side(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), max_side)
        sharp = sharpness(rgb)
        if min_sharpness is not None and sharp < min_sharpness:
            continue
        fid = len(rows)
        rel = Path("frames") / f"{fid:06d}.jpg"
        write_rgb(out_dir / rel, rgb)
        rows.append({"frame_id": fid, "file": rel.as_posix(), "t": round(t, 4), "sharpness": round(sharp, 1)})
    cap.release()

    if not rows:
        raise RuntimeError(f"No frames extracted from {video}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "frames.csv", index=False)
    return df


def frames_from_folder(
    image_dir: str | Path,
    out_dir: str | Path,
    fps: float | None = None,
) -> pd.DataFrame:
    """Index a folder of already-extracted images (sorted by file name).

    If the images have no timing information, pass the capture rate as `fps`
    (t = index / fps). Images are referenced in place, not copied.
    """
    image_dir, out_dir = Path(image_dir), Path(out_dir)
    files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"No images in {image_dir}")
    rows = []
    for i, p in enumerate(files):
        rgb = read_rgb(p)
        try:
            rel = p.resolve().relative_to(out_dir.resolve()).as_posix()
        except ValueError:
            rel = str(p.resolve())
        rows.append({
            "frame_id": i,
            "file": rel,
            "t": round(i / fps, 4) if fps else float(i),
            "sharpness": round(sharpness(rgb), 1),
        })
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "frames.csv", index=False)
    return df


def load_frames(dataset_dir: str | Path) -> pd.DataFrame:
    """Load frames.csv, joining poses.csv (x, y[, heading]) if it exists."""
    dataset_dir = Path(dataset_dir)
    frames = pd.read_csv(dataset_dir / "frames.csv")
    poses_path = dataset_dir / "poses.csv"
    if poses_path.exists():
        poses = pd.read_csv(poses_path)
        keep = [c for c in ("frame_id", "x", "y", "heading") if c in poses.columns]
        frames = frames.merge(poses[keep], on="frame_id", how="left")
    return frames.sort_values("t").reset_index(drop=True)


def frame_path(dataset_dir: str | Path, file: str) -> Path:
    p = Path(file)
    return p if p.is_absolute() else Path(dataset_dir) / p
