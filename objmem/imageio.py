"""Small image helpers. All images inside objmem are RGB uint8 numpy arrays."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_rgb(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Read an image file as RGB uint8. Works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if max_side is not None:
        rgb = resize_max_side(rgb, max_side)
    return rgb


def write_rgb(path: str | Path, rgb: np.ndarray, quality: int = 92) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params)
    if not ok:
        raise IOError(f"Could not encode image: {path}")
    buf.tofile(str(path))


def resize_max_side(rgb: np.ndarray, max_side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return rgb
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def crop(rgb: np.ndarray, box) -> np.ndarray:
    """Crop with an (x0, y0, x1, y1) pixel box, clipped to the image."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Empty crop {box} for image {w}x{h}")
    return rgb[y0:y1, x0:x1]


def sharpness(rgb: np.ndarray) -> float:
    """Variance of the Laplacian: low values mean a blurry frame."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
