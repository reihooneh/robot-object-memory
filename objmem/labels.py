"""Helpers for hand-labelling.

contact_sheets() writes numbered thumbnail grids (frame id + time on every
thumbnail) so you can scroll through the walk and write down, per object, the
first and last frame of every sighting into labels.csv:

    object,start_frame,end_frame
    toolbox,118,131
    toolbox,402,415

Labelling rule (write it down and keep it fixed): an object counts as visible
when a person could recognise it in the frame (roughly, at least ~3% of the
frame width and not more than half hidden).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .frames import frame_path
from .imageio import read_rgb, write_rgb


def contact_sheets(dataset_dir: str | Path, per_sheet: int = 48, cols: int = 8, thumb_w: int = 220,
                   every: int = 1) -> list[Path]:
    d = Path(dataset_dir)
    frames = pd.read_csv(d / "frames.csv").iloc[::every]
    out_dir = d / "contact_sheets"
    out_dir.mkdir(exist_ok=True)
    paths = []
    for s in range(0, len(frames), per_sheet):
        chunk = frames.iloc[s:s + per_sheet]
        thumbs = []
        for r in chunk.itertuples():
            im = read_rgb(frame_path(d, r.file))
            th = cv2.resize(im, (thumb_w, int(im.shape[0] * thumb_w / im.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.rectangle(th, (0, 0), (thumb_w, 18), (0, 0, 0), -1)
            cv2.putText(th, f"#{r.frame_id}  {r.t:.1f}s", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 0), 1, cv2.LINE_AA)
            thumbs.append(th)
        h = max(t.shape[0] for t in thumbs)
        thumbs = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in thumbs]
        while len(thumbs) % cols:
            thumbs.append(np.zeros_like(thumbs[0]))
        rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
        p = out_dir / f"sheet_{chunk['frame_id'].iloc[0]:06d}-{chunk['frame_id'].iloc[-1]:06d}.jpg"
        write_rgb(p, np.vstack(rows), quality=85)
        paths.append(p)
    template = d / "labels_template.csv"
    if not (d / "labels.csv").exists() and not template.exists():
        template.write_text("object,start_frame,end_frame\n")
    return paths
