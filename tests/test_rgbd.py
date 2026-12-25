"""RGB-D odometry and joining two walks, on a small rendered walk with a known path."""

import json
import math

import cv2
import numpy as np
import pandas as pd
import pytest

from objmem.rgbd_odometry import align_2d, apply_transform, relocalise_walk, run_vo
from objmem.synthetic import Scene, render, render_depth

W, H, HFOV = 320, 240, 70.0


@pytest.fixture(scope="module")
def walk(tmp_path_factory):
    """40 frames along the south corridor of lab 0, turning the head gently, 10 cm apart."""
    d = tmp_path_factory.mktemp("walk")
    (d / "frames").mkdir(); (d / "depth").mkdir()
    sc = Scene(0)
    panels = sc.panels("lap1")
    rows, gt = [], []
    for i in range(40):
        x, y = 1.5 + 0.1 * i, 1.4
        h = 0.25 * math.sin(i / 6)
        img = render(sc, panels, x, y, h, size=(W, H), hfov_deg=HFOV, rng=np.random.default_rng(i))
        dep = render_depth(sc, panels, x, y, h, size=(W, H), hfov_deg=HFOV)
        cv2.imwrite(str(d / f"frames/{i:06d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(d / f"depth/{i:06d}.png"), np.round(np.nan_to_num(dep, posinf=0) * 1000).astype(np.uint16))
        rows.append({"frame_id": i, "file": f"frames/{i:06d}.jpg", "depth_file": f"depth/{i:06d}.png", "t": i * 0.1})
        gt.append({"frame_id": i, "x": x, "y": y, "heading": h, "pitch": 0.0})
    pd.DataFrame(rows).to_csv(d / "frames.csv", index=False)
    (d / "camera.json").write_text(json.dumps({"width": W, "height": H, "hfov_deg": HFOV, "depth_scale": 0.001}))
    return d, pd.DataFrame(gt)


def _err(est: pd.DataFrame, gt: pd.DataFrame):
    yaw, t, rms = align_2d(est[["x", "y"]].to_numpy(), gt[["x", "y"]].to_numpy())
    dh = np.degrees(np.abs(np.angle(np.exp(1j * (est["heading"].to_numpy() + yaw - gt["heading"].to_numpy())))))
    return rms, dh.mean()


def test_vo_follows_the_path(walk):
    d, gt = walk
    vo = run_vo(d, verbose=False)
    rms, dh = _err(vo, gt)
    assert vo["vo_ok"].mean() == 1.0
    assert rms < 0.03 and dh < 1.0                       # 3.9 m walked
    length = np.hypot(*np.diff(vo[["x", "y"]].to_numpy(), axis=0).T).sum()
    assert length == pytest.approx(3.9, rel=0.03)        # metric scale from depth


def test_heading_prior_is_used(walk):
    d, gt = walk
    prior = gt["heading"].to_numpy() + 0.7                # any constant offset
    vo = run_vo(d, verbose=False, heading_prior=prior)
    rms, dh = _err(vo, gt)
    assert rms < 0.03 and dh < 1.0                       # (the residual comes from the fit used to compare)


def test_relocalise_recovers_a_known_offset(walk):
    d, gt = walk
    tf_true = {"x": 0.8, "y": -0.4, "yaw": math.radians(30)}
    inv = {"yaw": -tf_true["yaw"]}
    c, s = math.cos(inv["yaw"]), math.sin(inv["yaw"])
    X, Y = gt["x"] - tf_true["x"], gt["y"] - tf_true["y"]
    b = gt.assign(x=c * X - s * Y, y=s * X + c * Y, heading=gt["heading"] + inv["yaw"])   # walk B's own frame
    tf = relocalise_walk(d, gt, d, b, step_b=3, min_inliers=25, verbose=False)
    assert tf["x"] == pytest.approx(0.8, abs=0.03) and tf["y"] == pytest.approx(-0.4, abs=0.03)
    assert math.degrees(tf["yaw"]) == pytest.approx(30, abs=0.5)
    back = apply_transform(b, tf)
    assert np.abs(back["x"] - gt["x"]).max() < 0.05


def test_memory_cache_gives_identical_vectors(walk, tmp_path):
    from objmem.features import make_extractor
    from objmem.memory import MemoryBank
    d, gt = walk
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "frames").symlink_to(d / "frames")
    pd.read_csv(d / "frames.csv").iloc[:6].to_csv(ds / "frames.csv", index=False)
    gt.iloc[:6].to_csv(ds / "poses.csv", index=False)
    ex = make_extractor({"name": "classical"})
    a = MemoryBank.build(ds, ex, mode="both", verbose=False, cache_dir=tmp_path / "cache")
    b = MemoryBank.build(ds, ex, mode="both", verbose=False, cache_dir=tmp_path / "cache")   # all from cache
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 6
    assert np.allclose(a.vectors, b.vectors) and a.entries.equals(b.entries)
