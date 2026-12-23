"""Unit tests: run with `pytest`. Model tests use random weights (no download)."""

import math

import cv2
import numpy as np
import pandas as pd
import pytest

from objmem.evaluate import average_precision, score_query, true_last_run
from objmem.features import ClassicalExtractor, box_to_cells, l2n, parse_extractor_arg, pool_boxes
from objmem.poses import (colmap_to_poses, fit_similarity_2d, interpolate_keyframes, quat_to_rotmat,
                          read_colmap_images_txt)
from objmem.query import find_sightings, smooth_scores
from objmem.regions import nms, tile_boxes
from objmem.vsa import HDEncoder, bundle, random_bipolar


# ---------------------------------------------------------------- poses

def test_keyframe_interpolation_is_linear_in_time():
    frames = pd.DataFrame({"frame_id": range(5), "t": [0, 1, 2, 3, 4.0]})
    kf = pd.DataFrame({"frame_id": [0, 4], "x": [0.0, 4.0], "y": [1.0, 1.0]})
    p = interpolate_keyframes(frames, kf)
    assert np.allclose(p["x"], [0, 1, 2, 3, 4])
    assert np.allclose(p["y"], 1)
    assert np.allclose(p["heading"], 0)  # moving along +x


def test_keyframes_by_time_and_clamping():
    frames = pd.DataFrame({"frame_id": range(4), "t": [0, 1, 2, 3.0]})
    kf = pd.DataFrame({"t": [1.0, 2.0], "x": [0.0, 2.0], "y": [0.0, 2.0]})
    p = interpolate_keyframes(frames, kf)
    assert np.allclose(p["x"], [0, 0, 2, 2])  # held at the ends, no extrapolation


def test_similarity_recovers_transform_with_and_without_reflection():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(10, 2))
    th = 0.7
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    for M in (R, R @ np.diag([1, -1])):
        dst = 2.5 * src @ M.T + np.array([3.0, -1.0])
        tf = fit_similarity_2d(src, dst)
        assert tf.rmse < 1e-9
        assert np.allclose(tf.scale, 2.5)
        assert np.allclose(tf.apply(src), dst)


def _rotmat_to_quat(R):
    w = math.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)


def test_colmap_parse_and_alignment(tmp_path):
    # ground truth floor path; camera at height 1.2, looking along +x of the floor
    n = 12
    floor = np.stack([np.linspace(0, 5, n), np.sin(np.linspace(0, 3, n))], 1)
    lines = ["# Image list with two lines of data per image:"]
    for i, (x, y) in enumerate(floor):
        # world-to-camera: camera looks along world +x (camera z = world x)
        R_cw = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)   # rows: camera x, y, z in world
        C = np.array([x, y, 1.2]) * 0.3 + np.array([10, 20, 30])       # arbitrary SfM scale/offset
        t = -R_cw @ C
        qw, qx, qy, qz = _rotmat_to_quat(R_cw)
        assert np.allclose(quat_to_rotmat(qw, qx, qy, qz), R_cw, atol=1e-9)
        lines.append(f"{i + 1} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 {i:06d}.jpg")
        lines.append("")
    (tmp_path / "images.txt").write_text("\n".join(lines))
    cm = read_colmap_images_txt(tmp_path / "images.txt")
    assert len(cm) == n
    frames = pd.DataFrame({"frame_id": range(n), "file": [f"frames/{i:06d}.jpg" for i in range(n)],
                           "t": np.arange(n, dtype=float)})
    ctrl = pd.DataFrame({"frame_id": [0, 5, 11], "x": floor[[0, 5, 11], 0], "y": floor[[0, 5, 11], 1]})
    poses, tf = colmap_to_poses(frames, cm, ctrl)
    assert tf.rmse < 1e-6
    assert np.allclose(poses[["x", "y"]].to_numpy(), floor, atol=1e-6)
    assert np.allclose(np.cos(poses["heading"]), 1, atol=1e-6)  # looking along +x


# ---------------------------------------------------------------- regions

def test_tiles_cover_whole_image():
    w, h = 320, 240
    boxes = np.array(tile_boxes(w, h, (0.5, 0.33), 0.5))
    cover = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in boxes.astype(int):
        cover[y0:y1, x0:x1] = True
    assert cover.all()
    assert (boxes[:, 2] <= w).all() and (boxes[:, 3] <= h).all()


def test_nms_keeps_best_and_removes_overlaps():
    b = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
    keep = nms(b, np.array([0.9, 0.8, 0.5]), 0.5)
    assert keep.tolist() == [0, 2]


# ---------------------------------------------------------------- features

def test_classical_is_normalised_and_self_similar():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    ex = ClassicalExtractor()
    v = ex.embed([img, img])
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert v[0] @ v[1] > 0.9999
    other = ex.embed([np.full_like(img, 30)])[0]
    assert v[0] @ other < 0.99


def test_box_pooling_full_box_equals_mean():
    grid = np.random.default_rng(0).normal(size=(4, 6, 8))
    (full,) = pool_boxes(grid, (40, 60), [(0, 0, 60, 40)])
    assert np.allclose(full, grid.reshape(-1, 8).mean(0))
    assert box_to_cells((0, 0, 1, 1), (40, 60), (4, 6)) == (0, 1, 0, 1)  # at least one cell


def test_parse_extractor_arg():
    cfg = parse_extractor_arg("dinov2:model_name=facebook/dinov2-base,image_size=280,pretrained=false")
    assert cfg == {"name": "dinov2", "model_name": "facebook/dinov2-base", "image_size": 280, "pretrained": False}


def test_owlv2_box_conversion_uses_padded_square():
    from objmem.regions import OwlV2Proposer
    p = OwlV2Proposer.__new__(OwlV2Proposer)
    p.top_k, p.min_side_frac, p.max_area_frac, p.iou_thr = 10, 0.0, 1.0, 0.5
    # image 100 (h) x 200 (w): padded square side 200. A box centred at (0.5, 0.25) of size 0.2 x 0.1
    boxes = p.boxes_from_raw(np.array([1.0]), np.array([[0.5, 0.25, 0.2, 0.1]]), (100, 200))
    assert np.allclose(boxes[0], (80, 40, 120, 60))


# ---------------------------------------------------------------- query

def _scores(ts, ss):
    return pd.DataFrame({"frame_id": range(len(ts)), "t": ts, "score": ss, "x": ts, "y": 0.0})


def test_sightings_grouping_and_last_seen():
    sc = _scores([0, 1, 2, 3, 10, 11, 20], [0.9, 0.95, 0.1, 0.92, 0.1, 0.91, 0.2])
    s = find_sightings(sc, 0.9, max_gap_s=2.0)
    assert [x["frame_ids"] for x in s] == [[0, 1, 3], [5]]
    assert s[-1]["frame_id"] == 5 and s[0]["frame_id"] == 1  # best frame within each sighting


def test_smoothing_removes_single_frame_spike_only():
    x = np.array([0, 0, 1, 0, 0, 1, 1, 1, 0, 0], float)
    y = smooth_scores(x, 3)
    assert y[2] == 0 and (y[5:8] == 1).all()


# ---------------------------------------------------------------- evaluate

def test_average_precision():
    assert average_precision(np.array([1, 2, 3, 4]), {1, 3}) == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert average_precision(np.array([5, 6]), {1}) == 0.0


def test_score_query_last_seen_and_error():
    frames = pd.DataFrame({"frame_id": range(6), "t": [0, 1, 2, 10, 11, 12.0], "x": [0, 1, 2, 5, 6, 7.0], "y": 0.0})
    vis = {1, 4}
    gt = true_last_run(frames, vis, 2.0)
    assert gt["frame_id"].tolist() == [4]
    sc = frames.assign(score=[0.1, 0.9, 0.2, 0.1, 0.8, 0.1])
    s = find_sightings(sc, 0.75, 2.0)
    m = score_query(sc, s, vis, frames, gt, (6.0, 1.0), 1.0)
    assert m["R@1"] == 1 and m["last_ok"] == 1 and m["robot_err_m"] == 0 and m["object_err_m"] == pytest.approx(1.0)
    s_wrong = find_sightings(sc.assign(score=[0.1, 0.9, 0.2, 0.1, 0.1, 0.1]), 0.75, 2.0)
    m2 = score_query(sc, s_wrong, vis, frames, gt, None, 1.0)
    assert m2["last_ok"] == 0 and m2["robot_err_m"] == pytest.approx(5.0)


# ---------------------------------------------------------------- vsa

def test_sign_projection_preserves_angle():
    rng = np.random.default_rng(1)
    a = l2n(rng.normal(size=64)); b = l2n(a + 0.5 * l2n(rng.normal(size=64)))
    enc = HDEncoder(64, 20000, seed=0)
    ha, hb = enc.encode(a)[0].astype(int), enc.encode(b)[0].astype(int)
    expected = 1 - 2 * math.acos(float(a @ b)) / math.pi
    assert abs(ha @ hb / 20000 - expected) < 0.03


def test_bind_unbind_and_bundle():
    D = 10000
    items = random_bipolar(5, D, 1).astype(int)
    places = random_bipolar(5, D, 2).astype(int)
    M = (items * places).sum(0)
    u = M * items[3]                       # unbind with item 3
    sims = places @ u / D
    assert np.argmax(sims) == 3
    tie = random_bipolar(1, D, 3)[0]
    b = bundle(items[:3], tie).astype(int)
    assert (items[:3] @ b / D > 0.3).all() and abs(items[4] @ b / D) < 0.05


# ---------------------------------------------------------------- frames

def test_extract_frames_from_video(tmp_path):
    from objmem.frames import extract_frames
    vid = tmp_path / "walk.avi"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(30):  # 3 s at 10 fps
        vw.write(np.full((48, 64, 3), i * 8, np.uint8))
    vw.release()
    df = extract_frames(vid, tmp_path / "ds", fps=2.0)
    assert 5 <= len(df) <= 7
    assert np.all(np.diff(df["t"]) > 0.4)
    assert (tmp_path / "ds" / df["file"].iloc[0]).exists()
