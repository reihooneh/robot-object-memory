"""Object-level map, scene graph and recording import, checked against known answers."""

import json
import math
import subprocess

import cv2
import numpy as np
import pandas as pd
import pytest

from objmem.localise import focal_px
from objmem.objectmap import (Detection, ObjectMapParams, Placement, build_placements, check_vacated, floor_point,
                              resolve_objects)
from objmem.scenegraph import SceneGraph

HFOV, W = 70.0, 640


def det_looking_at(fid, t, robot, obj, inliers=30, depth=True, noise=0.0, rng=None):
    """A detection of `obj` from `robot`, with the object at the image centre."""
    dx, dy = obj[0] - robot[0], obj[1] - robot[1]
    h = math.atan2(dy, dx)
    d = Detection(fid, t, robot[0], robot[1], h, W / 2, 240.0, W, inliers)
    if depth:
        z = math.hypot(dx, dy) + (rng.normal(0, noise) if rng is not None else 0.0)
        d.px, d.py, d.range_m = floor_point(robot[0], robot[1], h, W / 2, z, W, HFOV)
        d.size_m = 0.5
    return d


def test_floor_point_matches_geometry():
    # camera at (1, 2) facing +y; a pixel 100 px right of centre at depth 3 m
    x, y, r = floor_point(1.0, 2.0, math.pi / 2, W / 2 + 100, 3.0, W, HFOV)
    lateral = 100 * 3.0 / focal_px(W, HFOV)
    assert x == pytest.approx(1.0 + lateral) and y == pytest.approx(5.0)
    assert r == pytest.approx(math.hypot(3.0, lateral))


def test_many_views_one_object():
    """20 views of one chair from 20 angles -> one placement, not 20."""
    rng = np.random.default_rng(0)
    obj = (4.0, 3.0)
    dets = []
    for k in range(20):
        a = 2 * math.pi * k / 20
        robot = (obj[0] + 2.5 * math.cos(a), obj[1] + 2.5 * math.sin(a))
        dets.append(det_looking_at(k, k * 5.0, robot, obj, noise=0.05, rng=rng))   # 5 s apart: 20 tracks
    pls = build_placements(dets, HFOV, ObjectMapParams())
    assert len(pls) == 1 and pls[0].tracks == 20
    assert math.hypot(pls[0].x - obj[0], pls[0].y - obj[1]) < 0.1


def test_two_objects_stay_apart():
    dets = [det_looking_at(0, 0.0, (0, 0), (3, 0)), det_looking_at(1, 10.0, (0, 0), (3, 3))]
    assert len(build_placements(dets, HFOV, ObjectMapParams())) == 2


def test_rays_only_triangulate_across_passes():
    obj = (5.0, 4.0)
    dets = [det_looking_at(i, i * 0.25, (1.0 + 0.2 * i, 1.0), obj, depth=False) for i in range(6)]
    dets += [det_looking_at(10 + i, 30 + i * 0.25, (2.0 + 0.2 * i, 1.2), obj, depth=False) for i in range(6)]
    pls = build_placements(dets, HFOV, ObjectMapParams())
    assert len(pls) == 1 and pls[0].method == "triangulated"
    assert math.hypot(pls[0].x - obj[0], pls[0].y - obj[1]) < 0.15


def _frames(path, t0=0.0, dt=0.25):
    return pd.DataFrame([{"frame_id": i, "t": t0 + i * dt, "x": x, "y": y, "heading": h, "width": W}
                         for i, (x, y, h) in enumerate(path)])


def test_vacated_needs_unlikely_misses():
    obj = (3.0, 2.0)
    # robot walks past twice, looking at the object both times
    pass1 = [(1.0 + 0.1 * i, 0.0) for i in range(10)]
    path = [(x, y, math.atan2(obj[1] - y, obj[0] - x)) for x, y in pass1] * 2
    fr = _frames(path)
    dets = [det_looking_at(i, fr.t[i], pass1[i], obj) for i in range(10)]
    pl = build_placements(dets, HFOV, ObjectMapParams())[0]
    # second pass: nothing found on any look -> vacated
    check_vacated(pl, fr, HFOV, ObjectMapParams(), verify_fn=lambda fids: {f: 0 for f in fids})
    assert pl.vacated_at is not None and pl.p_miss < 0.05
    # a detector that only finds it 1 time in 5: 10 misses in one pass are not convincing
    pl2 = build_placements([dets[0]] + [d for d in dets[5:6]], HFOV, ObjectMapParams())[0]
    check_vacated(pl2, fr, HFOV, ObjectMapParams(), verify_fn=lambda fids: {f: 0 for f in fids})
    assert pl2.hit_rate < 0.5 and pl2.vacated_at is None


def _pl(i, xy, t0, t1, vacated=None, inl=30):
    d0 = Detection(0, t0, 0, 0, 0, W / 2, 240, W, inl)
    d1 = Detection(1, t1, 0, 0, 0, W / 2, 240, W, inl)
    return Placement(i, xy[0], xy[1], "depth", [d0, d1], 1, vacated_at=vacated)


def test_status_rules():
    p = ObjectMapParams()
    assert resolve_objects("a", [_pl(0, (0, 0), 0, 10)], p).status == "present"
    assert resolve_objects("a", [_pl(0, (0, 0), 0, 10, vacated=40)], p).status == "removed"
    n = resolve_objects("a", [_pl(0, (0, 0), 0, 10, vacated=40), _pl(1, (5, 5), 50, 60)], p)
    assert n.status == "moved" and n.n_objects == 1 and n.current.x == 5
    n = resolve_objects("a", [_pl(0, (0, 0), 0, 60), _pl(1, (5, 5), 5, 55)], p)
    assert n.status == "multiple" and n.n_objects == 2
    # a weak far-away match does not count as a second object
    n = resolve_objects("a", [_pl(0, (0, 0), 0, 60), _pl(1, (5, 5), 5, 55, inl=5)], p)
    assert n.status == "present" and n.n_objects == 1
    assert resolve_objects("a", [], p).status == "not_found"


def test_scene_graph_closes_loops_and_routes():
    # two laps of a 4 m x 2 m rectangle
    pts = []
    for lap in range(2):
        for (ax, ay), (bx, by) in [((0, 0), (4, 0)), ((4, 0), (4, 2)), ((4, 2), (0, 2)), ((0, 2), (0, 0))]:
            for s in np.linspace(0, 1, 20, endpoint=False):
                pts.append((ax + s * (bx - ax), ay + s * (by - ay), 0.0))
    g = SceneGraph.from_trajectory(_frames(pts))
    assert 10 <= len(g.places) <= 14                  # one lap's worth: the second lap reuses them
    assert (g.places["visits"] >= 2).sum() >= len(g.places) - 2
    obj = resolve_objects("box", [_pl(0, (4.5, 1.0), 0, 10)], ObjectMapParams())
    obj.placements[0].detections[0].frame_id = 25    # best seen from frame 25 (on the east side)
    obj.placements[0].detections[0].inliers = 99
    g.add_object(obj)
    r = g.route_to("box", (0.0, 0.0))
    assert r is not None and r["length_m"] < 6.5      # the short way round
    j = g.to_json()
    assert any(n["id"] == "object:box" for n in j["nodes"])


def _mock_lerobot(root, n=12, video=True):
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 255, (48, 64, 3), np.uint8) for _ in range(n)]
    imgs = [cv2.resize(cv2.resize(im, (8, 6)), (64, 48), interpolation=cv2.INTER_NEAREST) for im in imgs]
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    feats = {"observation.state": {"dtype": "float32", "shape": [3], "names": ["imu_yaw", "odom_x", "odom_y"]},
             "timestamp": {"dtype": "float32", "shape": [1]}}
    rows = [{"observation.state": np.array([0.1 * i, i, 2 * i], np.float32), "timestamp": np.float32(i / 4),
             "frame_index": i, "episode_index": 0, "index": i} for i in range(n)]
    ep = {"episode_index": 0, "data/chunk_index": 0, "data/file_index": 0}
    if video:
        vd = root / "videos" / "cam_rgb" / "chunk-000"
        vd.mkdir(parents=True)
        for i, im in enumerate(imgs):
            cv2.imwrite(str(root / f"f{i:03d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        subprocess.run(["ffmpeg", "-v", "error", "-framerate", "4", "-i", str(root / "f%03d.png"), "-c:v", "libx264",
                        "-qp", "0", "-pix_fmt", "yuv444p", str(vd / "file-000.mp4")], check=True)
        feats["cam_rgb"] = {"dtype": "video", "shape": [48, 64, 3]}
        ep.update({"videos/cam_rgb/chunk_index": 0, "videos/cam_rgb/file_index": 0, "videos/cam_rgb/from_timestamp": 0.0})
    else:
        feats["cam_rgb"] = {"dtype": "image", "shape": [48, 64, 3]}
        for r, im in zip(rows, imgs):
            r["cam_rgb"] = {"bytes": cv2.imencode(".png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))[1].tobytes(), "path": None}
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame([ep]).to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": 4, "total_episodes": 1, "features": feats,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}))
    return imgs


@pytest.mark.parametrize("video", [False, True])
def test_ingest_lerobot(tmp_path, video):
    pytest.importorskip("pyarrow")
    from objmem.imageio import read_rgb
    from objmem.ingest import ingest_lerobot
    imgs = _mock_lerobot(tmp_path / "ds", video=video)
    out = ingest_lerobot(tmp_path / "ds", tmp_path / "out", fps=4, hfov_deg=70, verbose=False)
    fr = pd.read_csv(out / "frames.csv")
    assert len(fr) == len(imgs)
    for i in (0, 5, len(imgs) - 1):              # each saved frame is the right one (JPEG tolerance)
        err = np.abs(read_rgb(out / fr.file[i]).astype(int) - imgs[i].astype(int)).mean()
        other = np.abs(read_rgb(out / fr.file[i]).astype(int) - imgs[(i + 1) % len(imgs)].astype(int)).mean()
        assert err < 12 and err < other / 3
    poses = pd.read_csv(out / "poses_robot.csv")
    assert poses["heading"].iloc[3] == pytest.approx(0.3, abs=1e-5) and poses["x"].iloc[3] == pytest.approx(3.0)
