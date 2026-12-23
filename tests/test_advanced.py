"""Tests for verification, localisation and heading, against known geometry."""

import math

import cv2
import numpy as np
import pandas as pd
import pytest
import skimage.data as skd

from objmem.evaluate import score_query, true_last_run, visible_frames
from objmem.localise import pixel_bearing, triangulate
from objmem.poses import reject_yaw_outliers, relative_yaw
from objmem.query import find_sightings
from objmem.synthetic import Scene, render
from objmem.verify import LocalFeatures, VerifyParams, verify_pair


# ---------------------------------------------------------------- localisation

def test_triangulation_recovers_a_point():
    target = np.array([3.0, 2.0])
    origins = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.5, -0.5]])
    bearings = np.arctan2(target[1] - origins[:, 1], target[0] - origins[:, 0])
    est = triangulate(origins, bearings)
    assert est["method"] == "triangulated"
    assert np.hypot(est["x"] - 3, est["y"] - 2) < 1e-9


def test_parallel_rays_fall_back_to_a_ray():
    origins = np.array([[0.0, 0.0], [0.0, 0.1]])
    est = triangulate(origins, np.array([0.0, 0.0]), default_range_m=2.0)
    assert est["method"] == "ray" and est["x"] == pytest.approx(2.0)


def test_pixel_bearing_matches_the_renderer():
    """Render a scene, find a panel's centre column and check the computed
    bearing points at the panel (same image convention as the renderer)."""
    sc = Scene(0)
    panel = sc.panel("cat")
    centre = (panel.p + panel.q) / 2
    cam = np.array([5.0, 5.0])
    true_b = math.atan2(centre[1] - cam[1], centre[0] - cam[0])
    heading = true_b + math.radians(15)          # object 15 deg to the right of the view centre
    W, H, hfov = 640, 480, 70.0
    _, vis_full = render(sc, [panel], cam[0], cam[1], heading, (W, H), hfov, return_visibility=True)
    assert vis_full["cat"] > 0
    # columns where the panel is drawn: render panel-only mask by differencing
    with_p = render(sc, [panel], cam[0], cam[1], heading, (W, H), hfov).astype(int)
    without = render(sc, [], cam[0], cam[1], heading, (W, H), hfov).astype(int)
    cols = np.flatnonzero(np.abs(with_p - without).sum((0, 2)) > 0)
    u = (cols.min() + cols.max()) / 2
    assert u > W / 2                              # right of centre
    assert abs(pixel_bearing(u, W, hfov, heading) - true_b) < math.radians(1.0)


# ---------------------------------------------------------------- heading

@pytest.mark.parametrize("pose,turn_deg", [((1.5, 1.4, 0.0), 6), ((1.5, 1.4, 0.0), -6), ((8.5, 3.0, 1.57), 6),
                                            ((5.0, 5.6, 3.14), -6)])
def test_relative_yaw_sign_and_size(pose, turn_deg):
    """A small step forward plus a known turn (positive = left / counter-clockwise).
    (A view of one flat, low-texture wall is a known degenerate case for the
    essential matrix; such steps are caught by reject_yaw_outliers.)"""
    sc = Scene(1)
    W, H, hfov = 640, 480, 70.0
    f = (W / 2) / math.tan(math.radians(hfov) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    lf = LocalFeatures(nfeatures=2000)
    x, y, h = pose
    a = render(sc, sc.panels("lap1"), x, y, h, (W, H), hfov)
    b = render(sc, sc.panels("lap1"), x + 0.1 * math.cos(h), y + 0.1 * math.sin(h), h + math.radians(turn_deg), (W, H), hfov)
    (p1, d1), (p2, d2) = lf(a), lf(b)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m = [u for u, v in bf.knnMatch(d1, d2, k=2) if u.distance < 0.8 * v.distance]
    yaw, n = relative_yaw(p1[[u.queryIdx for u in m]], p2[[u.trainIdx for u in m]], K)
    assert n > 50
    assert math.degrees(yaw) == pytest.approx(turn_deg, abs=0.5)


def test_yaw_outlier_rejection():
    d = np.radians(np.array([2, 2.1, 2.2, 25.0, 2.3, 2.4, 2.5]))
    out = reject_yaw_outliers(d, 4.0)
    assert abs(math.degrees(out[3]) - 2.25) < 0.2
    assert np.allclose(out[[0, 1, 2, 4, 5, 6]], d[[0, 1, 2, 4, 5, 6]])


# ---------------------------------------------------------------- verification

def _features(img):
    return LocalFeatures()(img)


def test_verification_accepts_same_object_rejects_other():
    obj = skd.chelsea()
    h, w = obj.shape[:2]
    # the "frame": the object warped (perspective) into a bigger scene
    frame = np.full((480, 640, 3), 128, np.uint8)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[200, 120], [420, 140], [410, 300], [190, 290]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(obj, M, (640, 480))
    mask = cv2.warpPerspective(np.ones((h, w), np.uint8), M, (640, 480)).astype(bool)
    frame[mask] = warped[mask]
    qp, qd = _features(obj)
    fp, fd = _features(frame)
    v = verify_pair(qp, qd, fp, fd, frame.shape[:2], VerifyParams())
    assert v.inliers >= 30
    # inliers lie on the object, and H maps the query centre near the warped centre
    c = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), v.H)[0, 0]
    c_true = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), M)[0, 0]
    assert np.hypot(*(c - c_true)) < 5
    # a different object must not verify
    op, od = _features(skd.coffee())
    assert verify_pair(op, od, fp, fd, frame.shape[:2], VerifyParams()).inliers < 12


# ---------------------------------------------------------------- difficult labels

def test_difficult_frames_are_ignored_and_late_sightings_accepted():
    labels = pd.DataFrame({"object": ["a", "a"], "start_frame": [1, 4], "end_frame": [1, 4], "difficult": [0, 1]})
    vis, ign = visible_frames(labels, "a"), visible_frames(labels, "a", difficult=True)
    assert vis == {1} and ign == {4}
    frames = pd.DataFrame({"frame_id": range(6), "t": [0, 1, 2, 10, 11, 12.0], "x": np.arange(6.0), "y": 0.0})
    gt = true_last_run(frames, vis, 2.0)
    sc = frames.assign(score=[0.1, 0.8, 0.1, 0.1, 0.9, 0.1])
    m = score_query(sc, find_sightings(sc, 0.75, 2.0), vis, frames, gt, None, 1.0, ign)
    # frame 4 (difficult, later) wins the ranking but is ignored -> frame 1 is rank 1
    assert m["R@1"] == 1
    # the last sighting is the barely-visible later one: still counted as correct
    assert m["last_ok"] == 1 and m["robot_err_m"] == 0
