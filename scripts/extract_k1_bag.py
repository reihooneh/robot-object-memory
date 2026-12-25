"""Extract a Booster K1 ROS 2 bag into this project's dataset layout (no ROS needed).

    pip install rosbags opencv-python-headless numpy
    python scripts/extract_k1_bag.py k1-walks/bags/walk1 data/k1/walk1 --fps 10

Writes
  frames/NNNNNN.jpg   colour (NV12 -> RGB), the picture's own timestamp
  depth/NNNNNN.png    16-bit depth in millimetres, matched to the colour picture by timestamp
  frames.csv          frame_id, file, depth_file, t (s from the first picture), stamp (s), sharpness
  camera.json         intrinsics from camera_info (fx, fy, cx, cy), width, height, hfov_deg, depth_scale
  imu.csv             t, qw, qx, qy, qz, yaw (trunk motion sensor)
  odom.csv            t, x, y, yaw (robot odometry)
  joints.csv          t, one column per joint (from /joint_states)
  topics.json         every topic in the bag, its type and message count

Only standard ROS 2 message types are decoded; Booster's own types are listed but skipped.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def yaw_of(qw, qx, qy, qz):
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"); ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--slice", default=None,
                    help="k/n: process only the k-th of n equal time slices (for long bags); merge with --merge")
    ap.add_argument("--merge", type=int, default=None, help="n: join the n slices written earlier into one dataset")
    a = ap.parse_args()
    if a.merge:
        return merge_slices(Path(a.out), a.merge)
    import sqlite3
    from rosbags.typesys import Stores, get_typestore

    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(exist_ok=True)
    ts = get_typestore(Stores.ROS2_HUMBLE)
    bag_path = Path(a.bag)
    db = bag_path if bag_path.suffix == ".db3" else sorted(bag_path.glob("*.db3"))[0]
    con = sqlite3.connect(str(db))
    tinfo = {r[0]: (r[1], r[2]) for r in con.execute("SELECT id, name, type FROM topics")}
    counts = dict(con.execute("SELECT topic_id, COUNT(*) FROM messages GROUP BY topic_id").fetchall())
    topics = {name: {"type": typ, "count": int(counts.get(i, 0))} for i, (name, typ) in tinfo.items()}
    (out / "topics.json").write_text(json.dumps(topics, indent=1))
    want = {"/boostercamera/head/rgb", "/boostercamera/head/depth", "/boostercamera/head/rgb/camera_info",
            "/imu/data", "/odom", "/joint_states"}
    ids = {i: (n, t) for i, (n, t) in tinfo.items() if n in want}
    where = f"topic_id IN ({','.join(map(str, ids))})"
    if a.slice:
        k, n = (int(v) for v in a.slice.split("/"))
        t_lo, t_hi = con.execute("SELECT MIN(timestamp), MAX(timestamp) FROM messages").fetchone()
        span = (t_hi - t_lo) / n
        lo, hi = int(t_lo + (k - 1) * span), int(t_lo + k * span) + (1 if k == n else 0)
        where += f" AND timestamp >= {lo} AND timestamp < {hi}"
        out = out / f"slice{k}"
        (out / "frames").mkdir(parents=True, exist_ok=True)
        (out / "depth").mkdir(exist_ok=True)
    q = f"SELECT topic_id, timestamp, data FROM messages WHERE {where} ORDER BY timestamp"
    if True:
        depth_buf: dict[float, np.ndarray] = {}
        rgb_items: list[tuple[float, np.ndarray]] = []
        imu, odom, joints, cam = [], [], [], None
        joint_names = None
        last_kept = -1e9
        period = 1.0 / a.fps
        for tid, _, raw in con.execute(q):
            t, msgtype = ids[tid]
            m = ts.deserialize_cdr(raw, msgtype)
            if t == "/boostercamera/head/rgb":
                s = stamp(m)
                if s - last_kept < period - 1e-3:
                    continue
                last_kept = s
                nv12 = np.frombuffer(m.data, np.uint8).reshape(m.height * 3 // 2, m.width)
                rgb_items.append((s, cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)))
            elif t == "/boostercamera/head/depth":
                s = stamp(m)
                depth_buf[round(s, 4)] = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).copy()
                if len(depth_buf) > 400:            # keep memory bounded: drop depth far behind the colour stream
                    for k in sorted(depth_buf)[:200]:
                        if rgb_items and k < rgb_items[-1][0] - 2.0:
                            depth_buf.pop(k)
            elif t.endswith("camera_info") and cam is None:
                K = np.array(m.k).reshape(3, 3)
                cam = {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                       "width": int(m.width), "height": int(m.height), "distortion": [float(v) for v in m.d]}
            elif t == "/imu/data":
                q = m.orientation
                imu.append((stamp(m), q.w, q.x, q.y, q.z, yaw_of(q.w, q.x, q.y, q.z)))
            elif t == "/odom":
                p, q = m.pose.pose.position, m.pose.pose.orientation
                odom.append((stamp(m), p.x, p.y, yaw_of(q.w, q.x, q.y, q.z)))
            elif t == "/joint_states":
                if joint_names is None:
                    joint_names = list(m.name)
                joints.append((stamp(m), *list(m.position)))
            # write colour frames as soon as their depth partner has arrived (or is clearly missing)
            while rgb_items and (depth_buf and max(depth_buf) >= rgb_items[0][0] + 0.2 or len(rgb_items) > 50):
                _flush(rgb_items.pop(0), depth_buf, out, a)
        while rgb_items:
            _flush(rgb_items.pop(0), depth_buf, out, a)

    rows = _rows
    t0 = rows[0][3]
    with open(out / "frames.csv", "w") as f:
        f.write("frame_id,file,depth_file,t,stamp,sharpness,depth_dt_ms\n")
        for i, (fn, dn, sh, s, ddt) in enumerate(rows):
            f.write(f"{i},{fn},{dn},{s - t0:.4f},{s:.4f},{sh:.1f},{ddt:.1f}\n")
    cam["hfov_deg"] = math.degrees(2 * math.atan(cam["width"] / (2 * cam["fx"])))
    cam["depth_scale"] = 0.001
    cam["t0_stamp"] = t0
    (out / "camera.json").write_text(json.dumps(cam, indent=1))
    np.savetxt(out / "imu.csv", np.array(imu)[:, :], delimiter=",", header="stamp,qw,qx,qy,qz,yaw", comments="",
               fmt="%.6f")
    if odom:
        np.savetxt(out / "odom.csv", np.array(odom), delimiter=",", header="stamp,x,y,yaw", comments="", fmt="%.6f")
    if joints:
        np.savetxt(out / "joints.csv", np.array(joints), delimiter=",", header="stamp," + ",".join(joint_names),
                   comments="", fmt="%.6f")
    print(f"{len(rows)} frames, imu {len(imu)}, odom {len(odom)}, joints {len(joints)} -> {out}")


_rows: list = []


def merge_slices(out: Path, n: int) -> None:
    """Join slice1..sliceN (written with --slice k/n) into one dataset in `out`."""
    import shutil
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(exist_ok=True)
    rows, tables = [], {"imu.csv": [], "odom.csv": [], "joints.csv": []}
    cam = None
    for k in range(1, n + 1):
        sd = out / f"slice{k}"
        lines = (sd / "frames.csv").read_text().strip().split("\n")[1:]
        for ln in lines:
            _, fn, dn, _, st, sh, ddt = ln.split(",")
            i = len(rows)
            nf = f"frames/{i:06d}.jpg"
            shutil.move(str(sd / fn), str(out / nf))
            nd = ""
            if dn:
                nd = f"depth/{i:06d}.png"
                shutil.move(str(sd / dn), str(out / nd))
            rows.append((nf, nd, float(st), sh, ddt))
        for name in tables:
            if (sd / name).exists():
                txt = (sd / name).read_text().strip().split("\n")
                if not tables[name]:
                    tables[name].append(txt[0])
                tables[name] += txt[1:]
        cam = cam or json.loads((sd / "camera.json").read_text())
        if (sd / "topics.json").exists():
            shutil.copyfile(sd / "topics.json", out / "topics.json")
    t0 = rows[0][2]
    with open(out / "frames.csv", "w") as f:
        f.write("frame_id,file,depth_file,t,stamp,sharpness,depth_dt_ms\n")
        for i, (fn, dn, st, sh, ddt) in enumerate(rows):
            f.write(f"{i},{fn},{dn},{st - t0:.4f},{st:.4f},{sh},{ddt}\n")
    cam["t0_stamp"] = t0
    (out / "camera.json").write_text(json.dumps(cam, indent=1))
    for name, lines in tables.items():
        if lines:
            (out / name).write_text("\n".join(lines) + "\n")
    for k in range(1, n + 1):
        shutil.rmtree(out / f"slice{k}")
    print(f"merged {n} slices: {len(rows)} frames -> {out}")


def _flush(item, depth_buf, out, a):
    s, bgr = item
    i = len(_rows)
    fn, dn, ddt = f"frames/{i:06d}.jpg", "", float("nan")
    cv2.imwrite(str(out / fn), bgr, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
    if depth_buf:
        k = min(depth_buf, key=lambda x: abs(x - s))
        ddt = (k - s) * 1000
        if abs(ddt) <= 30:
            dn = f"depth/{i:06d}.png"
            cv2.imwrite(str(out / dn), depth_buf[k])
    sh = cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    _rows.append((fn, dn, sh, s, ddt))


if __name__ == "__main__":
    main()
