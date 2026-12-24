"""Command line: `objmem <command> ...`  (run `objmem <command> -h` for options).

Typical order on real data
--------------------------
objmem extract-frames walk.mp4 data/lab --fps 3
objmem contact-sheets data/lab                 # browse frames to label them
objmem poses data/lab --keyframes data/lab/keyframes.csv
objmem build data/lab banks/lab_dino --extractor dinov2 --mode both
objmem query banks/lab_dino photo.jpg --plot answer.png
objmem evaluate banks/lab_dino data/lab --out results --name dino_both
objmem compare data/lab results --bank frame=banks/lab_dino_frame --bank both=banks/lab_dino
objmem vsa banks/lab_dino data/lab --out results
objmem app banks/lab_dino
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def _floats(s: str) -> tuple[float, ...]:
    return tuple(float(v) for v in s.split(","))


def _ints(s: str) -> tuple[int, ...]:
    return tuple(int(v) for v in s.split(","))


def _params(a):
    from .query import QueryParams
    return QueryParams(top_k=a.top_k, rel_threshold=a.rel_threshold, min_score=a.min_score,
                       max_gap_s=a.max_gap_s, smooth=a.smooth, query_views=tuple(a.query_views.split(",")),
                       verify=not a.no_verify, min_inliers=a.min_inliers, verify_all=a.verify_all)


def _add_query_args(p):
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--rel-threshold", type=float, default=0.85,
                   help="frames scoring >= this fraction of the best score count as sightings")
    p.add_argument("--min-score", type=float, default=0.0, help="absolute minimum score for a sighting")
    p.add_argument("--max-gap-s", type=float, default=2.0, help="gap (s) that splits two sightings")
    p.add_argument("--smooth", type=int, default=1, help="temporal opening window in frames (1 = off)")
    p.add_argument("--query-views", default="full,center", help="comma list of: full, center")
    p.add_argument("--no-verify", action="store_true", help="skip geometric verification (stage 1 only)")
    p.add_argument("--min-inliers", type=int, default=12, help="inliers needed for a verified sighting")
    p.add_argument("--verify-all", action="store_true", help="verify every frame, not just a shortlist")


def cmd_extract(a):
    from .frames import extract_frames
    df = extract_frames(a.video, a.out, fps=a.fps, max_side=a.max_side, min_sharpness=a.min_sharpness)
    print(f"{len(df)} frames -> {Path(a.out) / 'frames.csv'}  ({df['t'].max():.1f} s)")


def cmd_index(a):
    from .frames import frames_from_folder
    df = frames_from_folder(a.images, a.out, fps=a.fps)
    print(f"{len(df)} images indexed -> {Path(a.out) / 'frames.csv'}")


def cmd_poses(a):
    from .poses import colmap_to_poses, interpolate_keyframes, read_colmap_images_txt
    d = Path(a.dataset)
    frames = pd.read_csv(d / "frames.csv")
    if a.keyframes:
        poses = interpolate_keyframes(frames, pd.read_csv(a.keyframes))
    elif a.colmap:
        if not a.control:
            sys.exit("--colmap needs --control (csv with frame_id, x, y for >= 3 frames)")
        poses, tf = colmap_to_poses(frames, read_colmap_images_txt(a.colmap), pd.read_csv(a.control))
        print(f"COLMAP -> floor plan: scale {tf.scale:.4f}, control-point RMSE {tf.rmse:.3f} m")
    else:
        sys.exit("give --keyframes or --colmap")
    if a.visual_heading:
        from .poses import visual_heading
        import json
        hfov = a.hfov
        if hfov is None and (d / "camera.json").exists():
            hfov = json.loads((d / "camera.json").read_text()).get("hfov_deg")
        if hfov is None:
            sys.exit("--visual-heading needs --hfov (camera horizontal field of view, degrees) or camera.json")
        poses = visual_heading(d, frames, poses, hfov)
        print("heading estimated from the video (frame-to-frame rotation + travel direction)")
    poses.round(4).to_csv(d / "poses.csv", index=False)
    print(f"poses for {len(poses)} frames -> {d / 'poses.csv'}")


def cmd_sheets(a):
    from .labels import contact_sheets
    paths = contact_sheets(a.dataset, per_sheet=a.per_sheet, every=a.every)
    print(f"{len(paths)} contact sheets in {Path(a.dataset) / 'contact_sheets'}")


def cmd_build(a):
    from .features import make_extractor, parse_extractor_arg
    from .memory import MemoryBank
    ex = make_extractor(parse_extractor_arg(a.extractor))
    bank = MemoryBank.build(a.dataset, ex, mode=a.mode, region_source=a.regions, tile_scales=a.tile_scales,
                            tile_overlap=a.tile_overlap, owl_top_k=a.owl_top_k, center=not a.no_center,
                            local_features=not a.no_local)
    bank.save(a.out)
    print(f"saved -> {a.out}")


def cmd_query(a):
    from .imageio import read_rgb
    from .memory import MemoryBank
    from .query import query_image
    from .viz import plot_answer, plot_top_matches
    bank = MemoryBank.load(a.bank)
    rgb = read_rgb(a.image, max_side=1024)
    res = query_image(bank, rgb, _params(a))
    print(res.summary())
    print(f"({res.latency_ms:.0f} ms)")
    if a.plot:
        ds = bank.config["dataset_dir"]
        plot_answer(res, ds, title=Path(a.image).name).savefig(a.plot, dpi=150, bbox_inches="tight")
        stem = Path(a.plot)
        plot_top_matches(res, rgb, ds).savefig(stem.with_name(stem.stem + "_top.png"), dpi=120, bbox_inches="tight")
        print(f"plots -> {a.plot}")


def cmd_evaluate(a):
    from .evaluate import evaluate, save_result, summary_table
    from .memory import MemoryBank
    bank = MemoryBank.load(a.bank)
    res = evaluate(bank, a.dataset, _params(a), time_tol_s=a.time_tol_s, queries_file=a.queries)
    save_result(res, a.out, a.name)
    print(summary_table({a.name: res}).to_string(index=False))


def cmd_compare(a):
    from .evaluate import evaluate, save_result, summary_table
    from .memory import MemoryBank
    from .viz import plot_comparison, plot_threshold_sweep
    results = {}
    for spec in a.bank:
        name, _, path = spec.partition("=")
        print(f"== {name}")
        r = evaluate(MemoryBank.load(path), a.dataset, _params(a), time_tol_s=a.time_tol_s,
                     queries_file=a.queries, verbose=False)
        save_result(r, a.out, name)
        results[name] = r
    tab = summary_table(results)
    out = Path(a.out)
    tab.to_csv(out / "comparison.csv", index=False)
    (out / "comparison.md").write_text(tab.to_markdown(index=False) if _has_tabulate() else tab.to_string(index=False))
    plot_comparison(tab, out=out / "comparison.png")
    plot_threshold_sweep({k: v["threshold_sweep"] for k, v in results.items()}, out=out / "threshold_sweep.png")
    print(tab.to_string(index=False))


def cmd_vsa(a):
    from .memory import MemoryBank
    from .query import QueryParams
    from .viz import plot_vsa
    from .vsa import evaluate_compact
    bank = MemoryBank.load(a.bank)
    df = evaluate_compact(bank, a.dataset, dims=a.dims, methods=tuple(a.methods.split(",")),
                          cell_frames=a.cell_frames, items_per_frame=a.items_per_frame,
                          rel_threshold=a.rel_threshold, params=QueryParams(), queries_file=a.queries)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{a.name}.csv", index=False)
    plot_vsa(df[df["memory_bytes"] > 0], "R@1", out=out / f"{a.name}_R1.png")
    plot_vsa(df[df["memory_bytes"] > 0], "last_ok", out=out / f"{a.name}_last_ok.png")
    print(df.round(3).to_string(index=False))


def cmd_synth(a):
    from .synthetic import make_dataset, prepare_poses
    out = make_dataset(a.out, seed=a.seed, fps=a.fps, laps=a.laps, size=(a.width, a.height))
    prepare_poses(out, visual=not a.no_visual_heading)
    print(f"poses -> {out / 'poses.csv'} (keyframes{'' if a.no_visual_heading else ' + visual heading'}); "
          f"poses_odometry.csv = exact poses, as a robot's odometry would give")


def cmd_ingest(a):
    from .ingest import describe_lerobot, ingest_lerobot
    if a.describe:
        print(json.dumps(describe_lerobot(a.dataset), indent=1))
        return
    ingest_lerobot(a.dataset, a.out, episode=a.episode, fps=a.fps, camera=a.camera, depth_camera=a.depth_camera,
                   hfov_deg=a.hfov, yaw=a.yaw, x=a.x, y=a.y, depth_scale=a.depth_scale)


def cmd_merge(a):
    from .ingest import merge_walks
    align = a.align if a.align in ("auto", "none") else a.align.split(";")
    merge_walks(a.walks, a.out, align=align, gap_s=a.gap_s)


def cmd_objmap(a):
    from .memory import MemoryBank
    from .objectmap import DepthReader, build_object, frames_for_map
    from .query import QueryParams, query_image
    from .scenegraph import SceneGraph
    bank = MemoryBank.load(a.bank)
    ds = Path(a.dataset or bank.config["dataset_dir"])
    hfov = bank.camera.get("hfov_deg") or json.loads((ds / "camera.json").read_text())["hfov_deg"]
    frames = frames_for_map(bank)
    depth = DepthReader(ds) if not a.no_depth else None
    graph = SceneGraph.from_trajectory(frames)
    for spec in a.object:
        name, photo = spec.split("=", 1)
        res = query_image(bank, photo, QueryParams())
        node = build_object(name, frames, res, hfov, bank=bank, depth=depth if depth and depth.ok else None)
        graph.add_object(node)
        print(node.summary())
        if a.route_from:
            sx, sy = (float(v) for v in a.route_from.split(","))
            r = graph.route_to(name, (sx, sy))
            if r:
                print(f"  route: {len(r['path'])} places, {r['length_m']} m, stand at {r['goal_xy']} "
                      f"and look towards {r['look_deg']} deg")
    if a.out:
        graph.save(a.out)
        print(f"scene graph -> {a.out}")


def cmd_app(a):
    from .app import launch
    launch(a.bank, share=a.share, port=a.port)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(prog="objmem", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract-frames", help="video -> frames + frames.csv")
    p.add_argument("video"); p.add_argument("out")
    p.add_argument("--fps", type=float, default=3.0)
    p.add_argument("--max-side", type=int, default=640)
    p.add_argument("--min-sharpness", type=float, default=None, help="skip frames blurrier than this")
    p.set_defaults(fn=cmd_extract)

    p = sub.add_parser("index-images", help="folder of images -> frames.csv")
    p.add_argument("images"); p.add_argument("out")
    p.add_argument("--fps", type=float, default=None, help="capture rate, to compute timestamps")
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("poses", help="positions for every frame -> poses.csv")
    p.add_argument("dataset")
    p.add_argument("--keyframes", help="csv: frame_id (or t), x, y")
    p.add_argument("--colmap", help="COLMAP images.txt (text export)")
    p.add_argument("--control", help="csv: frame_id, x, y for >= 3 COLMAP frames")
    p.add_argument("--visual-heading", action="store_true",
                   help="estimate where the camera points from the video (needed to locate objects)")
    p.add_argument("--hfov", type=float, default=None, help="camera horizontal field of view in degrees")
    p.set_defaults(fn=cmd_poses)

    p = sub.add_parser("contact-sheets", help="numbered thumbnail sheets for labelling")
    p.add_argument("dataset")
    p.add_argument("--per-sheet", type=int, default=48)
    p.add_argument("--every", type=int, default=1, help="show every n-th frame")
    p.set_defaults(fn=cmd_sheets)

    p = sub.add_parser("build", help="build the memory bank")
    p.add_argument("dataset"); p.add_argument("out")
    p.add_argument("--extractor", default="dinov2",
                   help="classical | dinov2 | vlad, with options e.g. dinov2:model_name=facebook/dinov2-base")
    p.add_argument("--mode", default="both", choices=["frame", "regions", "both"])
    p.add_argument("--regions", default="tiles", choices=["tiles", "owlv2"])
    p.add_argument("--tile-scales", type=_floats, default=(0.5, 0.33))
    p.add_argument("--tile-overlap", type=float, default=0.5)
    p.add_argument("--owl-top-k", type=int, default=20)
    p.add_argument("--no-center", action="store_true", help="do not subtract the memory's mean descriptor")
    p.add_argument("--no-local", action="store_true", help="do not store keypoints (disables verification)")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("query", help="where was the object in this photo last seen?")
    p.add_argument("bank"); p.add_argument("image")
    p.add_argument("--plot", help="save the floor-plan answer to this PNG (+ *_top.png)")
    _add_query_args(p)
    p.set_defaults(fn=cmd_query)

    for name, fn, hlp in (("evaluate", cmd_evaluate, "metrics for one bank"),):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("bank"); p.add_argument("dataset")
        p.add_argument("--out", default="results"); p.add_argument("--name", default="eval")
        p.add_argument("--queries", default="queries.csv")
        p.add_argument("--time-tol-s", type=float, default=1.0)
        _add_query_args(p)
        p.set_defaults(fn=fn)

    p = sub.add_parser("compare", help="evaluate several banks; table + plots")
    p.add_argument("dataset"); p.add_argument("out")
    p.add_argument("--bank", action="append", required=True, help="name=path (repeat)")
    p.add_argument("--queries", default="queries.csv")
    p.add_argument("--time-tol-s", type=float, default=1.0)
    _add_query_args(p)
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("vsa", help="compact hyperdimensional memories vs exact")
    p.add_argument("bank"); p.add_argument("dataset")
    p.add_argument("--out", default="results"); p.add_argument("--name", default="vsa")
    p.add_argument("--dims", type=_ints, default=(1024, 4096, 16384))
    p.add_argument("--methods", default="binary,bundle,bind")
    p.add_argument("--cell-frames", type=int, default=5, help="frames per place")
    p.add_argument("--items-per-frame", type=int, default=None)
    p.add_argument("--rel-threshold", type=float, default=0.85)
    p.add_argument("--queries", default="queries.csv")
    p.set_defaults(fn=cmd_vsa)

    p = sub.add_parser("synth", help="make the synthetic test lab")
    p.add_argument("out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--laps", type=int, default=2)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--no-visual-heading", action="store_true")
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("ingest-lerobot", help="robot recording in the LeRobot layout (Hugging Face) -> dataset")
    p.add_argument("dataset"); p.add_argument("out", nargs="?")
    p.add_argument("--describe", action="store_true", help="list cameras, state vectors and episodes, then stop")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--camera"); p.add_argument("--depth-camera")
    p.add_argument("--hfov", type=float, help="horizontal field of view of the camera, degrees")
    p.add_argument("--yaw", help="feature:element with the heading, e.g. observation.state:imu_yaw")
    p.add_argument("--x"); p.add_argument("--y")
    p.add_argument("--depth-scale", type=float, default=0.001, help="metres per depth unit")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("merge-walks", help="join recorded walks into one dataset and one map frame")
    p.add_argument("out"); p.add_argument("walks", nargs="+")
    p.add_argument("--align", default="auto", help='auto | none | "x,y,yaw_deg;..." (one per extra walk)')
    p.add_argument("--gap-s", type=float, default=10.0)
    p.set_defaults(fn=cmd_merge)

    p = sub.add_parser("object-map", help="objects as single nodes (moved / removed / present) + scene graph")
    p.add_argument("bank")
    p.add_argument("--object", action="append", required=True, help="name=photo.jpg (repeat)")
    p.add_argument("--dataset", help="dataset folder (default: the one the bank was built from)")
    p.add_argument("--no-depth", action="store_true")
    p.add_argument("--route-from", help="x,y: also plan a route from here to each object")
    p.add_argument("--out", help="write the scene graph as JSON")
    p.set_defaults(fn=cmd_objmap)

    p = sub.add_parser("app", help="interactive demo page (needs gradio)")
    p.add_argument("bank")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.set_defaults(fn=cmd_app)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
