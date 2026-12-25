# Where did the robot see the toolbox?

ICNS Summer Research Scholarship 2026/27, Project 7. Reihaneh Rahmati.
Supervisors: Dr Paul Kirkland, Professor Gregory Cohen.

A robot (or a person with a phone) walks through the lab and records video. Later
someone shows the system a **fresh photo of an object**, and the system answers:

1. **Which frames showed it?** The top matches, each confirmed by geometry.
2. **When and where was it last seen?** The robot's position and the time.
3. **Where is the object itself?** A point on the floor plan, triangulated from
   several views.
4. **How sure is it?** Verified answer, or a best guess.
5. **Is it the same object, and has it moved?** Every view of an object is fused into
   **one object node** (not one per frame), with its history. Each object comes out as
   present, moved, removed, or several copies, and the nodes sit in a small scene graph
   with a route to go and look.

![example](results/benchmark_dinov2/examples/toolbox_insitu_0_verified_floorplan.png)

## Headline results

These come from three synthetic labs with exact ground truth. All settings were tuned
on lab 0 only. The numbers below come from labs 1 and 2, run once with those settings:
72 query photos, mean values with 95% bootstrap intervals.

**With DINOv2-small** (the main configuration):

| system | R@1 | R@5 | last seen correct | robot position error |
|---|---|---|---|---|
| A. whole frames (place-recognition style) | 0.29 [0.19, 0.40] | 0.47 [0.36, 0.58] | 0.07 [0.01, 0.14] | 3.17 m |
| B. + object regions | 0.94 [0.89, 0.99] | 0.99 [0.96, 1.00] | 0.64 [0.53, 0.75] | 1.05 m |
| **C. + geometric verification (full system)** | **0.99** [0.96, 1.00] | **0.99** [0.96, 1.00] | **0.62** [0.51, 0.74] | **0.94 m** |

**Object position** (full system, queries whose last sighting was found):

| method | error |
|---|---|
| reporting the robot's position | 2.65 m |
| triangulated, heading estimated from the video | 1.05 m |
| triangulated, heading from odometry (as the K1 provides) | **0.59 m** |

What these results show:

1. **Regions are essential.** Whole-frame descriptors match *places*, not objects.
   Adding object regions lifts R@1 from 0.29 to 0.94.
2. **How regions are described matters a lot.** Re-running DINOv2 on each region crop
   beat averaging patch tokens: tuning-lab R@1 was 0.89 against 0.28–0.39
   (`results/dinov2_tuning_scene0.csv`).
3. **Verification makes "verified" mean something.** Verified answers name the right
   last sighting 84% of the time; unverified ones 10%.
4. **Verification rescues weaker descriptors.** With the simple colour + HOG
   descriptor it nearly doubles last-seen accuracy (0.28 → 0.53).
5. **Compact memory works with DINOv2.** One bundled hypervector per place (7.8 kB for
   the whole walk) keeps R@1 at 0.86, against 0.94 for the 14.8 MB exact memory.
6. **Hard cases stay hard.** Smooth objects (a plain red bin, a colour wheel) rarely
   verify, and their last sighting is often missed (8% correct).

Full tables for both descriptors: [docs/RESULTS_BENCHMARK.md](docs/RESULTS_BENCHMARK.md).

**Object-level map** (test labs, 72 queries, simulated stereo depth, heading from video):

| method | map entries per real object |
|---|---|
| every verified frame is an object | 12.5 |
| every sighting is an object | 1.61 |
| **object map: views fused into one node** | **1.02** (exactly 1 in 98% of queries) |

With depth and odometry heading, every placement lands within about 5 cm of the truth.
The removed poster is called removed in 10 of 12 queries, and the moved toolbox moved
in 7 of 12. Full tables and a note on how the test labs were used:
[docs/RESULTS_OBJECT_MAP.md](docs/RESULTS_OBJECT_MAP.md).
Background on scene graphs and how this relates to ConceptGraphs, HOV-SG, Hydra and Clio:
[docs/MAPPING_BACKGROUND.md](docs/MAPPING_BACKGROUND.md).
These are synthetic results. They test the method; the lab recording is the real test.

---

## Install

You need Python 3.10 or newer. No GPU is needed.

```bash
cd robot-object-memory
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -e ".[all]"
pytest                         # 45 tests, about 1.5 minutes
```

## Reproduce the benchmark

```bash
python scripts/run_benchmark.py --extractor dinov2   # DINOv2-small, main results (~1 h on a laptop CPU; weights download once, under 100 MB)
python scripts/run_benchmark.py                      # classical colour + HOG descriptor (~20 min)
python scripts/run_object_map.py                     # object-level map + change detection (~30 min, after the DINOv2 run)
```

Results go to `results/benchmark_dinov2/` and `results/benchmark/`.

## The real robot: Booster K1 lab walks

Run on the team's two recorded walks (an hour apart, objects moved in between):
[docs/RESULTS_K1.md](docs/RESULTS_K1.md). In short:

* Camera + IMU path for both walks (walk 2 has no odometry position), joined into one map from
  63 places both walks saw (61 agree, to 0.14 m / 1.2°). Walk 1's camera path vs the robot's
  own odometry: 0.45 m RMS over about 30 m.
* Fixed wall posters seen in both walks land **4 cm** apart; 115 verified views become 8 object
  nodes; every match in a checked sample of 25 is right.
* Honest failures: a TV screen was wrongly called removed (reflections fool appearance and
  depth), and the green chair's 2.5 m move was missed because walk 1 only sees it small. The
  robot's wide 544 × 448 camera makes most objects too small to verify from crops.

```bash
python scripts/extract_k1_bag.py k1-walks/bags/walk1 data/k1/walk1 --fps 10
python scripts/extract_k1_bag.py k1-walks/bags/walk2 data/k1/walk2 --fps 10
python scripts/run_k1_walks.py data/k1 --queries data/k1/queries
```

No pictures from the recordings are in this repository (people are recognisable in them).

## Other robot recordings (LeRobot layout on Hugging Face)

```bash
objmem ingest-lerobot data/robot_raw --describe                  # what the recording contains
objmem ingest-lerobot data/robot_raw data/walk1 --episode 0 --fps 4 --hfov <hfov>
objmem ingest-lerobot data/robot_raw data/walk2 --episode 1 --fps 4 --hfov <hfov>
objmem merge-walks data/lab_walks data/walk1 data/walk2       # aligns walk 2 to walk 1 from shared views
objmem build data/lab_walks banks/lab_walks --extractor dinov2 --mode both
objmem object-map banks/lab_walks --object toolbox=toolbox.jpg --route-from 0,0 --out scene_graph.json
```

Details: [docs/DATA_GUIDE.md](docs/DATA_GUIDE.md).

## Use it on a real recording

Full guide, including recording and labelling: [docs/DATA_GUIDE.md](docs/DATA_GUIDE.md).

```bash
objmem extract-frames walk.mp4 data/lab --fps 3
objmem contact-sheets data/lab                                   # browse frames, write keyframes + labels
objmem poses data/lab --keyframes data/lab/keyframes.csv --visual-heading --hfov 67
objmem build data/lab banks/lab --extractor dinov2 --mode both
objmem query banks/lab toolbox.jpg --plot answer.png
objmem evaluate banks/lab data/lab --out results/lab --name dino_verified
objmem compare data/lab results/lab --bank frame=banks/lab_frame --bank both=banks/lab
objmem vsa banks/lab data/lab --out results/lab
objmem app banks/lab                                             # demo page at http://127.0.0.1:7860
```

- If the robot logs odometry, write `poses.csv` (frame_id, x, y, heading) from it
  instead. It is the most accurate option.
- `--hfov` is the camera's horizontal field of view in degrees. A phone's main camera
  is usually about 65–70° in landscape video; check yours.

## How it works

```
video ─► frames ─► poses (x, y, heading) ─► memory: descriptors of frames + regions, keypoints
                                                     │
query photo ─► stage 1: retrieval (descriptor similarity) ──► shortlist
             ─► stage 2: geometric verification (RootSIFT + MAGSAC++ homography)
             ─► stage 3: sightings ─► last seen (robot position, time)
                                    ─► object position (triangulated bearing rays)
```

| module | what it does |
|---|---|
| `frames.py` | samples the video at a fixed rate and keeps true timestamps |
| `poses.py` | keyframe interpolation; COLMAP alignment (Umeyama); **visual heading** from essential-matrix rotations with outlier rejection |
| `features.py` | DINOv2 (CLS / mean patch tokens, any layer), AnyLoc-style VLAD, classical colour + HOG |
| `regions.py` | multi-scale tiles or class-agnostic OWLv2 proposals |
| `memory.py` | descriptors + RootSIFT keypoints per frame, with time and position; mean-centring |
| `verify.py` | **geometric verification**: ratio-test matching, MAGSAC++ homography, degeneracy checks |
| `query.py` | the three stages; falls back to retrieval and says so when nothing verifies |
| `localise.py` | **object triangulation** from bearing rays (weighted least squares, with checks) |
| `evaluate.py` | R@K, AP, last-seen accuracy, robot/object errors, "difficult" labels, bootstrap CIs |
| `vsa.py` | compact hyperdimensional memories: binary, bundle, bind |
| `objectmap.py` | **object-level map**: fuses verified views into one node per object (depth or rays), uncertainty-scaled association, "still there?" test, moved / removed / multiple |
| `scenegraph.py` | places along the walk (loops closed), object nodes, seen-from / near edges, route planning, JSON export |
| `ingest.py` | LeRobot-layout recordings (Hugging Face) → dataset; joins several walks into one map frame |
| `rgbd_odometry.py` | camera path from colour + depth (PnP on keyframes), heading from the IMU, floor from depth; joins two walks from shared places solved in 3D |
| `synthetic.py` | ray-cast test labs with exact ground truth, object moves and lighting change |
| `viz.py`, `app.py` | floor-plan answers, top matches, score timelines; demo web page |

Why each design choice was made: [docs/METHOD.md](docs/METHOD.md).
The plan for weeks 3–8: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Known limitations

- **Smooth objects.** Low-texture objects give too few keypoints to verify. The answer
  then falls back to retrieval and is marked unverified.
- **Heading from video.** Heading estimated from 4 fps video is about 9° off on
  average, mostly at fast turns. That is why triangulation is twice as accurate with
  odometry heading. On real recordings, use the robot's odometry/IMU, or estimate
  heading from the video at a higher frame rate.
- **Object map covers the objects you ask about.** Mapping every object in the room
  needs a class-agnostic detector (OWLv2, SAM) on every frame, which is GPU work.
- **Change detection depends on recognition.** If a lighting change stops recognition
  for a whole pass, the "still there?" test can see an empty placement. More walks help.
- **Synthetic benchmark.** The scenes are flat-shaded with 2D objects. The benchmark
  tests the method and the code, not real-world performance.
- **Build time.** Re-running DINOv2 on each tile takes about 25 min per 300-frame walk
  on a laptop CPU, or about a minute on a GPU. `--extractor dinov2:region_method=pool`
  is 30x faster but much less accurate.
