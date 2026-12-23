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
pytest                         # 32 tests, about 1.5 minutes
```

## Reproduce the benchmark

```bash
python scripts/run_benchmark.py --extractor dinov2   # DINOv2-small, main results (~1 h on a laptop CPU; weights download once, under 100 MB)
python scripts/run_benchmark.py                      # classical colour + HOG descriptor (~20 min)
```

Results go to `results/benchmark_dinov2/` and `results/benchmark/`.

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
- **Synthetic benchmark.** The scenes are flat-shaded with 2D objects. The benchmark
  tests the method and the code, not real-world performance.
- **Build time.** Re-running DINOv2 on each tile takes about 25 min per 300-frame walk
  on a laptop CPU, or about a minute on a GPU. `--extractor dinov2:region_method=pool`
  is 30x faster but much less accurate.
