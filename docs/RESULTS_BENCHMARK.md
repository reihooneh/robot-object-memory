# Benchmark results (synthetic labs)

Two descriptors are reported.
- **DINOv2-small** (main), reproduced with
  `python scripts/run_benchmark.py --extractor dinov2`. Files in
  `results/benchmark_dinov2/`.
- **Classical colour + HOG**, reproduced with `python scripts/run_benchmark.py`. Files
  in `results/benchmark/`.

In each folder, `per_query.csv` holds every query of every system.

## DINOv2-small (main results)

Test labs 1 and 2, 72 queries. Region settings were chosen on tuning lab 0 (next
section).

| system | R@1 | R@5 | AP | last seen correct | robot error | object error (video / odometry heading) | time per query |
|---|---|---|---|---|---|---|---|
| A. whole frames | 0.29 [0.19, 0.40] | 0.47 [0.36, 0.58] | 0.26 | 0.07 [0.01, 0.14] | 3.17 m | – | 0.22 s |
| B. frames + regions | 0.94 [0.89, 0.99] | 0.99 [0.96, 1.00] | 0.85 | 0.64 [0.53, 0.75] | 1.05 m | 1.05 m / – | 0.23 s |
| C. B + verification | **0.99** [0.96, 1.00] | **0.99** [0.96, 1.00] | **0.87** | 0.62 [0.51, 0.74] | **0.94 m** | 1.05 m / **0.59 m** | 0.68 s |

By query kind (system C):
- **In-situ:** R@1 1.00, last seen 0.72.
- **Studio:** R@1 0.97, last seen 0.53.

**Confidence (system C).** At least one frame verified for 71% of queries. Their last
sighting was correct 84% of the time, against 10% for the rest.

**Per object (system C):**

| object | R@1 | last seen correct | verified | object error (odometry heading) |
|---|---|---|---|---|
| rocket poster | 1.00 | 1.00 | 1.00 | 0.22 m |
| coffee poster (removed after lap 1) | 1.00 | 1.00 | 1.00 | 0.34 m |
| cat poster | 1.00 | 1.00 | 1.00 | 1.13 m |
| toolbox (moved after lap 1) | 1.00 | 0.58 | 1.00 | 0.54 m |
| red bin (plain look-alike) | 0.92 | 0.08 | 0.25 | 0.80 m |
| colour wheel (smooth) | 1.00 | 0.08 | 0.00 | 1.54 m |

**What it shows:**
- **Regions.** DINOv2 on region crops finds almost every object (R@1 0.94 without
  verification).
- **Verification.** It raises R@1 to 0.99, and its main value here is the confidence
  flag. Last-seen accuracy is about the same with or without it (0.62 vs 0.64, well
  within the intervals).
- **Remaining errors.** The textured posters are always right. The misses are the
  toolbox's dim lap-2 sighting and the two smooth objects. Their later sightings are
  small or low-contrast, so they get missed, and smooth objects cannot be verified.

### Choosing the DINOv2 region setting (tuning lab 0 only)

Retrieval only (no verification), lab 0 queries (`results/dinov2_tuning_scene0.csv`):

| memory | regions described by | in-situ R@1 | studio R@1 | build time |
|---|---|---|---|---|
| frames only, CLS | – | 0.50 | 0.28 | 1 min |
| frames + tiles, 224 px | mean of patch tokens in the tile | 0.28 | 0.39 | 1 min |
| frames + tiles, 448 px | mean of patch tokens in the tile | 0.28 | 0.50 | 3 min |
| **frames + tiles, 224 px** | **DINOv2 re-run on the tile crop (CLS)** | **0.89** | **0.89** | 24 min |

**Why averaging patch tokens fails.** Averaged patch tokens inside a small tile are a
poor description of an object. The query photo is a close-up seen by the whole
network, so it is not described the same way as the region it should match.

**Disclosure.** The pooled setting was the first one run on the test labs (system C
R@1 0.69, last seen 0.47) before this comparison was made. The crop setting was then
chosen on lab 0 alone and the test labs were run once more.

**Compact memories with DINOv2** (test labs, place level):

| method | D | memory | R@1 | R@5 | last seen |
|---|---|---|---|---|---|
| random ranking | – | – | 0.10 | 0.40 | – |
| exact float16 | – | 14.8 MB | 0.94 | 0.99 | 0.64 |
| binary | 1024 | 2.5 MB | 0.90 | 1.00 | 0.61 |
| binary | 4096 | 9.9 MB | 0.96 | 0.99 | 0.60 |
| bundle | 1024 | **7.8 kB** | **0.86** | 0.97 | 0.42 |
| bind | 4096 | 512 B | 0.53 | 0.83 | 0.26 |
| bind | 16384 | 2 kB | 0.71 | 0.93 | 0.28 |

With DINOv2, one bundled hypervector per place keeps 91% of exact R@1 at 1/1,900 of
the memory. Binding the whole walk into 2 kB still gives R@1 0.71 against 0.10 for
chance.

---

# Classical colour + HOG descriptor

The rest of this page uses the classical descriptor.

## Protocol

**Scenes.** Three rendered labs (seeds 0, 1, 2). Each is 10 m × 7 m with a central
bench, and each has different wall textures, image noise, lighting jitter and query
photos. In every scene:
- The camera walks two laps (301 frames at 4 fps, 640×480, 70° field of view).
- After lap 1, the **toolbox moves** to the bench and the **coffee poster is
  removed**.
- Lap 2 has **dimmer, warmer light** (80% brightness).
- A **look-alike red bin** is always present.

**Ground truth.**
- An object counts as visible when it covers at least 1% of the frame.
- Frames where it covers 0.1–1% are *difficult*. They are neither right nor wrong in
  the rankings, and a last sighting that lands on a later difficult frame still counts
  as correct.

**Poses.** These are what a real recording would have: positions interpolated from
keyframes every 2 s, and heading estimated from the video. Exact poses are used only
for the "odometry" comparison.

**Queries.** 6 objects × 3 photos × 2 kinds = 36 per scene.
- *In-situ*: a new viewpoint in the room, 1.0–1.8 m away, under different light.
- *Studio*: the object alone, warped and re-lit, on an unrelated cluttered background.

**Tune/test split.**
- **Scene 0 is for tuning only.** Every setting (verification thresholds, heading
  window) was chosen there.
- **Scenes 1 and 2 are the test set.** They were run once with fixed settings, and
  their results are pooled (72 queries).

**Descriptor.** The classical colour + HOG descriptor, so the benchmark runs anywhere.

## Main comparison (test scenes, 72 queries)

| system | R@1 | R@5 | AP | last seen correct | robot error (m) | latency |
|---|---|---|---|---|---|---|
| A. whole frames, retrieval only | 0.33 [0.22, 0.44] | 0.51 [0.40, 0.62] | 0.29 | 0.28 [0.18, 0.39] | 2.43 [1.92, 2.98] | 12 ms |
| B. frames + regions, retrieval only | 0.65 [0.54, 0.76] | 0.78 [0.68, 0.88] | 0.46 | 0.28 [0.18, 0.39] | 1.78 [1.32, 2.29] | 47 ms |
| C. B + geometric verification | **0.86** [0.78, 0.93] | **0.92** [0.85, 0.97] | **0.55** | **0.53** [0.42, 0.64] | **1.25** [0.82, 1.72] | 0.49 s |

By query kind (system C): in-situ R@1 0.92, last seen 0.58. Studio R@1 0.81,
last seen 0.47. Full tables: `results/benchmark/tables.md`.

### What the comparison shows

1. **Regions vs whole frames.** Regions double R@1 (0.33 → 0.65). Studio photos,
   where the background cannot help, gain the most (0.17 → 0.56).
2. **Verification and last seen.** Retrieval alone gets last seen right only 28% of
   the time, with or without regions. The reason: a single false match *after* the
   true last sighting is enough to be wrong. Verification raises this to 53%, because
   it removes those false matches.
3. **Confidence.** For 67% of queries at least one frame verified. Among those, last
   seen is correct **77%** of the time. Among the rest, only **4%**. Reporting
   "verified" vs "best guess" is therefore meaningful: the system knows when it
   doesn't know.
4. **Cost.** Verification adds about 0.4 s per query on a laptop CPU, for 40–200
   candidate frames.

## Per object (system C)

| object | R@1 | last seen correct | verified | object error, video heading | object error, odometry heading |
|---|---|---|---|---|---|
| rocket poster | 1.00 | 1.00 | 1.00 | 1.01 m | 0.34 m |
| coffee poster (removed after lap 1) | 1.00 | 0.92 | 1.00 | 1.21 m | 0.41 m |
| cat poster | 0.92 | 0.75 | 1.00 | 1.34 m | 1.19 m |
| toolbox (moved after lap 1) | 0.83 | 0.42 | 0.75 | 0.44 m | 0.61 m |
| red bin (look-alike, plain) | 0.58 | 0.08 | 0.25 | 1.50 m | 1.39 m |
| colour wheel (smooth) | 0.83 | 0.00 | 0.00 | – | – |

- **Textured objects are found reliably.**
- **The toolbox is harder.** Its true last sighting is in the dimmer lap 2, where
  fewer keypoints verify.
- **The plain red bin and the smooth colour wheel almost never verify.** That is the
  method's main limitation and the clearest target for future work. Ideas: learned
  local features, or dense DINOv2 patch matching instead of SIFT.

## Object position

On queries whose last sighting was found (system C):

| estimate | mean error |
|---|---|
| robot position at the sighting | 2.79 m [2.56, 3.03] |
| triangulated, heading from the video | 1.08 m [0.95, 1.21] |
| triangulated, heading from odometry | **0.63 m** [0.49, 0.77] |

The rays only cross well when there is enough baseline. In 30 of the 38 found
sightings, the rays spread too little, so the estimate used the single-ray fallback:
1.5 m along the best ray. For the 8 sightings with enough spread to triangulate, the
error with odometry heading was **0.35 m**.

### Heading accuracy

Mean error against the exact heading. The same on all three scenes, within 0.5°:

| source | mean | median |
|---|---|---|
| direction of travel (keyframes only) | 24.3° | – |
| **visual heading** (essential-matrix rotation + travel correction) | 9.2–9.7° | 7.0–8.5° |

Frame-to-frame rotation is very precise (median 0.15° per step). Most of the
remaining error comes from fast turns at corners, where 4 fps leaves little overlap
between frames. Keyframe positions themselves are accurate: 0.02 m mean, 0.37 m
worst case.

## Compact memories

Test scenes, scored per place (5 frames), pooled:

| method | D | memory | R@1 | R@5 | last seen |
|---|---|---|---|---|---|
| random ranking | – | – | 0.10 | 0.40 | – |
| exact float16 | – | 77.8 MB | 0.68 | 0.86 | 0.32 |
| binary | 1024 | 2.5 MB | 0.61 | 0.83 | 0.28 |
| binary | 16384 | 39 MB | 0.68 | 0.85 | 0.31 |
| bundle | 1024 | 7.8 kB | 0.33 | 0.60 | 0.18 |
| bundle | 4096 | 31 kB | 0.40 | 0.60 | 0.21 |
| bind | 4096 | 512 B | 0.18 | 0.51 | 0.13 |
| bind | 16384 | 2 kB | 0.33 | 0.65 | 0.21 |

- **Binary.** Binary hypervectors at D = 1024 keep 90% of exact R@1 at 1/30 of the
  size. At D = 16384 they match exact search.
- **Bundle.** A whole place in one hypervector (10,000× smaller) keeps about half of
  R@1, and is still 3–4× above chance.
- **Bind.** Binding everything into one vector works only at large D. Its capacity is
  limited by the number of stored items (about 60 tiles per frame × 300 frames). This
  fits the √(items / D) noise argument.
- **Next step.** Store fewer, more object-like items per frame, for example OWLv2
  proposals instead of every tile. These compact memories use retrieval only;
  combining them with verification is future work.

## Limits of this benchmark

- **Rendering.** Flat shading, 2D objects and no motion blur. The absolute numbers
  will differ on real data; the *comparisons* between systems are the point.
- **Sample size.** 72 queries. The intervals are given so that small differences are
  not over-read.
- **Descriptor.** The classical descriptor is deliberately weak. Rerun with
  `--extractor dinov2` to measure the stronger features (one command; needs internet
  once).
