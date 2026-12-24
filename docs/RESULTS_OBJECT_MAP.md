# Results: object-level map

Reproduce with `python scripts/run_object_map.py` (after `run_benchmark.py --extractor dinov2`).
Raw files: `results/object_map/` (`per_query.csv`, `summary.csv`, `per_object.csv`,
`status_confusion.csv`, `scene_graph_lab1.json`, `route_lab1_toolbox.json`).
Method: [METHOD.md section 11](METHOD.md) and [MAPPING_BACKGROUND.md](MAPPING_BACKGROUND.md).

## Protocol

* Same three synthetic labs and query photos as the main benchmark; the full system
  (DINOv2 regions + verification) finds the verified frames, and `objectmap.py` builds
  the object node. Depth comes from a simulated stereo camera (noise grows with the
  square of distance; nothing beyond 8 m), written by `synthetic.add_depth`.
* Truth per object: toolbox **moved** (south wall in lap 1, north face of the bench in
  lap 2), coffee poster **removed** after lap 1, the other four **present** and unchanged.
* A predicted placement matches a true one within 1.0 m. "Change correct": each matched
  placement is correctly called vacated or still occupied. "Status correct": the
  object's overall status (present / moved / removed / multiple / not found) is right.
  "Current location correct": right place now, or correctly "nowhere" for the removed poster.
* Four set-ups: position from depth or from crossing rays; heading from odometry (what
  the K1's IMU gives) or estimated from the video. The merge distance uses the heading
  uncertainty: 2° for odometry and 10° for video. The 10° value is the mean video-heading
  error measured on the tuning lab.

### How the test labs were used (disclosure)

Lab 0 tuned everything. The two association rules (merge distance scaled by object size,
at most 3 looks per pass) were designed while looking at 12 lab-1 queries. So **lab 2 is
the fully held-out lab** and is reported on its own below. The test labs were then run
three times, and every run is kept:
`object_map_v1_first_test_run/` → `object_map_v2_gate/` (merge distance scaled by heading
uncertainty, chosen on lab 0: it raised lab-0 count accuracy from 0.80 to 0.96) →
`object_map/` (bug fix: two placements counted as occupied together used the time a
placement was *found* empty instead of when it was last *seen*).

## Main result: one object, not twelve

Mean number of map entries for one real object (72 test queries, depth + video heading):

| method | entries per real object |
|---|---|
| every verified frame becomes an object | **12.5** |
| every sighting (one pass of the robot) becomes an object | 1.61 |
| **object map (this work)** | **1.02** |

## All set-ups

**Test labs 1 + 2** (72 queries):

| setup | objects per real object | count exactly 1 | placement precision | placement recall | placement error | change correct | status correct | current location correct |
|---|---|---|---|---|---|---|---|---|
| depth + odometry heading | 1.00 | 1.00 | 1.00 | 0.69 | 0.05 m | 0.83 | 0.57 | 0.57 |
| depth + video heading | 1.02 | 0.98 | 0.98 | 0.69 | 0.30 m | 0.76 | 0.50 | 0.51 |
| no depth + odometry heading | 1.00 | 1.00 | 0.81 | 0.55 | 0.28 m | 0.80 | 0.42 | 0.47 |
| no depth + video heading | 1.10 | 0.90 | 0.25 | 0.23 | 0.59 m | 0.89 | 0.35 | 0.31 |

**Lab 2 only** (36 queries, never looked at during development):

| setup | objects per real object | count exactly 1 | placement precision | placement recall | placement error | change correct | status correct | current location correct |
|---|---|---|---|---|---|---|---|---|
| depth + odometry heading | 1.00 | 1.00 | 1.00 | 0.71 | 0.05 m | 0.79 | 0.58 | 0.58 |
| depth + video heading | 1.04 | 0.96 | 0.97 | 0.71 | 0.25 m | 0.64 | 0.44 | 0.47 |
| no depth + odometry heading | 1.00 | 1.00 | 0.76 | 0.52 | 0.34 m | 0.73 | 0.36 | 0.44 |
| no depth + video heading | 1.15 | 0.85 | 0.29 | 0.29 | 0.64 m | 0.91 | 0.36 | 0.36 |

**Tuning lab 0** (36 queries):

| setup | objects per real object | count exactly 1 | placement precision | placement recall | placement error | change correct | status correct | current location correct |
|---|---|---|---|---|---|---|---|---|
| depth + odometry heading | 1.00 | 1.00 | 1.00 | 0.71 | 0.05 m | 0.90 | 0.64 | 0.64 |
| depth + video heading | 1.00 | 1.00 | 1.00 | 0.71 | 0.34 m | 0.90 | 0.64 | 0.64 |
| no depth + odometry heading | 1.00 | 1.00 | 0.77 | 0.48 | 0.23 m | 0.90 | 0.47 | 0.50 |
| no depth + video heading | 1.08 | 0.92 | 0.37 | 0.33 | 0.65 m | 0.91 | 0.36 | 0.31 |

"Found" (at least one verified frame) is 0.71 in every set-up: the red bin (found 25%)
and the colour wheel (never) are too plain for keypoint verification, so 21 of 72 test
queries end as "not recognised". Status and current-location scores count those as wrong.
Among found objects, status is correct in 36 of 51 queries (0.71).

## Per object (test labs, depth + video heading)

| object | truth | found | entries per frame | object-map entries | status correct | current location correct |
|---|---|---|---|---|---|---|
| toolbox | moved | 1.00 | 8.2 | 1.00 | 0.58 | 0.58 |
| red_bin | present | 0.25 | 0.5 | 1.00 | 0.17 | 0.17 |
| coffee | removed | 1.00 | 14.2 | 1.00 | 0.83 | 0.83 |
| cat | present | 1.00 | 32.3 | 1.08 | 0.42 | 0.50 |
| rocket | present | 1.00 | 19.5 | 1.00 | 1.00 | 1.00 |
| colorwheel | present | 0.00 | 0.0 | nan | 0.00 | 0.00 |

## Status confusion (test labs, depth + video heading)

| true \ predicted | moved | multiple | not_found | present | removed |
|---|---|---|---|---|---|
| moved | 7 | 0 | 0 | 3 | 2 |
| present | 0 | 1 | 21 | 19 | 7 |
| removed | 0 | 0 | 0 | 2 | 10 |

## What this shows

1. **Fusing views fixes the counting problem.** One object stays one node (1.00–1.02 per
   real object with depth), where frame-by-frame labelling gives 12.5.
2. **Depth matters most for where things are.** With depth and odometry heading every
   placement is within about 5 cm (precision 1.00). Without depth, crossing rays work with
   odometry heading (0.28 m) but break down with 10° video-heading noise (precision 0.25).
3. **The robot's own heading beats heading from video.** With depth, placement error is
   0.05 m with odometry against 0.30 m with video heading. The K1's IMU should be used.
4. **Change detection works when recognition works.** The removed poster is called
   removed in 10 of 12 queries and the moved toolbox moved in 7 of 12. The errors come
   from the same place as the main benchmark's failures. When the dimmer lap-2 light
   stops recognition for a whole pass, the test sees an empty placement: 7 "present"
   queries were wrongly called removed. More passes (walks) make the test stronger.
5. **The weak spot is the same as before: plain objects.** Without keypoints there is
   nothing to verify. Dense DINOv2 patch matching, or a learned matcher, is the next step.
