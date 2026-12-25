# Results: the Booster K1 lab walks (real robot)

Data: the team's private Hugging Face dataset `Western-Sydney-University/BoosterK1`. It holds two
walks of a Booster K1 humanoid through the ICNS lab on 17 December 2026, about an hour apart,
with a few objects moved in between. The recordings are ROS 2 bags: 544 × 448 colour and depth
at 20 per second, the motion sensor (IMU), joints and odometry. People are recognisable in the
recordings, so **no picture from them is included in this repository**. Only numbers and object
positions are here (`results/k1_walks/`).

Reproduce (team members, after `hf download`):

```bash
python scripts/extract_k1_bag.py k1-walks/bags/walk1 data/k1/walk1 --fps 10
python scripts/extract_k1_bag.py k1-walks/bags/walk2 data/k1/walk2 --fps 10 --slice 1/2   # long bag: two halves
python scripts/extract_k1_bag.py k1-walks/bags/walk2 data/k1/walk2 --fps 10 --slice 2/2
python scripts/extract_k1_bag.py x data/k1/walk2 --merge 2
python scripts/run_k1_walks.py data/k1 --queries data/k1/queries
```

## 1. Data as used

| | walk 1 | walk 2 |
|---|---|---|
| duration | 108 s | 178 s |
| frames extracted (10 per second, each with depth) | 1,070 | 1,742 (2 without depth) |
| frames in the memory (every 4th) | 268 | 436 |
| camera | 544 × 448, fx = fy = 204.3 px, 106° wide, no distortion | same |
| head joints | yaw and pitch within ±0.4° of 0 (head fixed) | yaw within 0.3°, pitch 0.6–1.8° |
| robot odometry position | works | frozen (custom walking mode) |

## 2. Where the robot was

Walk 2 has no odometry position, so both walks use the same method: the camera supplies how far
the robot moved (RGB-D odometry, `objmem/rgbd_odometry.py`) and the motion sensor plus head yaw
supply the direction.

| check | result |
|---|---|
| frames matched by the camera odometry | walk 1: 100%, walk 2: 99.9% (median 183 / 211 matching points) |
| walk 1: camera path vs the robot's own odometry | 0.45 m RMS after a rigid fit (camera path 30.1 m, odometry 28.0 m, sampled once a second) |
| joining walk 2 to walk 1 (63 places both walks saw, solved in 3D from depth) | 61 of 63 places agree, to 0.14 m and 1.2° |
| the team's camera map of the lab, for comparison | our start and end points form the same triangle, about 10–15% smaller (scale not resolved: there is no motion capture) |

On a rendered lab with a known path, the same method (camera + simulated drifting IMU) tracks a
two-lap 88 m walk to 0.13–0.19 m. The camera alone gives errors of metres: one badly matched
step at a sharp turn bends the whole path, and the IMU heading removes that.

## 3. Objects

Query photos were cut from the recordings themselves: there are no separate photos of the
objects. The system's verdict is compared with what can be seen in the pictures, checked by eye.

| object | query from | system | checked by eye |
|---|---|---|---|
| wall posters (fixed) | walk 1 | **present**, in both walks, one object from 57 views | right. Placed from walk 1 alone and from walk 2 alone, the two positions are **4 cm** apart |
| clock and pipes (fixed) | walk 1 | **uncertain**: not recognised from some later angles, but depth sees the wall still at the spot | right not to call it removed (without the depth check it would have been "removed"). Walk 1 vs walk 2 positions 0.53 m apart (only 4 walk-2 views) |
| TV screen (fixed) | walk 1 | **removed** | **wrong**. The screen shows reflections of the ceiling lights, which change with viewpoint, so it stops matching (36–60 matching points in walk 1, 0–7 in walk 2) and depth reads the reflected lights as far away |
| black crate with logo | walk 2 | present, walk 2 only (10 views) | the crate is also in walk 1 at the same spot, seen edge-on and small, and not recognised there |
| green chair | walk 2 (close-up) | present at its walk-2 spot (8 views) | **moved about 2.5 m**: placed by hand from depth in two walk-1 views, which agree within 0.20 m. The move was not detected, because walk 1 shows the chair from the front, small, and gets no match |
| foam-mat stack (two views) | walk 2 | present; the two queries land 0.43 m apart | the same stack seen from two sides. Walk 1 never shows the spot clearly |
| desk cabinet | walk 2 | present (1 view) | fixed; walk 1 never looks at it |
| chair, cabinet, crate, ball as seen in walk 1 | walk 1 | not recognised | too small: 75–120 px crops with 45–90 keypoints reach 8–11 matching points, under the 12 needed |

Every verified match in a sample of 25 (six objects, including the weakest at exactly 12
points) shows the right object.

**Counting:** frame-by-frame labelling would put these objects on the map 115 times (one entry
per verified view). The object map makes 8 nodes from 8 queries for 7 physical objects, the two
foam-mat views being one stack.

## 4. What this shows

1. **The pipeline runs end to end on the real robot.** That covers bags to frames, camera and
   IMU path, two walks joined in one map, memory, object nodes and change verdicts.
2. **Pose and fusion hold up.** Fixed posters seen in two walks an hour apart land 4 cm apart,
   and the walks join with 61 of 63 shared places agreeing.
3. **The camera's view limits recognition.** At 544 × 448 over 106°, a chair at 2 m is about
   100 pixels wide: too few keypoints to verify. Close-up photos taken for the purpose (the
   project's original plan), a higher-resolution stream, or dense matching are needed.
4. **Change detection needs two guards on real data.** One guard is the depth check, which
   stopped a false "removed" for the clock. The other is a guard against reflective surfaces,
   which fool both appearance and depth, and is still open. The one real move that is visible
   (the chair) was missed because it was never recognised in walk 1.

## 5. Settings used, and how the walks were used

Everything as in the synthetic benchmark, except: heading uncertainty 3° (IMU) for the merge
gate, and two real-data checks switched on (`check_appeared`, `depth_confirms_removal`).

This is **not a held-out evaluation**. The first run on these walks used small walk-1 crops as
queries; four of them were not recognised, and the TV was called "removed". After that run, two
things were added: the depth check, and more queries (close-ups from walk 2, a second view of the
foam mats, and the clock as another fixed object). The TV's verdict did not change; the clock
was first run with the check on, and without it would have been called "removed" (its spot was
vacated by the miss test). No threshold was changed to fit
these walks, and every verdict is listed above, wrong ones included. There is no labelled
ground truth yet: the "checked by eye" column is the reference until the team confirms which
objects were moved.
