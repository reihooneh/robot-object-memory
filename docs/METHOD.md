# Method

This page explains what each stage does and why it was designed that way.

## 1. Frames and time

The walk is sampled at a fixed rate (default 3 frames per second). A frame is taken
whenever the video clock passes the next sample time, so timestamps stay correct for
phone videos with a variable frame rate. Frames are resized so the long side is 640 px,
which is plenty for DINOv2 at 224 px and keeps the memory small. Optionally, blurry
frames (low variance of the Laplacian) can be skipped with `--min-sharpness`.

## 2. Where was the robot? (poses)

Each frame needs an (x, y) position in metres on the floor plan. There are three options.

**Keyframes.** You mark the position of a few frames by hand (every corner, every
turn, every few metres on long straight stretches). Positions in between are linearly
interpolated *in time*. This assumes a roughly steady walking speed between keyframes.
On the synthetic lab, with a keyframe every 2 s, the interpolation error is 0.02 m on
average and 0.37 m at worst (at corners).

**Robot odometry.** If the K1 logs its pose, write `poses.csv` directly. This is the
best option when available.

**COLMAP structure-from-motion.** COLMAP reconstructs the camera path up to an unknown
scale, rotation and translation. `objmem poses --colmap` does three things:
1. Reads the camera centres, C = −Rᵀt (COLMAP stores world-to-camera rotations).
2. Projects them onto their best-fit plane. The camera stays at about the same height,
   so the path is roughly planar.
3. Fits a 2D similarity transform (scale, rotation, translation) to at least 3
   hand-placed control points with the Umeyama least-squares method.

Mirrored solutions are also tried, because the plane projection has an arbitrary
handedness. The control-point RMSE is printed, so you know how good the alignment is.

### Heading: where the camera points

Locating the object needs the camera's heading, not just its position. Keyframes give
only the direction of travel, and a person or robot scanning a room looks left and
right of that by tens of degrees (24° average error on the benchmark).
`--visual-heading` estimates heading from the video in three steps.

1. **Rotation between frames.** For each pair of consecutive frames, the essential
   matrix is estimated from RootSIFT matches (five-point method inside RANSAC), and
   the yaw rotation is recovered. Its sign convention is checked in the tests against
   rendered turns.
2. **Outlier rejection.** A step that differs from the median of its neighbours by
   more than 4° is replaced by that median. Turning is smooth, and a few bad steps
   would otherwise add up to tens of degrees of drift. Bad steps happen at fast turns
   with little overlap, or when the view is one flat, featureless wall (a known
   degenerate case for the essential matrix).
3. **Drift correction.** The integrated yaw is anchored to the direction of travel by
   a sliding 10 s circular mean of their difference. Short head turns come from the
   video; the slow average comes from the walk.

Result on the benchmark: 9° mean error instead of 24°. Robot odometry or IMU heading
is still better, so use it when available.

## 3. Descriptors

All descriptors are L2-normalised, so cosine similarity is a dot product.

| extractor | what it is | when to use |
|---|---|---|
| `classical` | HSV colour histogram (16×4×4 bins, Hellinger) + HOG shape | baseline; runs anywhere, no download |
| `dinov2` | DINOv2 ViT features; `pooling` = `cls`, `mean` (of patch tokens) or `cls+mean` | main method |
| `vlad` | AnyLoc-style: DINOv2 patch tokens → hard-assignment VLAD with a vocabulary of k clusters learnt from *your* recording | strong whole-frame place descriptor |

**DINOv2 details**
- Frames are resized so the short side is `image_size` (default 224), with both sides
  rounded to multiples of 14 (the patch size).
- Frames are **not centre-cropped**, unlike the standard preprocessing, so objects
  near the image edges are kept.
- Models: `facebook/dinov2-small` (default), `-base`, `-large`, `-giant`, and the
  `facebook/dinov2-with-registers-*` variants. Register tokens are skipped
  automatically. Example: `--extractor dinov2:model_name=facebook/dinov2-base`.
- `layer` selects an intermediate block, since AnyLoc found intermediate layers better
  for place recognition. Example: `--extractor dinov2:layer=9`.

**Simplifications compared with AnyLoc.** AnyLoc uses the ViT-G/14 model, the "value"
facet of layer 31 and a domain vocabulary. Here the token outputs are used, with any
DINOv2 size and any layer. It is the same idea in a lighter form. Write "AnyLoc-style"
in your report, not "AnyLoc".

**NetVLAD.** NetVLAD is not included because it needs separately trained weights. To
add it, subclass `Extractor` in `features.py`: implement `embed(images) -> [N, D]`,
L2-normalised, and `config()`. Then register the class in `make_extractor`. Everything
else (memory, evaluation, VSA) works unchanged.

## 4. Regions: why and how

A whole-frame descriptor answers "is this the same *place*?" A query photo of a toolbox
asks "is this the same *object*?" When the toolbox fills 5% of a frame, the frame
descriptor is mostly about walls and floor. The synthetic results show this directly:

- With whole frames, a photo of the toolbox taken *in the room* best matches frames of
  the same wall even when the toolbox was not there yet. That is place matching, not
  object matching.
- A photo on a different background matches poorly.

So the memory can also store **regions**:
- **tiles**: square windows of 50% and 33% of the frame height, overlapping by half
  (63 per 640×480 frame).
- **owlv2**: up to 20 class-agnostic boxes from OWLv2's objectness head, after
  non-maximum suppression. OWLv2 pads images to a square, so its boxes are converted
  using the padded side.

With DINOv2 there are two ways to describe a region.

**`region_method=crop`** (the default) crops the region and runs DINOv2 on it, keeping
the CLS token. Each region is then described the same way as the close-up query photo.

**`region_method=pool`** averages the patch tokens inside the region from one pass
over the whole frame. It is about 30x faster to build. Because pooled regions are mean
patch tokens, whole images must also use `pooling=mean`; the code checks this.

On the tuning lab, crop reached R@1 0.89 and pool 0.28–0.39. Pool lost because a
small tile is only a handful of low-resolution patches, which does not look like a
close-up of the object (results/dinov2_tuning_scene0.csv). Crop costs about 25 min per
300-frame walk on a laptop CPU, or about a minute on a GPU.

A frame's score is the best score of any of its entries (whole frame or region).

## 5. Centring

The descriptors of one building share a large common component, so all cosine
similarities end up close together. The memory's mean descriptor is subtracted from
every memory and query vector, which are then re-normalised. The mean comes from the
memory only, never from queries. Turn this off with `--no-center` to measure its effect.

## 6. Geometric verification

Descriptor similarity says "these look alike". Verification asks a stricter
question: can many distinctive points of the query be mapped onto the frame by **one
consistent geometric transformation**? A look-alike object or a patch of wall almost
never passes.

1. **RootSIFT keypoints** for every memory frame, computed once at build time.
   - RootSIFT is SIFT with Hellinger normalisation, which matches better than plain
     SIFT.
   - CLAHE contrast normalisation is applied first, so dimmer frames still give
     keypoints.
   - The contrast threshold is lowered (0.02 instead of 0.04) to keep keypoints on
     low-texture indoor surfaces.
2. **Candidates.** The top 40 frames by descriptor score, plus every frame within 50%
   of the best score, capped at 200 (or `--verify-all`).
3. **Matching.** Lowe's ratio test (0.8), with at most one query point per frame
   point.
4. **Model fit.** A homography fitted with MAGSAC++, at a 6 px inlier threshold. A
   homography is exact for flat things (labels, posters, the face of a box) and a good
   approximation for a box seen from the front.
5. **Rejecting implausible fits:**
   - mirror images
   - scale changes beyond 1000×
   - extreme stretching (singular value ratio above 8)
   - inliers all on a line or in one spot
6. **Verified sightings.** Frames with at least 12 inliers. This was chosen on the
   tuning scene, where any value from 8 to 12 gave the same accuracy.
7. **Fallback.** If nothing verifies, the answer comes from retrieval alone and is
   reported as **not verified**.

Verified frames rank above unverified ones (by inlier count). Their inlier positions
also show *where in the frame* the object is, which the next section uses.

## 7. Locating the object

Each frame of a sighting gives a ray on the floor plan, starting at the robot:

    bearing = heading − atan((u − W/2) / f),   f = (W/2) / tan(hfov / 2)

Here u is the horizontal pixel of the object's centre: the median of the inliers, or
the centre of the best region.

**Triangulation.** Rays from frames up to 1.5 s around the last sighting (with at
least 6 inliers) are intersected by weighted least squares:

    minimise Σ w_i ‖(I − d_i d_iᵀ)(X − p_i)‖²

The weights are the inlier counts.

**When it falls back to a single ray.** A crossing point is accepted only if all of
these hold:
- the rays spread by at least 4°
- the system is well conditioned
- the point lies in front of the cameras
- it is within 8 m

Otherwise the estimate is 1.5 m along the best ray, labelled `ray`, so the reader
knows it is weaker.

## 8. From scores to "last seen"

1. **Describe the query.** The query photo is described as a whole and as a 60% centre
   crop, and each frame keeps its best match to either view.
2. **Keep likely sightings.**
   - **If anything verified** (section 6): the verified frames are the sightings.
   - **Otherwise:** frames scoring at least `rel_threshold` × (best score) count as
     possible sightings. The default is 0.85.
3. **Group them.** Kept frames less than `max_gap_s` (2 s) apart are grouped into one
   sighting.
4. **Answer.** The **last sighting** is the answer.
   - **Robot position:** where the robot was at that sighting's best frame.
   - **Object position:** triangulated as in section 7.
   - **Confidence:** the answer is marked *verified* or *not verified*.

Why a relative threshold for the fallback? Score scales differ between extractors and
queries, but "close to the best match" is meaningful for all of them. The threshold
sweep in every evaluation shows how sensitive the unverified answer is.

Without verification, last-seen accuracy stays low however good the retrieval is. One
false match *after* the true last sighting is enough to be wrong, and the more frames
a walk has, the more likely such a match becomes. Verification attacks exactly this.

Optional temporal smoothing (`--smooth 3`) removes one-frame spikes. On the synthetic
lab it hurt, because real sightings there are often only 1–4 frames long. Test it on
your own data before using it.

## 9. Evaluation

See the docstring of `objmem/evaluate.py` for exact definitions. In short:

- **R@K**: one of the top K frames truly shows the object.
- **AP**: average precision of the whole ranking, i.e. are *all* the frames showing the
  object near the top?
- **last_ok**: the predicted last sighting overlaps the true last sighting in time,
  within 1 s.
- **robot_err_m**: distance from the reported position to the nearest robot position
  during the true last sighting.
- **object_err_m**: distance from the reported *robot* position to the object (needs
  `objects.csv`).
- **objloc_err_m**: distance from the *estimated object position* to the true one.
- **Difficult frames** (`difficult = 1` in labels.csv): the object is barely visible.
  They are left out of the rankings. A last sighting that lands on a later difficult
  frame still counts as correct, because the object really was there.

Every mean comes with a 95% bootstrap interval over queries. With 20–40 queries the
intervals are wide, which is a good reminder not to over-read small differences.

## 10. Compact memories (vector symbolic architecture)

**Encoding.** Descriptors become D-bit bipolar hypervectors by sign random projection,
h = sign(Pᵀx), with P a fixed Gaussian matrix. For two vectors at angle θ, the expected
hypervector similarity is 1 − 2θ/π (Charikar, 2002), so similarity is preserved. The
unit tests check this numerically.

**Places.** The walk is cut into places of `cell_frames` consecutive frames (default 5),
and each place gets a random hypervector.

| method | memory | how a place is scored |
|---|---|---|
| exact | N × D_in × 2 bytes | best cosine of any entry in the place |
| binary | N × D bits | best hypervector similarity of any entry |
| bundle | places × D bits | similarity to the place's majority-vote hypervector |
| bind | **D bits total** | M = Σ item ⊗ place; unbind M ⊗ q and compare with each place vector |

Binding is element-wise multiplication. Bipolar vectors are their own inverse, so
(M ⊗ q) · p_c = M · (q ⊗ p_c). The place vectors can be regenerated from the random
seed, so they cost no storage.

The noise in `bind` grows like √(items / D). That is why `--items-per-frame` exists:
storing fewer, better items should help. The current selection rule (regions least
similar to their whole frame) is simple and did **not** work well on the synthetic lab.
A better selection rule, for example OWLv2 objectness, is a good experiment.

All methods, including exact, are scored at **place** level, so the comparison is
fair. Place-level recall is easier than frame-level recall, so compare these numbers
only with each other. A "random ranking" row gives the chance level.


## 11. Object-level map and change detection

Background and related work: [MAPPING_BACKGROUND.md](MAPPING_BACKGROUND.md).
Code: `objectmap.py`, `scenegraph.py`. Results: [RESULTS_OBJECT_MAP.md](RESULTS_OBJECT_MAP.md).

Labelling frames one by one puts an object on the map once per view (a chair seen from
20 angles becomes 20 chairs). The object map fuses views into one node per object.

**Detections.** Every frame that passes geometric verification (12+ inliers) gives the
object's image position (median of the inlier keypoints). With depth, the median depth
at the inliers turns it into a floor-plan point:
p = robot + z·forward + ((u − W/2)·z/f)·right. The matched area's width in metres
(inlier spread × z / f) estimates the object's size.

**Tracks → placements.** Detections less than 2 s apart form a track (one pass). Each
track's position is the inlier-weighted median of its depth points, or the crossing
of its rays without depth. Tracks join an existing placement when they are closer than a
gate made of three terms. The first is a base radius (0.8 m). The second is the heading
uncertainty: a heading error σ moves a point seen from range r by about σ·r, so the gate
grows by 2σ·r, as in a Mahalanobis gate. The third is the object's size: 0.6 × the sum of
the two widths, because partial views of a large poster land on different parts of it.
Bearing-only tracks join when the joint triangulation is consistent (every ray within
the same gate). A final pass merges placements that ended up overlapping.

**Is it still there?** For each placement, a *look* is a frame from roughly where the
object was recognised before, meaning within 30° of direction and within 35% + 0.3 m of
distance. The placement must be at least 6° inside the image edge and, with depth, unblocked.
Every look is verified with the query's own keypoints. Up to the last detection, the
fraction of looks that recognised it estimates the per-look hit rate r (with a +1/+2
prior). After it, k empty looks would happen with probability (1 − r)^k if the object
were still there. Looks within one pass are correlated, so each pass counts for at most 3.
Below 5% (and with at least 3 empty looks) the placement is **vacated**.

**Objects.** Placements whose best inlier count is under 35% of the strongest are kept
but flagged as look-alikes. A placement is known to be occupied from its first to its
last sighting if it was later found empty, and to the end of the walk otherwise. If two
placements are known to be occupied at the same time, they are two objects (*multiple*).
Otherwise, an old vacated placement plus a newer one means *moved*. One vacated
placement and nothing else means *removed*, and one occupied placement means *present*.
If an old placement was never re-checked, the answer is marked ambiguous: the object
was moved, or there is a second copy.

**Scene graph.** Place nodes every 1 m along the walk; a frame within 0.7 m of a known
place reuses it, so later laps close the loop. Edges join places visited one after
another. Each object links to the place it was best seen from and to objects within
1.5 m. `route_to` runs Dijkstra over the place graph and returns the path, the place to
stand at, and the direction to look. The graph is saved as node-link JSON.


## 12. Camera path from colour + depth (RGB-D odometry)

Code: `rgbd_odometry.py`. For a robot without usable odometry (walk 2 of the K1 walks).
SIFT keypoints (CLAHE first) in a keyframe are lifted to 3D with depth; matched in the current
picture (ratio 0.8); the camera motion is solved with PnP + RANSAC (2 px), refined with
Levenberg-Marquardt on the inliers. A new keyframe starts after 0.25 m or 10° of motion, or when
fewer than 80 points match; if the keyframe fails, the previous picture is tried; if both fail,
the last motion is repeated and the frame is flagged. The floor is found in the depth images
(RANSAC plane, 2 cm), giving "up"; the path and the viewing direction are projected onto it
(x, y, heading, pitch).

With a heading from the robot's own sensors (IMU yaw + head yaw), the path is re-integrated:
each step's floor displacement is measured in the previous camera's own floor frame (forward,
left) and turned by the sensor heading. One bad step can then shorten or lengthen the path a
little, but no longer bend everything after it. On a rendered 88 m two-lap walk: camera only,
errors of metres; camera + simulated IMU (1° per minute drift), 0.13–0.19 m mean.

## 13. Joining two walks

`relocalise_walk`: for every 4th frame of walk B, the most similar frames of walk A (global
descriptor) are tried; A's depth + PnP gives B's camera pose in A's camera exactly, and with A's
floor pose that gives B's floor pose in A's map. Each confirmed pair yields one estimate of the
rigid transform (x, y, yaw); the answer is the consensus of the pairs that agree within 0.3 m
and 5°, averaged by inlier count. A rendered walk with a 1.1 m / 25° offset is recovered to
under 1 cm / 0.1°; the K1 walks join with 61 of 63 pairs agreeing to 0.14 m / 1.2°.

## 14. Two checks for real recordings

* **Depth confirms removal** (`depth_confirms_removal`). In the empty looks after the last
  sighting, depth at the placement's pixel is compared with the placement's distance. If it
  mostly sees more than 0.3 m beyond, the spot is free and "removed" stands. If a surface is
  still there, the verdict becomes "uncertain": a recognition failure, or a flat object
  replaced. Flat objects on walls can never be confirmed this way, and reflective screens fool
  it (their depth reads the reflection).
* **Appeared** (`check_appeared`). The miss test run backwards from the first sighting: if
  earlier looks from similar viewpoints found nothing, and missing it on all of them would be
  unlikely, the object is new.
