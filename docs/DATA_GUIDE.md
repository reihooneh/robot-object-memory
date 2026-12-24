# Data guide: recording, positions, labels, queries

The dataset folder holds the following files. Only the first two are written by tools;
you create the rest by hand.

```
data/lab/
  frames/             images (written by extract-frames)
  frames.csv          frame_id, file, t, sharpness (written by extract-frames)
  keyframes.csv       frame_id, x, y                      (you)
  poses.csv           frame_id, x, y, heading             (objmem poses)
  labels.csv          object, start_frame, end_frame      (you)
  queries/            query photos                        (you)
  queries.csv         file, object                        (you)
  objects.csv         object, x, y   optional             (you)
  floorplan.png       optional
  floorplan.json      {"extent": [xmin, xmax, ymin, ymax]} in metres, for plots
```

## 0. The K1 recordings on Hugging Face (walk 1 / walk 2)

The team's recordings are on the Hugging Face organisation
[Western-Sydney-University](https://huggingface.co/Western-Sydney-University). The ones
with people in them are private: you need a Hugging Face account that has been added to
the organisation. Then:

```bash
pip install -e ".[all]" huggingface_hub pyarrow
huggingface-cli login                                   # paste a read token from your Hugging Face settings
huggingface-cli download Western-Sydney-University/<dataset> --repo-type dataset --local-dir data/k1_raw   # newer versions: hf download ...

objmem ingest-lerobot data/k1_raw --describe             # cameras, state vectors (IMU, odometry), episodes
objmem ingest-lerobot data/k1_raw data/walk1 --episode 0 --fps 4 --hfov <camera hfov>
objmem ingest-lerobot data/k1_raw data/walk2 --episode 1 --fps 4 --hfov <camera hfov>
objmem merge-walks data/lab_walks data/walk1 data/walk2  # one time line, one map frame
objmem build data/lab_walks banks/lab_walks --extractor dinov2 --mode both
objmem object-map banks/lab_walks --object toolbox=photos/toolbox.jpg --object chair=photos/chair.jpg \
       --route-from 0,0 --out results/lab_walks/scene_graph.json
```

* **Layout.** The importer reads the LeRobot dataset layout (v3.0 shared files, or v2.x
  one file per episode): Parquet tables plus one MP4 per camera, or images stored in the
  table. It picks the colour camera and a depth stream by name; `--camera`,
  `--depth-camera`, `--yaw`, `--x`, `--y` name them explicitly if the guess is wrong
  (`--describe` lists the choices).
* **Poses.** If the state vector has a yaw (or an orientation quaternion) and x / y
  odometry, `poses_robot.csv` is written from them. Use it: heading from the IMU is much
  better than heading from the video (see RESULTS_OBJECT_MAP.md).
* **Two walks, two odometry frames.** Each walk's odometry starts at its own origin.
  `merge-walks` finds places both walks saw (global descriptor + RootSIFT verification),
  estimates walk 2's shift and rotation, and moves it into walk 1's frame. On a test
  with a 25° / 1.1 m offset it recovered the poses to 8 cm on average (28 cm worst).
  Use `--align none` if both walks started from the same marked spot, or give
  `--align "x,y,yaw_deg"` by hand.
* **Depth.** Depth images are read with `depth_scale` metres per unit (default 0.001 =
  millimetres). Check the K1 SDK value and pass `--depth-scale` if it differs.
* The importer was tested on mock recordings in this layout (tests/test_objectmap.py);
  the K1 field names will be checked as soon as the data is accessible.

## 1. Recording a walk

**With a phone (stand-in for the robot)**
- Hold the phone at chest height (about 1.2 m, similar to the K1's head camera),
  landscape, steady. Walk slowly, about 0.5 m/s.
- Pan gently left and right as you walk so walls and benches get seen. The synthetic
  lab does the same (±35°).
- Decide the floor-plan origin first. For example, x along the long wall and y along
  the short wall, from one marked corner.
- Note the frame/time at every corner or turn. Saying "corner one" out loud works:
  the audio gives you the time.

**Make the walk useful for the research question**
- Place 5–10 objects, including the toolbox and **one look-alike**, such as another
  red case.
- Walk the route **twice**. Between the two laps, **move** the toolbox and **remove**
  one other object. "Last seen" is only a real test when something changes.
- Keep a note of where each object really is (`objects.csv`), at least at the end.

**If the recording comes from the K1 / ROS**
- Export images and odometry with timestamps.
- Index the images with `objmem index-images <dir> data/lab --fps <rate>`, or write
  `frames.csv` yourself with the real timestamps.
- Write `poses.csv` from the odometry, interpolated to the image times.

## 2. Positions

**Keyframes.** Open the contact sheets (`objmem contact-sheets data/lab`): every
thumbnail shows its frame number and time. Pick frames at corners and turns, and every
~3 m on straight stretches. Read their (x, y) off the floor plan or measure with a tape.

```
frame_id,x,y
0,1.0,1.0
42,6.5,1.0
77,6.5,4.0
```

Then run:

```bash
objmem poses data/lab --keyframes data/lab/keyframes.csv --visual-heading --hfov 67
```

`--visual-heading` estimates where the camera pointed, which is needed to locate
objects, not just the robot. `--hfov` is your camera's horizontal field of view in
degrees: check the phone's specifications, or measure it by filming a wall of known
width from a known distance (hfov = 2·atan(width / (2·distance))).

If you also write a `camera.json` file (`{"hfov_deg": 67}`) in the dataset folder,
the memory stores it, and object localisation uses it automatically.

**COLMAP (more accurate, more work)**
1. Run COLMAP's automatic reconstruction on `data/lab/frames`.
2. Export the model as text (`images.txt`).
3. Write `control.csv` with frame_id, x, y for at least 3 frames spread around the
   route (not on one line).
4. Run `objmem poses data/lab --colmap .../images.txt --control control.csv`.

The printed RMSE tells you how good the alignment is. Under 0.3 m is good for a lab.

## 3. Labels (ground truth)

Scroll the contact sheets. For every object, write the first and last frame of every
continuous stretch in which it is visible:

```
object,start_frame,end_frame
toolbox,118,131
toolbox,402,415
red_case,200,214
```

**Use a fixed rule and write it in your report.** Suggested: "visible = a person can
recognise the object, it covers at least ~3% of the frame width, and it is not more than
half hidden." Partial, tiny glimpses are the hardest cases. Decide once, then stick to
it.

Expect about 30–60 minutes for a 5-minute walk at 3 fps.

## 4. Query photos

- Take query photos **on a different day or at least at a different time** from the
  walk, with the phone, from new angles and distances.
- For each object take **two kinds** of photo:
  - **in-situ**: where the object is, with its surroundings.
  - **studio**: the object alone on a different background, e.g. on a table elsewhere
    or a plain sheet.

  In-situ photos can be matched by the *place* rather than the object (see METHOD.md,
  section 4). Reporting both kinds separately makes this visible.
- Aim for 3–5 photos per object. With 8 objects that is 24–40 queries per kind: enough
  for bootstrap intervals to be informative.

```
file,object
queries/toolbox_1.jpg,toolbox
queries/toolbox_2.jpg,toolbox
```

You can make separate `queries_insitu.csv` and `queries_studio.csv` files and choose
one with `--queries`.

## 5. Privacy and lab rules

Avoid recording people's faces or screens. Check with Paul before sharing any lab
recording outside the group.
