# Experiment plan (weeks 3–8)

Each week gives one result you can show at the Monday catch-up. Commands assume the
dataset is in `data/lab`.

## Fair-testing rules (follow these from the start)

1. **Fix the labels and the labelling rule before you look at any results.**
2. **Split the queries.** Tune choices (threshold, tile sizes, layer) on a *tuning*
   query set, e.g. half of the objects. Report numbers on the other half, the *test*
   set, which you only run once per configuration. Otherwise the reported numbers are
   optimistic.
3. **Always report the 95% interval and the number of queries.** If two intervals
   overlap a lot, say "no clear difference".
4. **Change one thing at a time** and keep everything else fixed.
5. **Keep every result file.** `objmem compare` writes CSV, JSON and plots; commit them
   with a short note.

## Done: synthetic benchmark

The benchmark is done for DINOv2-small and the classical descriptor
(docs/RESULTS_BENCHMARK.md).

A possible extension is to repeat it with `facebook/dinov2-base` or a
`dinov2-with-registers` model:

```bash
python scripts/run_benchmark.py --extractor dinov2:model_name=facebook/dinov2-base --tag dinov2_base
```

## Week 3: baseline on the real recording

The team's K1 recordings (walk 1 and walk 2, with objects moved in between) come first:

```bash
objmem ingest-lerobot data/k1_raw data/walk1 --episode 0 --fps 4 --hfov <hfov>
objmem ingest-lerobot data/k1_raw data/walk2 --episode 1 --fps 4 --hfov <hfov>
objmem merge-walks data/lab_walks data/walk1 data/walk2
objmem build data/lab_walks banks/lab_walks --extractor dinov2 --mode both
objmem object-map banks/lab_walks --object <name>=<photo> ... --out results/lab_walks/scene_graph.json
```

**To show:** for each object that was moved, the object node (moved / present, and
where), and whether frame-by-frame labelling would have duplicated it. Ask which objects
were moved, and photograph them, to get ground truth.

For a phone recording of your own:

```bash
objmem extract-frames walk.mp4 data/lab --fps 3
objmem poses data/lab --keyframes data/lab/keyframes.csv --visual-heading --hfov 67
objmem build data/lab banks/dino_frame --extractor dinov2 --mode frame
objmem build data/lab banks/dino_both --extractor dinov2 --mode both
objmem evaluate banks/dino_frame data/lab --out results/lab --name dino_frame
```

**To show:** one query answered on the floor plan, plus the first R@1 / R@5 / last_ok.

## Week 4: one complete test, the A/B/C comparison on real data

Compare retrieval only (`--no-verify`) with the full system:

```bash
objmem evaluate banks/dino_both data/lab --out results/lab --name both_noverify --no-verify
objmem evaluate banks/dino_both data/lab --out results/lab --name both_verified
objmem build data/lab banks/vlad_frame --extractor vlad --mode frame
objmem compare data/lab results/lab/w4_studio --queries queries_studio.csv \
  --bank dino_frame=banks/dino_frame --bank vlad_frame=banks/vlad_frame --bank dino_both=banks/dino_both
objmem compare data/lab results/lab/w4_insitu --queries queries_insitu.csv \
  --bank dino_frame=banks/dino_frame --bank vlad_frame=banks/vlad_frame --bank dino_both=banks/dino_both
```

**To show:** the comparison table and plot, for in-situ vs studio queries.

## Week 5: change one thing and measure it

Pick one or two of these:

| question | how |
|---|---|
| Tiles vs OWLv2 proposals | `--regions owlv2` |
| Tile sizes | `--tile-scales 0.5,0.33,0.25` |
| Bigger model | `--extractor dinov2:model_name=facebook/dinov2-base` |
| Intermediate layer | `--extractor dinov2:layer=9` |
| Centring on/off | `--no-center` |
| Crop vs pooled regions | `--extractor dinov2:region_method=crop` |
| Verify every frame | `--verify-all` |
| Inlier threshold | `--min-inliers 8` / `15` (tune on the tuning queries only) |
| Odometry vs visual heading | swap `poses.csv` and compare `objloc_err_m` |

## Week 6: compact memory and harder cases

```bash
objmem vsa banks/dino_both data/lab --out results/lab --dims 1024,4096,16384
objmem vsa banks/dino_both data/lab --out results/lab --name vsa_4items --items-per-frame 4
```

**To show:** the accuracy-vs-memory plot, with the random-ranking chance level.

Harder cases to record or select:
- the look-alike object
- the toolbox partly hidden
- lights dimmed
- a query photo from far away

For each one, find the score plot (`plot_scores_over_time`) and explain *why* it fails.

## Week 7: demo

```bash
objmem app banks/dino_both
```

Show it to another student. Can they understand the answer without your help?

## Week 8: write-up and handover

Use the structure: question → method → results table → failure cases → what I would do
next. Make sure someone else can rerun everything from this README.

## Results table template

| memory | queries | R@1 [95% CI] | R@5 | last seen correct | position error (m) | memory (MB) | ms/query |
|---|---|---|---|---|---|---|---|
| DINOv2 frame | | | | | | | |
| AnyLoc-style VLAD frame | | | | | | | |
| DINOv2 frame + tiles | | | | | | | |
| DINOv2 frame + OWLv2 | | | | | | | |
| VSA bundle, D=4096 | | | | | | | |
