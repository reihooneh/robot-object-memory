"""objmem: visual object memory for a mobile robot.

Answers the question "where did the robot last see this object?" from a
recorded walk (frames + positions) and a fresh photo of the object.

Pipeline
--------
frames.py    video -> frames.csv (frame_id, file, t)
poses.py     keyframes / COLMAP -> x, y position for every frame
features.py  image -> descriptor (DINOv2, AnyLoc-style VLAD, or classical)
regions.py   frame -> candidate object regions (multi-scale tiles or OWLv2)
memory.py    descriptors + metadata -> searchable memory bank
query.py     photo -> top-k frames, sightings, last-seen position
evaluate.py  Recall@K, mAP, last-seen accuracy, localisation error
vsa.py       compact hyperdimensional (vector symbolic) memories
viz.py       floor-plan plots
"""

__version__ = "0.1.0"
