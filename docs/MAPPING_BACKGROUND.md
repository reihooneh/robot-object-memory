# Mapping research in plain words

Background for the object-level map (`objmem/objectmap.py`, `objmem/scenegraph.py`).
It explains why labelling a walk image by image goes wrong, what a scene graph is,
how the main systems build one, and where this project sits.

---

## 1. The problem with labelling images one by one

A robot walks past a chair and records 20 frames that show it. If every frame is
labelled on its own ("chair here") and each label is dropped onto the map, the map
ends up with 20 chairs, scattered a little because every view gives a slightly
different position.

The fix is **data association**: deciding which detections belong to the same physical
object, so that they become *one* map entry with 20 observations. Two clues decide it:

* **Where** the detections are in 3D. Detections that land on the same spot are
  probably the same thing. This needs the camera pose of every frame and a way to turn
  a pixel into a 3D point (depth, or crossing rays from several viewpoints).
* **What** they look like. Two detections of different-looking things at the same spot
  (a mug on a box) stay separate; two detections that look alike at the same spot merge.

Getting association wrong in either direction is costly: under-merging gives duplicate
objects (20 chairs), over-merging glues neighbouring objects together.

## 2. What a 3D scene graph is

A scene graph is a map stored as a **graph**: nodes for things, edges for relations.
"Layered" scene graphs stack several kinds of node:

| Layer | Example nodes | Example edges |
|---|---|---|
| Building / floors | floor 1, floor 2 | floor contains room |
| Rooms | lab, corridor | room contains place, room adjacent room |
| Places | points the robot can stand on | place connects place (can walk between) |
| Objects | toolbox, chair 3 | object near object, object in room, object seen from place |
| Geometry | mesh, point cloud | (underneath everything) |

Compared with a dense map (every voxel or point labelled), a scene graph is small,
can be updated object by object when something changes, and can be searched like a
database ("which room has a red toolbox?"), or used to plan a route ("go to the place
the toolbox is seen from").

## 3. The main systems

**Kimera / Hydra (MIT SPARK lab).** Kimera first built a layered 3D scene graph from
visual-inertial data after the fact; Hydra (Hughes, Chang, Carlone, RSS 2022) does it in
real time on the robot: a local distance field around the robot gives *places*, places
are grouped into *rooms*, objects come from a closed-set semantic segmentation, and loop
closures correct the whole graph.

**ConceptGraphs** (Gu et al., ICRA 2024). The open-vocabulary version: no fixed list of
classes. Every RGB-D frame is cut into class-agnostic masks, each mask is lifted to a 3D
point cloud and described with a vision-language embedding (CLIP-style). A new detection
is compared with nearby map objects using a geometric score (how much the point clouds
overlap) plus a semantic score (embedding similarity); if the best total clears a
threshold it merges into that object, otherwise it starts a new one. A language model
then captions objects and labels relations between them. This greedy "merge or create"
association is exactly what fixes the 20-chairs problem.

**HOV-SG** (Werby et al., RSS 2024). Builds the hierarchy on top of open-vocabulary
features: floors, rooms and objects, each with its own embedding, so a query such as
"the towel in the bathroom on floor 2" can be resolved top-down. Reported to be much
smaller than dense open-vocabulary maps. Its authors note that construction is slow and
that it assumes a static scene.

**Clio** (Maggio et al., RA-L 2024). Argues that "what counts as an object" depends on
the task (a book, or a shelf of books?). Given a list of tasks in words, it clusters 3D
primitives into just the objects and regions those tasks need, in real time.

Common to all of them: **posed frames in, objects fused across views, a graph out.**
The expensive parts are the 2D foundation models (segmentation, embeddings, captions),
run on every frame on a GPU.

## 4. Where this project sits

This project answers a narrower question: *given a photo of one object, where is it now,
and where was it last seen?* So instead of segmenting everything in every frame (which
needs a GPU), it searches the walk for that one object and then builds the object node
for it:

| Step | Scene-graph systems | This project |
|---|---|---|
| Find the object in frames | segment every frame (SAM, detectors) | retrieval (DINOv2) + geometric verification of a shortlist |
| Lift to 3D | depth -> point cloud | depth at the verified keypoints, or crossing rays without depth |
| Associate across views | geometric overlap + embedding similarity | distance between placement estimates, scaled by object size; rays must pass through the placement |
| Handle change | most assume a static scene | a placement is *vacated* when later looks from similar viewpoints find nothing, and that would be unlikely if it were still there |
| Graph | places, rooms, objects, relations | places along the walk (loops closed), objects, "seen from" and "near" edges, route planning |

The change test is the part most mapping systems do not do. It is a small Bayesian
argument: while the object was being seen, a "look" at it (a frame from a similar
viewpoint, object in view, nothing in the way according to depth) recognised it with
rate *r*. If it is still there, *k* later empty looks happen with probability (1 - r)^k.
Looks within one pass are correlated (same light, same angle), so each pass counts for
at most 3. When the probability drops below 5% the placement is marked vacated. One
object with a vacated old placement and a new one has *moved*.

What it does not do yet: map objects nobody asked about (that needs a class-agnostic
detector such as OWLv2 or SAM on every frame, the GPU-heavy part), rooms or floors, or
relations beyond "near".

## 5. About vector symbolic architectures (VSA)

VSA (hyperdimensional computing) stores many items in one long vector by *bundling*
(adding) and *binding* (element-wise multiplying with a key). It is attractive for
neuromorphic hardware because everything is simple, parallel and noise tolerant.

The honest result from this project (Table 4 of the report): a VSA memory is a
**compression** trick, not an accuracy trick. Exact descriptors give R@1 0.94;
one bundled 1,024-bit vector per place keeps 0.86 at 1/1,900 of the memory; binding the
whole walk into one vector drops to 0.71, because the noise grows with the number of
items stored. So VSA is worth it only when memory or bandwidth is the binding
constraint (a tiny chip, sending a map over a radio link), and the scene-graph route is
the better way to get *accuracy* and *structure*.

## References

* N. Hughes, Y. Chang, L. Carlone. Hydra: A Real-time Spatial Perception System for 3D Scene Graph Construction and Optimization. RSS 2022.
* A. Rosinol et al. Kimera: from SLAM to Spatial Perception with 3D Dynamic Scene Graphs. IJRR 2021.
* Q. Gu, A. Kuwajerwala, S. Morin, K. M. Jatavallabhula et al. ConceptGraphs: Open-Vocabulary 3D Scene Graphs for Perception and Planning. ICRA 2024.
* A. Werby, C. Huang, M. Büchner, A. Valada, W. Burgard. Hierarchical Open-Vocabulary 3D Scene Graphs for Language-Grounded Robot Navigation. RSS 2024.
* D. Maggio, Y. Chang, N. Hughes et al. Clio: Real-time Task-Driven Open-Set 3D Scene Graphs. IEEE RA-L 2024.
* I. Armeni et al. 3D Scene Graph: A Structure for Unified Semantics, 3D Space, and Camera. ICCV 2019.
* P. Kanerva. Hyperdimensional Computing: An Introduction. Cognitive Computation, 2009.
