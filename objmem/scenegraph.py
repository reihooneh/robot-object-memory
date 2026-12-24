"""A small 3D-scene-graph-style map: places, objects, and how they connect.

Layered scene graphs (Hydra, Kimera, HOV-SG) describe a building as places
(where the robot can stand), rooms, floors and objects, with edges between
them. This module builds the two layers this project needs:

* PLACE nodes: points along the walk, about `place_spacing_m` apart. When
  the robot comes back to the same spot on a later lap it reuses the place
  (positions within `merge_radius_m`), so loops close and the places form a
  graph of where the robot can go. Edges join places visited one after the
  other, weighted by distance.
* OBJECT nodes from objectmap.py: one per physical object, with its current
  position, status (present / moved / removed / multiple) and history.
  Edges: object -> the place it was best seen from (where to stand to look at
  it), object -> nearby objects (within `near_m`).

`route_to(obj)` answers "go and look at the toolbox": the shortest path over
the place graph from where the robot is to the place the object is seen from,
plus the direction to look when you get there.
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .objectmap import ObjectNode


@dataclass
class SceneGraphParams:
    place_spacing_m: float = 1.0
    merge_radius_m: float = 0.7
    near_m: float = 1.5


@dataclass
class SceneGraph:
    places: pd.DataFrame                                  # place_id, x, y, first_t, last_t, visits
    place_edges: list[tuple[int, int, float]]
    objects: dict[str, ObjectNode] = field(default_factory=dict)
    object_place: dict[str, int] = field(default_factory=dict)
    object_edges: list[tuple[str, str, float]] = field(default_factory=list)
    frame_place: dict[int, int] = field(default_factory=dict)

    # ---------------------------------------------------------- building
    @classmethod
    def from_trajectory(cls, frames: pd.DataFrame, params: SceneGraphParams | None = None) -> "SceneGraph":
        p = params or SceneGraphParams()
        fr = frames.sort_values("t")
        places: list[dict] = []
        edges: dict[tuple[int, int], float] = {}
        frame_place: dict[int, int] = {}
        cur = None
        for r in fr.itertuples():
            near = min(places, key=lambda q: math.hypot(q["x"] - r.x, q["y"] - r.y), default=None)
            d_near = math.hypot(near["x"] - r.x, near["y"] - r.y) if near else math.inf
            if d_near <= p.merge_radius_m:
                nxt = near                                 # a known place (on a later lap: the loop closes)
            elif cur is None or math.hypot(cur["x"] - r.x, cur["y"] - r.y) >= p.place_spacing_m:
                places.append({"place_id": len(places), "x": float(r.x), "y": float(r.y),
                               "first_t": float(r.t), "last_t": float(r.t), "visits": 0})
                nxt = places[-1]
            else:
                nxt = cur
            if nxt is not cur:
                if nxt["last_t"] < r.t - 5 or nxt["visits"] == 0:
                    nxt["visits"] += 1
                if cur is not None:
                    a, b = sorted((cur["place_id"], nxt["place_id"]))
                    edges[(a, b)] = math.hypot(cur["x"] - nxt["x"], cur["y"] - nxt["y"])
            nxt["last_t"] = float(r.t)
            cur = nxt
            frame_place[int(r.frame_id)] = cur["place_id"]
        return cls(pd.DataFrame(places), [(a, b, w) for (a, b), w in edges.items()], frame_place=frame_place)

    def add_object(self, node: ObjectNode, params: SceneGraphParams | None = None) -> None:
        p = params or SceneGraphParams()
        self.objects[node.name] = node
        pl = node.current or max((q for q in node.placements if not q.lookalike), key=lambda q: q.last_t, default=None)
        if pl is None:
            return
        best = max((d for d in pl.detections if math.isfinite(d.u)), key=lambda d: d.inliers, default=None)
        if best is not None and best.frame_id in self.frame_place:
            self.object_place[node.name] = self.frame_place[best.frame_id]
        self.object_edges = [e for e in self.object_edges if node.name not in e[:2]]
        for other, on in self.objects.items():
            if other == node.name:
                continue
            op = on.current or max((q for q in on.placements if not q.lookalike), key=lambda q: q.last_t, default=None)
            if op is None:
                continue
            d = math.hypot(pl.x - op.x, pl.y - op.y)
            if d <= p.near_m:
                self.object_edges.append((node.name, other, d))

    # ---------------------------------------------------------- questions
    def route_to(self, name: str, start_xy: tuple[float, float]) -> dict | None:
        """Shortest path over the place graph to the place `name` is seen from."""
        if name not in self.object_place:
            return None
        goal = self.object_place[name]
        start = int(((self.places["x"] - start_xy[0]) ** 2 + (self.places["y"] - start_xy[1]) ** 2).idxmin())
        adj: dict[int, list[tuple[int, float]]] = {}
        for a, b, w in self.place_edges:
            adj.setdefault(a, []).append((b, w)); adj.setdefault(b, []).append((a, w))
        dist, prev, pq = {start: 0.0}, {}, [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == goal:
                break
            if d > dist.get(u, math.inf):
                continue
            for v, w in adj.get(u, []):
                if d + w < dist.get(v, math.inf):
                    dist[v], prev[v] = d + w, u
                    heapq.heappush(pq, (d + w, v))
        if goal not in dist:
            return None
        path = [goal]
        while path[-1] != start:
            path.append(prev[path[-1]])
        path = path[::-1]
        node = self.objects[name]
        pl = node.current or max((q for q in node.placements if not q.lookalike), key=lambda q: q.last_t)
        g = self.places.loc[goal]
        look = math.degrees(math.atan2(pl.y - g["y"], pl.x - g["x"]))
        return {"path": path, "length_m": round(dist[goal], 2), "goal_place": goal,
                "goal_xy": (round(float(g["x"]), 2), round(float(g["y"]), 2)),
                "look_deg": round(look, 1), "object_xy": (round(pl.x, 2), round(pl.y, 2)), "status": node.status}

    # ---------------------------------------------------------- export
    def to_json(self) -> dict:
        nodes = [{"id": f"place:{int(r.place_id)}", "layer": "place", "x": round(r.x, 3), "y": round(r.y, 3),
                  "first_t": r.first_t, "last_t": r.last_t, "visits": int(r.visits)} for r in self.places.itertuples()]
        for name, n in self.objects.items():
            nodes.append({"id": f"object:{name}", "layer": "object", **n.to_dict()})
        links = [{"source": f"place:{a}", "target": f"place:{b}", "relation": "connects", "distance_m": round(w, 3)}
                 for a, b, w in self.place_edges]
        links += [{"source": f"object:{o}", "target": f"place:{pid}", "relation": "seen_from"}
                  for o, pid in self.object_place.items()]
        links += [{"source": f"object:{a}", "target": f"object:{b}", "relation": "near", "distance_m": round(d, 3)}
                  for a, b, d in self.object_edges]
        return {"directed": False, "nodes": nodes, "links": links}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1, default=float))
