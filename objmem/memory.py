"""The visual memory: every frame (and optionally regions inside it) stored as a
descriptor together with when and where the robot was.

mode
----
frame    one whole-frame descriptor per frame (place-recognition style)
regions  only region descriptors (tiles or OWLv2 proposals)
both     whole frame + regions; a frame's score is the best of them

Centering
---------
With center=True the mean descriptor of the memory is subtracted from every
memory and query vector (then re-normalised). Descriptors of one building all
share a large common component, which squeezes cosine similarities into a
narrow band near 1; removing it spreads them out and usually helps retrieval.
The mean is computed only from the memory, never from query photos.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .features import Extractor, l2n, make_extractor
from .frames import frame_path, load_frames
from .imageio import read_rgb
from .regions import tile_boxes

BANK_VERSION = 1


@dataclass
class MemoryBank:
    vectors: np.ndarray            # [N_entries, D] float32, L2-normalised (centred if center=True)
    entries: pd.DataFrame          # entry_id, frame_id, kind, x0, y0, x1, y1
    frames: pd.DataFrame           # frame_id, file, t, x, y (...)
    config: dict                   # extractor config + build settings
    mean: np.ndarray | None = None # centering vector
    extractor_state: dict = field(default_factory=dict)
    local: "LocalStore | None" = None   # RootSIFT keypoints per frame, for geometric verification
    camera: dict = field(default_factory=dict)  # {"hfov_deg": ...} from camera.json, for localisation
    _extractor: Extractor | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, dataset_dir: str | Path, extractor: Extractor, mode: str = "both",
              region_source: str = "tiles", tile_scales=(0.5, 0.33), tile_overlap: float = 0.5,
              owl_top_k: int = 20, center: bool = True, fit_max_frames: int = 300,
              local_features: bool = True, verbose: bool = True, cache_dir: str | Path | None = None) -> "MemoryBank":
        """cache_dir: keep each picture's descriptors and keypoints, keyed by the picture's content, so
        a later build over the same pictures (e.g. two walks joined into one memory) reuses them."""
        if mode not in ("frame", "regions", "both"):
            raise ValueError("mode must be frame, regions or both")
        dataset_dir = Path(dataset_dir)
        frames = load_frames(dataset_dir)
        if not {"x", "y"}.issubset(frames.columns) or frames[["x", "y"]].isna().any().any():
            raise ValueError(f"{dataset_dir}/poses.csv missing or incomplete: every frame needs x, y")

        def load(fid_row):
            return read_rgb(frame_path(dataset_dir, fid_row.file))

        # data-dependent fitting (e.g. VLAD vocabulary) on evenly spaced frames
        if type(extractor).fit is not Extractor.fit:
            step = max(1, len(frames) // fit_max_frames)
            sample = [load(r) for r in frames.iloc[::step].itertuples()]
            if verbose:
                print(f"fitting {extractor.name} on {len(sample)} frames ...")
            extractor.fit(sample)

        proposer = None
        if mode != "frame" and region_source == "owlv2":
            from .regions import OwlV2Proposer
            proposer = OwlV2Proposer(top_k=owl_top_k)
        elif mode != "frame" and region_source != "tiles":
            raise ValueError("region_source must be tiles or owlv2")

        lf = None
        if local_features:
            from .verify import LocalFeatures
            lf = LocalFeatures()
        local_items = []
        vecs, rows = [], []
        t0 = time.time()
        cache = Path(cache_dir) if cache_dir else None
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            import hashlib
            tag = hashlib.md5(json.dumps([extractor.config(), mode, region_source, list(tile_scales), tile_overlap,
                                          bool(local_features)], sort_keys=True, default=str).encode()).hexdigest()[:10]
        for i, r in enumerate(frames.itertuples()):
            img = load(r)
            h, w = img.shape[:2]
            hit = None
            if cache:
                import hashlib
                key = hashlib.md5((frame_path(dataset_dir, r.file)).read_bytes()).hexdigest()
                cf = cache / f"{tag}_{key}.npz"
                if cf.exists():
                    hit = np.load(cf)
            if hit is not None:
                fvec = hit["fvec"] if hit["fvec"].size else None
                rvecs, boxes = hit["rvecs"], [tuple(b) for b in hit["boxes"]]
                if lf is not None:
                    local_items.append((r.frame_id, hit["pts"], hit["desc"], (h, w)))
            else:
                pts = desc = None
                if lf is not None:
                    pts, desc = lf(img)
                    local_items.append((r.frame_id, pts, desc, (h, w)))
                boxes = []
                if mode != "frame":
                    boxes = proposer(img) if proposer else tile_boxes(w, h, tile_scales, tile_overlap)
                if hasattr(extractor, "embed_with_regions"):
                    fvec, rvecs = extractor.embed_with_regions(img, boxes)
                else:
                    fvec = extractor.embed([img])[0] if mode != "regions" else None
                    rvecs = extractor.embed_regions(img, boxes)
                if cache:
                    np.savez(cf, fvec=np.zeros(0) if fvec is None else fvec,
                             rvecs=np.zeros((0, 1)) if rvecs is None or not len(boxes) else rvecs,
                             boxes=np.array(boxes, float).reshape(-1, 4),
                             pts=np.zeros((0, 2)) if pts is None else pts, desc=np.zeros((0, 128)) if desc is None else desc)
            if mode != "regions":
                vecs.append(fvec[None]); rows.append((r.frame_id, "frame", 0.0, 0.0, float(w), float(h)))
            if mode != "frame" and len(boxes):
                vecs.append(rvecs)
                rows += [(r.frame_id, "region", *b) for b in boxes]
            if verbose and (i + 1) % 50 == 0:
                el = time.time() - t0
                print(f"  {i + 1}/{len(frames)} frames  ({el:.0f}s, ~{el / (i + 1) * (len(frames) - i - 1):.0f}s left)")

        V = np.concatenate(vecs).astype(np.float32)
        entries = pd.DataFrame(rows, columns=["frame_id", "kind", "x0", "y0", "x1", "y1"])
        entries.insert(0, "entry_id", np.arange(len(entries)))
        mean = None
        if center:
            mean = V.mean(0)
            V = l2n(V - mean)
        config = {
            "version": BANK_VERSION, "extractor": extractor.config(), "mode": mode,
            "region_source": region_source, "tile_scales": list(tile_scales), "tile_overlap": tile_overlap,
            "center": center, "dataset_dir": str(dataset_dir.resolve()),
            "n_frames": int(len(frames)), "n_entries": int(len(V)), "build_seconds": round(time.time() - t0, 1),
        }
        local = None
        if lf is not None:
            from .verify import LocalStore
            local = LocalStore.build(local_items)
        camera = json.loads((dataset_dir / "camera.json").read_text()) if (dataset_dir / "camera.json").exists() else {}
        config["camera"] = camera
        bank = cls(V, entries, frames, config, mean, extractor.state(), local, camera, extractor)
        if verbose:
            print(f"memory: {len(frames)} frames, {len(V)} entries, {V.shape[1]}-D, "
                  f"{bank.nbytes() / 1e6:.1f} MB (float16 on disk)")
        return bank

    # ------------------------------------------------------------- save/load
    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.vectors.astype(np.float16))
        self.entries.to_csv(out / "entries.csv", index=False)
        self.frames.to_csv(out / "frames.csv", index=False)
        arrays = dict(self.extractor_state)
        if self.mean is not None:
            arrays["mean"] = self.mean
        np.savez(out / "state.npz", **arrays)
        (out / "config.json").write_text(json.dumps(self.config, indent=2))
        if self.local is not None:
            self.local.save(out / "local.npz")

    @classmethod
    def load(cls, bank_dir: str | Path) -> "MemoryBank":
        d = Path(bank_dir)
        config = json.loads((d / "config.json").read_text())
        st = dict(np.load(d / "state.npz"))
        mean = st.pop("mean", None)
        V = np.load(d / "vectors.npy").astype(np.float32)
        local = None
        if (d / "local.npz").exists():
            from .verify import LocalStore
            local = LocalStore.load(d / "local.npz")
        return cls(V, pd.read_csv(d / "entries.csv"), pd.read_csv(d / "frames.csv"), config, mean, st,
                   local, config.get("camera", {}))

    # ---------------------------------------------------------------- search
    @property
    def extractor(self) -> Extractor:
        if self._extractor is None:
            self._extractor = make_extractor(self.config["extractor"])
            self._extractor.load_state(self.extractor_state)
        return self._extractor

    def nbytes(self) -> int:
        """Size of the descriptor store as saved (float16)."""
        return int(self.vectors.size * 2)

    def prepare_query(self, qvecs: np.ndarray) -> np.ndarray:
        q = np.atleast_2d(qvecs).astype(np.float32)
        if self.mean is not None:
            q = l2n(q - self.mean)
        return q

    def entry_scores(self, qvecs: np.ndarray) -> np.ndarray:
        """Cosine similarity of every entry to the query (max over query views)."""
        q = self.prepare_query(qvecs)
        return (self.vectors @ q.T).max(axis=1)

    def frame_scores(self, qvecs: np.ndarray) -> pd.DataFrame:
        """frames table + score (best entry of that frame) + the best entry's box."""
        s = self.entry_scores(qvecs)
        e = self.entries.assign(score=s)
        best = e.loc[e.groupby("frame_id")["score"].idxmax()]
        out = self.frames.merge(best[["frame_id", "score", "kind", "x0", "y0", "x1", "y1"]], on="frame_id", how="left")
        return out.sort_values("t").reset_index(drop=True)
