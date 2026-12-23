"""Image descriptors.

Every extractor turns an RGB image (or a region of one) into an L2-normalised
float32 vector, so cosine similarity = dot product.

Extractors
----------
classical   HSV colour histogram + HOG. No download, no GPU, runs anywhere.
            A weak but honest baseline (and what the tests use).
dinov2      DINOv2 ViT (Oquab et al., 2023) through Hugging Face transformers.
            pooling = "cls" | "mean" | "cls+mean".
            Regions can be described cheaply by averaging the patch tokens
            inside the region from ONE forward pass ("pool"), or by cropping
            and re-running the network ("crop").
vlad        AnyLoc-style aggregation (Keetha et al., 2023): DINOv2 patch tokens
            -> hard-assignment VLAD with a vocabulary of k clusters learnt from
            your own recording.
            Simplified compared with the paper: the paper uses ViT-G/14, layer 31,
            the "value" facet. Here: any DINOv2 size, a chosen hidden layer, the
            token outputs. Choose `layer` to move closer to the paper.
"""

from __future__ import annotations

import json
from typing import Sequence

import cv2
import numpy as np
from skimage.feature import hog

from .imageio import crop

Box = tuple[float, float, float, float]


def l2n(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


class Extractor:
    """Base class. Subclasses implement `embed`."""

    name = "base"

    def config(self) -> dict:
        return {"name": self.name}

    def fit(self, images: Sequence[np.ndarray]) -> None:  # noqa: B027 - optional hook
        """Learn anything data-dependent (e.g. a VLAD vocabulary)."""

    def state(self) -> dict[str, np.ndarray]:
        """Arrays to save next to the memory bank (e.g. VLAD centroids)."""
        return {}

    def load_state(self, state: dict[str, np.ndarray]) -> None:  # noqa: B027
        pass

    def embed(self, images: Sequence[np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    def embed_regions(self, image: np.ndarray, boxes: Sequence[Box]) -> np.ndarray:
        """Describe each (x0, y0, x1, y1) box. Default: crop and embed."""
        if len(boxes) == 0:
            return np.zeros((0, self.dim), np.float32)
        return self.embed([crop(image, b) for b in boxes])

    @property
    def dim(self) -> int:
        return int(self.embed([np.zeros((32, 32, 3), np.uint8)]).shape[1])


# --------------------------------------------------------------------------
# Classical baseline
# --------------------------------------------------------------------------

class ClassicalExtractor(Extractor):
    """HSV colour histogram (16x4x4 bins, Hellinger-normalised) concatenated
    with a HOG shape descriptor of the image resized to `size` x `size`.

    `color_weight` sets how much of the cosine similarity comes from colour
    (the rest comes from HOG)."""

    name = "classical"

    def __init__(self, color_weight: float = 0.5, size: int = 64):
        if not 0.0 <= color_weight <= 1.0:
            raise ValueError("color_weight must be in [0, 1]")
        self.color_weight = color_weight
        self.size = size

    def config(self) -> dict:
        return {"name": self.name, "color_weight": self.color_weight, "size": self.size}

    def _one(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        hist = np.sqrt(hist / max(hist.sum(), 1e-12))  # Hellinger kernel
        gray = cv2.cvtColor(cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_RGB2GRAY)
        h = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                block_norm="L2-Hys", feature_vector=True)
        a = np.sqrt(self.color_weight) * l2n(hist)
        b = np.sqrt(1.0 - self.color_weight) * l2n(h)
        return l2n(np.concatenate([a, b]))

    def embed(self, images):
        return np.stack([self._one(im) for im in images]).astype(np.float32)


# --------------------------------------------------------------------------
# DINOv2
# --------------------------------------------------------------------------

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def pick_device(device: str | None = None) -> str:
    import torch
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DinoV2Extractor(Extractor):
    """DINOv2 through Hugging Face transformers.

    model_name   facebook/dinov2-small (21M params, fine on a laptop CPU),
                 -base, -large, -giant, or the facebook/dinov2-with-registers-*
                 variants.
    image_size   the short side is resized to this, the long side keeps the
                 aspect ratio; both are rounded to multiples of the patch size
                 (14). Whole frames are used, never centre-cropped, so objects
                 near the edges are not cut off.
    pooling      "cls", "mean" (mean of patch tokens) or "cls+mean".
    layer        -1 = final output (with the final LayerNorm); otherwise the
                 index into hidden_states (0 = embeddings, 1..L = blocks).
    region_method "crop" (default: crop + separate forward pass per box) or
                 "pool" (mean of patch tokens inside the box, one forward pass per
                 frame: about 30x faster to build, but on the tuning lab it was
                 far less accurate: R@1 0.28-0.39 vs 0.89, see
                 results/dinov2_tuning_scene0.csv).
                 "pool" describes regions by mean pooling, so it requires
                 pooling="mean" to keep query and memory in the same space.
    pretrained   False builds the same architecture with random weights
                 (only useful for testing without internet).
    """

    name = "dinov2"

    def __init__(self, model_name: str = "facebook/dinov2-small", image_size: int = 224,
                 pooling: str = "cls", layer: int = -1, region_method: str = "crop",
                 device: str | None = None, batch_size: int = 16, pretrained: bool = True):
        if pooling not in ("cls", "mean", "cls+mean"):
            raise ValueError("pooling must be cls, mean or cls+mean")
        if region_method not in ("pool", "crop"):
            raise ValueError("region_method must be pool or crop")
        if region_method == "pool" and pooling != "mean":
            raise ValueError(
                "region_method='pool' describes regions by mean-pooled patch tokens, "
                "so use pooling='mean' (or region_method='crop')."
            )
        import torch
        from transformers import AutoConfig, AutoModel

        self.model_name, self.image_size, self.pooling = model_name, image_size, pooling
        self.layer, self.region_method, self.batch_size = layer, region_method, batch_size
        self.pretrained = pretrained
        self.device = pick_device(device)
        if pretrained:
            self.model = AutoModel.from_pretrained(model_name)
        else:
            self.model = AutoModel.from_config(AutoConfig.for_model("dinov2"))
        self.model.eval().to(self.device)
        cfg = self.model.config
        self.patch = int(cfg.patch_size)
        self.n_reg = int(getattr(cfg, "num_register_tokens", 0) or 0)
        self._torch = torch

    def config(self) -> dict:
        return {"name": self.name, "model_name": self.model_name, "image_size": self.image_size,
                "pooling": self.pooling, "layer": self.layer, "region_method": self.region_method,
                "pretrained": self.pretrained}

    # -- preprocessing ------------------------------------------------------
    def _target_hw(self, h: int, w: int) -> tuple[int, int]:
        s = self.image_size / min(h, w)
        th = max(self.patch, int(round(h * s / self.patch)) * self.patch)
        tw = max(self.patch, int(round(w * s / self.patch)) * self.patch)
        return th, tw

    def _prep(self, rgb: np.ndarray) -> np.ndarray:
        th, tw = self._target_hw(*rgb.shape[:2])
        x = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA if th < rgb.shape[0] else cv2.INTER_LINEAR)
        x = (x.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return x.transpose(2, 0, 1)

    # -- forward ------------------------------------------------------------
    def tokens(self, images: Sequence[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each image: (cls [D], patch grid [gh, gw, D]) as float32 numpy."""
        torch = self._torch
        out: list = [None] * len(images)
        groups: dict = {}
        for i, im in enumerate(images):
            groups.setdefault(self._target_hw(*im.shape[:2]), []).append(i)
        for (th, tw), idxs in groups.items():
            gh, gw = th // self.patch, tw // self.patch
            for s in range(0, len(idxs), self.batch_size):
                chunk = idxs[s:s + self.batch_size]
                px = torch.from_numpy(np.stack([self._prep(images[i]) for i in chunk])).to(self.device)
                with torch.inference_mode():
                    res = self.model(pixel_values=px, output_hidden_states=self.layer != -1)
                tok = res.last_hidden_state if self.layer == -1 else res.hidden_states[self.layer]
                tok = tok.float().cpu().numpy()
                for j, i in enumerate(chunk):
                    cls = tok[j, 0]
                    patches = tok[j, 1 + self.n_reg:]
                    if patches.shape[0] != gh * gw:
                        raise RuntimeError(f"unexpected token count {patches.shape[0]} for grid {gh}x{gw}")
                    out[i] = (cls, patches.reshape(gh, gw, -1))
        return out

    def _pool(self, cls: np.ndarray, grid: np.ndarray) -> np.ndarray:
        mean = grid.reshape(-1, grid.shape[-1]).mean(0)
        if self.pooling == "cls":
            return l2n(cls)
        if self.pooling == "mean":
            return l2n(mean)
        return l2n(np.concatenate([l2n(cls), l2n(mean)]))

    def embed(self, images):
        return np.stack([self._pool(c, g) for c, g in self.tokens(images)]).astype(np.float32)

    def embed_regions(self, image, boxes):
        if self.region_method == "crop":
            return super().embed_regions(image, boxes)
        if len(boxes) == 0:
            return np.zeros((0, self.dim), np.float32)
        _, grid = self.tokens([image])[0]
        return np.stack([l2n(v) for v in pool_boxes(grid, image.shape[:2], boxes)]).astype(np.float32)

    def embed_with_regions(self, image: np.ndarray, boxes: Sequence[Box]) -> tuple[np.ndarray, np.ndarray]:
        """Whole-image vector and region vectors from a single forward pass."""
        if self.region_method == "crop":
            return self.embed([image])[0], self.embed_regions(image, boxes)
        cls, grid = self.tokens([image])[0]
        regs = [l2n(v) for v in pool_boxes(grid, image.shape[:2], boxes)]
        regs = np.stack(regs).astype(np.float32) if regs else np.zeros((0, grid.shape[-1]), np.float32)
        return self._pool(cls, grid), regs


def box_to_cells(box: Box, img_hw: tuple[int, int], grid_hw: tuple[int, int]) -> tuple[int, int, int, int]:
    """Patch-grid cells covered by a pixel box (at least one cell)."""
    (h, w), (gh, gw) = img_hw, grid_hw
    x0, y0, x1, y1 = box
    c0 = int(np.clip(np.floor(x0 / w * gw), 0, gw - 1))
    r0 = int(np.clip(np.floor(y0 / h * gh), 0, gh - 1))
    c1 = int(np.clip(np.ceil(x1 / w * gw), c0 + 1, gw))
    r1 = int(np.clip(np.ceil(y1 / h * gh), r0 + 1, gh))
    return r0, r1, c0, c1


def pool_boxes(grid: np.ndarray, img_hw, boxes) -> list[np.ndarray]:
    gh, gw = grid.shape[:2]
    out = []
    for b in boxes:
        r0, r1, c0, c1 = box_to_cells(b, img_hw, (gh, gw))
        out.append(grid[r0:r1, c0:c1].reshape(-1, grid.shape[-1]).mean(0))
    return out


# --------------------------------------------------------------------------
# AnyLoc-style VLAD on DINOv2 patch tokens
# --------------------------------------------------------------------------

class VLADExtractor(Extractor):
    """Hard-assignment VLAD over L2-normalised DINOv2 patch tokens.

    Call fit() on (a subset of) the recording's frames before embedding: the
    vocabulary is learnt from your own environment, as in AnyLoc's
    "domain-specific vocabulary".
    Output dimension = k * D (e.g. 32 * 384 = 12288 for dinov2-small), so this
    is meant for whole frames, not for many regions per frame.
    """

    name = "vlad"

    def __init__(self, k: int = 32, max_fit_patches: int = 100_000, seed: int = 0, **dino_kwargs):
        dino_kwargs.setdefault("pooling", "mean")
        dino_kwargs.setdefault("region_method", "pool")
        self.dino = DinoV2Extractor(**dino_kwargs)
        self.k, self.max_fit_patches, self.seed = k, max_fit_patches, seed
        self.centroids: np.ndarray | None = None

    def config(self) -> dict:
        cfg = self.dino.config()
        cfg.update({"name": self.name, "k": self.k, "seed": self.seed})
        return cfg

    def fit(self, images):
        from sklearn.cluster import MiniBatchKMeans
        rng = np.random.default_rng(self.seed)
        feats = []
        for start in range(0, len(images), self.dino.batch_size):
            for _, grid in self.dino.tokens(images[start:start + self.dino.batch_size]):
                feats.append(l2n(grid.reshape(-1, grid.shape[-1])))
        feats = np.concatenate(feats)
        if len(feats) > self.max_fit_patches:
            feats = feats[rng.choice(len(feats), self.max_fit_patches, replace=False)]
        km = MiniBatchKMeans(n_clusters=self.k, random_state=self.seed, n_init=3, batch_size=4096)
        km.fit(feats)
        self.centroids = l2n(km.cluster_centers_)

    def state(self):
        return {} if self.centroids is None else {"vlad_centroids": self.centroids}

    def load_state(self, state):
        if "vlad_centroids" in state:
            self.centroids = state["vlad_centroids"].astype(np.float32)

    def _vlad(self, patches: np.ndarray) -> np.ndarray:
        if self.centroids is None:
            raise RuntimeError("VLADExtractor.fit() must be called first")
        p = l2n(patches)
        assign = np.argmax(p @ self.centroids.T, axis=1)
        v = np.zeros_like(self.centroids)
        np.add.at(v, assign, p - self.centroids[assign])
        v = l2n(v, axis=1) * (np.linalg.norm(v, axis=1, keepdims=True) > 0)  # intra-normalisation
        return l2n(v.ravel())

    def embed(self, images):
        return np.stack([self._vlad(g.reshape(-1, g.shape[-1])) for _, g in self.dino.tokens(images)])

    def embed_regions(self, image, boxes):
        if len(boxes) == 0:
            return np.zeros((0, self.k * self.dino.model.config.hidden_size), np.float32)
        _, grid = self.dino.tokens([image])[0]
        out = []
        for b in boxes:
            r0, r1, c0, c1 = box_to_cells(b, image.shape[:2], grid.shape[:2])
            out.append(self._vlad(grid[r0:r1, c0:c1].reshape(-1, grid.shape[-1])))
        return np.stack(out)


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------

def make_extractor(cfg: dict | str) -> Extractor:
    """Build an extractor from a config dict (or its JSON string)."""
    if isinstance(cfg, str):
        cfg = json.loads(cfg)
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name == "classical":
        return ClassicalExtractor(**cfg)
    if name == "dinov2":
        return DinoV2Extractor(**cfg)
    if name == "vlad":
        return VLADExtractor(**cfg)
    raise ValueError(f"unknown extractor {name!r}")


def parse_extractor_arg(spec: str) -> dict:
    """CLI helper: 'dinov2' or 'dinov2:model_name=facebook/dinov2-base,pooling=mean'."""
    name, _, rest = spec.partition(":")
    cfg: dict = {"name": name}
    for item in filter(None, rest.split(",")):
        k, _, v = item.partition("=")
        if v.lower() in ("true", "false"):
            cfg[k] = v.lower() == "true"
        else:
            try:
                cfg[k] = int(v)
            except ValueError:
                try:
                    cfg[k] = float(v)
                except ValueError:
                    cfg[k] = v
    if name == "dinov2" and cfg.get("region_method") == "pool" and "pooling" not in cfg:
        cfg["pooling"] = "mean"   # pooled regions are mean patch tokens, so whole images must match
    return cfg
