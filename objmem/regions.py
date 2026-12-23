"""Candidate object regions inside a frame.

Why regions at all? A toolbox often covers a small part of a frame. Whole-frame
descriptors (made for recognising *places*) are dominated by the walls and
floor, so a close-up photo of the toolbox may not match them. Describing
smaller regions lets the object itself be matched.

tiles   multi-scale sliding windows. No model, covers everything, but many
        windows contain half an object or only background.
owlv2   class-agnostic proposals from OWLv2's objectness head (Minderer et al.,
        2023): boxes that look like "a thing", ranked by objectness.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

Box = tuple[float, float, float, float]


def tile_boxes(width: int, height: int, scales: Sequence[float] = (0.5, 0.33),
               overlap: float = 0.5) -> list[Box]:
    """Square windows whose side is `scale * min(width, height)`, placed with
    the given overlap. The last row/column is shifted so the image edges are
    always covered."""
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    boxes: list[Box] = []
    m = min(width, height)
    for s in scales:
        side = max(8, int(round(s * m)))
        if side > m:
            continue
        stride = max(1, int(round(side * (1.0 - overlap))))
        xs = _starts(width, side, stride)
        ys = _starts(height, side, stride)
        boxes += [(float(x), float(y), float(x + side), float(y + side)) for y in ys for x in xs]
    return boxes


def _starts(length: int, side: int, stride: int) -> list[int]:
    starts = list(range(0, length - side + 1, stride))
    if starts[-1] + side < length:
        starts.append(length - side)
    return starts


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box a [4] against boxes b [N, 4]."""
    x0 = np.maximum(a[0], b[:, 0]); y0 = np.maximum(a[1], b[:, 1])
    x1 = np.minimum(a[2], b[:, 2]); y1 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5, top_k: int | None = None) -> np.ndarray:
    """Greedy non-maximum suppression; returns kept indices (best first)."""
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if top_k and len(keep) >= top_k:
            break
        rest = order[1:]
        order = rest[iou(boxes[i], boxes[rest]) <= iou_thr]
    return np.array(keep, int)


class OwlV2Proposer:
    """Class-agnostic object proposals from OWLv2's objectness logits.

    OWLv2 pads each image to a square (bottom/right) before predicting, so its
    normalised boxes are relative to the padded square of side max(h, w).
    """

    def __init__(self, model_name: str = "google/owlv2-base-patch16-ensemble", top_k: int = 20,
                 min_side_frac: float = 0.05, max_area_frac: float = 0.6, iou_thr: float = 0.5,
                 device: str | None = None, pretrained: bool = True):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        from .features import pick_device

        self.top_k, self.min_side_frac, self.max_area_frac, self.iou_thr = top_k, min_side_frac, max_area_frac, iou_thr
        self.device = pick_device(device)
        self._torch = torch
        if pretrained:
            self.processor = Owlv2Processor.from_pretrained(model_name)
            self.model = Owlv2ForObjectDetection.from_pretrained(model_name)
        else:  # random weights, for offline tests only
            from transformers import Owlv2Config
            self.processor = None
            self.model = Owlv2ForObjectDetection(Owlv2Config())
        self.model.eval().to(self.device)

    def raw(self, pixel_values, input_ids, attention_mask):
        with self._torch.inference_mode():
            out = self.model(pixel_values=pixel_values.to(self.device), input_ids=input_ids.to(self.device),
                             attention_mask=attention_mask.to(self.device))
        obj = out.objectness_logits[0].reshape(-1).float().cpu().numpy()
        boxes = out.pred_boxes[0].float().cpu().numpy()  # cx, cy, w, h in [0, 1] of padded square
        return obj, boxes

    def boxes_from_raw(self, obj: np.ndarray, cxcywh: np.ndarray, img_hw: tuple[int, int]) -> list[Box]:
        h, w = img_hw
        side = max(h, w)
        cx, cy, bw, bh = (cxcywh * side).T
        b = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        ok = (bw >= self.min_side_frac * w) & (bh >= self.min_side_frac * h) & (bw * bh <= self.max_area_frac * w * h)
        b, s = b[ok], obj[ok]
        keep = nms(b, s, self.iou_thr, self.top_k)
        return [tuple(map(float, b[i])) for i in keep]

    def __call__(self, rgb: np.ndarray) -> list[Box]:
        if self.processor is None:
            raise RuntimeError("random-weight proposer has no processor; use raw()/boxes_from_raw()")
        inputs = self.processor(text=[["an object"]], images=rgb, return_tensors="pt")
        obj, boxes = self.raw(inputs["pixel_values"], inputs["input_ids"], inputs["attention_mask"])
        return self.boxes_from_raw(obj, boxes, rgb.shape[:2])
