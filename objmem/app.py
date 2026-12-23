"""Interactive demo: upload a photo, see the top matching frames and where the
object was last seen on the floor plan.

    pip install -e ".[app]"
    objmem app banks/lab_dino          # then open http://127.0.0.1:7860
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .frames import frame_path
from .imageio import read_rgb
from .memory import MemoryBank
from .query import QueryParams, query_image
from .viz import plot_answer


def answer(bank: MemoryBank, rgb: np.ndarray, rel_threshold: float = 0.85, top_k: int = 5):
    """Returns (floor-plan figure, gallery [(image, caption)], text summary)."""
    res = query_image(bank, rgb, QueryParams(top_k=top_k, rel_threshold=rel_threshold))
    ds = bank.config["dataset_dir"]
    fig = plot_answer(res, ds)
    gallery = []
    for r in res.top.itertuples():
        img = read_rgb(frame_path(ds, r.file)).copy()
        if getattr(r, "kind", "frame") == "region":
            import cv2
            cv2.rectangle(img, (int(r.x0), int(r.y0)), (int(r.x1), int(r.y1)), (255, 0, 0), 3)
        gallery.append((img, f"frame {r.frame_id} | t={r.t:.1f}s | score {r.score:.3f}"))
    text = res.summary() + f"\n({res.latency_ms:.0f} ms)"
    return fig, gallery, text


def launch(bank_dir: str | Path, share: bool = False, port: int = 7860):
    import gradio as gr
    bank = MemoryBank.load(bank_dir)
    _ = bank.extractor  # load the model once, before the first request

    def run(img, thr, k):
        if img is None:
            return None, [], "Upload a photo first."
        return answer(bank, img, thr, int(k))

    with gr.Blocks(title="Where did the robot see it?") as demo:
        gr.Markdown("## Where did the robot see it?\nUpload a photo of an object. The memory of the robot's walk "
                    "is searched for it; the red star marks where it was last seen.")
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="numpy", label="query photo")
                thr = gr.Slider(0.5, 1.0, value=0.85, step=0.01, label="sighting threshold (fraction of best score)")
                k = gr.Slider(1, 10, value=5, step=1, label="top matches")
                btn = gr.Button("Search", variant="primary")
            with gr.Column(scale=2):
                plot = gr.Plot(label="floor plan")
                txt = gr.Textbox(label="answer", lines=8)
        gal = gr.Gallery(label="top matching frames", columns=5, height=260)
        btn.click(run, [img, thr, k], [plot, gal, txt])
    demo.launch(share=share, server_port=port)
