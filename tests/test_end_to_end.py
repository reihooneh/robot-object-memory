"""Whole pipeline on a small synthetic lab (classical features, no download)."""

import pandas as pd
import pytest

from objmem.cli import main
from objmem.evaluate import evaluate
from objmem.features import ClassicalExtractor
from objmem.memory import MemoryBank
from objmem.query import query_image


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    d = tmp_path_factory.mktemp("lab")
    main(["synth", str(d / "synth"), "--fps", "2", "--width", "320", "--height", "240"])
    return d / "synth"


def test_dataset_files(lab):
    for f in ["frames.csv", "poses.csv", "keyframes.csv", "labels.csv", "queries.csv", "objects.csv",
              "floorplan.png", "floorplan.json"]:
        assert (lab / f).exists(), f
    poses = pd.read_csv(lab / "poses.csv")
    gt = pd.read_csv(lab / "gt_poses.csv")
    # straight segments between keyframes -> interpolation error stays small
    err = ((poses[["x", "y"]] - gt[["x", "y"]]) ** 2).sum(axis=1) ** 0.5
    assert err.max() < 0.6


def test_build_query_evaluate(lab, tmp_path):
    bank = MemoryBank.build(lab, ClassicalExtractor(), mode="both", verbose=False)
    bank.save(tmp_path / "bank")
    bank = MemoryBank.load(tmp_path / "bank")
    q = pd.read_csv(lab / "queries.csv").iloc[0]
    res = query_image(bank, lab / q["file"])
    assert len(res.top) == 5 and res.last_seen is not None
    r = evaluate(bank, lab, verbose=False)
    s = r["summary"]
    assert s["n_queries"] > 0
    # far above a random ranking (objects are visible in well under 20% of frames)
    assert s["R@5"]["mean"] > 0.5


def test_cli_compare_and_vsa(lab, tmp_path):
    main(["build", str(lab), str(tmp_path / "b_frame"), "--extractor", "classical", "--mode", "frame"])
    main(["compare", str(lab), str(tmp_path / "res"), "--bank", f"frame={tmp_path / 'b_frame'}"])
    assert (tmp_path / "res" / "comparison.csv").exists()
    main(["vsa", str(tmp_path / "b_frame"), str(lab), "--out", str(tmp_path / "res"), "--dims", "512"])
    df = pd.read_csv(tmp_path / "res" / "vsa.csv")
    assert {"random ranking", "exact float16", "binary", "bundle", "bind"} <= set(df["method"])
