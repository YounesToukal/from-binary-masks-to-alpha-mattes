import json, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from fake_p3m import make
from test_pipeline import run_notebook


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3m_full")
    make(tmp / "fake.zip")
    out = tmp / "input" / "p3m-full"
    subprocess.run([sys.executable, "prepare_fullres.py", "--zip", str(tmp / "fake.zip"), "--out", str(out),
                    "--max-side", "200", "--val-count", "8", "--workers", "2", "--check-counts", "0", "--encoder", "0"],
                   cwd=ROOT, check=True, capture_output=True)
    return out


def matte_run(out, data_dir, *extra, model="m2"):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "train_matte.py",
           "--model", model, "--data-dir", str(data_dir), "--out-dir", str(out), "--epochs", "3", "--batch", "4",
           "--workers", "0", "--glance", "64", "--random-encoder", "1", *extra]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_full_data(full):
    import data_full as DF
    m = DF.manifest(full)
    assert {k: v["count"] for k, v in m["sets"].items()} == {"train": 48, "p500p": 6, "p500np": 6}
    test = DF.Packed(full, "p500p")
    assert test.trimap(0) is not None and set(np.unique(test.trimap(0))) <= {0, 128, 255}
    assert max(max(s) for s in m["sets"]["train"]["sizes"]) <= 200
    sample = DF.MattingTrain(full, range(4), 1, glance=64)[0]
    assert sample[2].shape == (DF.PATCHES, DF.PATCH, DF.PATCH, 3)


def test_split_matches_the_thesis_data(full, tmp_path):
    make(tmp_path / "fake.zip")
    subprocess.run([sys.executable, "prepare_data.py", "--zip", str(tmp_path / "fake.zip"), "--out", str(tmp_path / "d"),
                    "--size", "64", "--val-count", "8", "--workers", "2", "--check-counts", "0", "--encoder", "0"],
                   cwd=ROOT, check=True, capture_output=True)
    a = json.load(open(tmp_path / "d" / "manifest.json"))
    b = json.load(open(full / "manifest.json"))
    assert a["split"] == b["split"] and a["sets"]["train"]["names"] == b["sets"]["train"]["names"]


def test_matting_paused_twice_matches_uninterrupted(full, tmp_path):
    assert "ALL DONE" in matte_run(tmp_path / "full", full)
    assert "NOT FINISHED" in matte_run(tmp_path / "paused", full, "--stop-after-epochs", "1")
    assert "NOT FINISHED" in matte_run(tmp_path / "paused", full, "--stop-after-epochs", "1")
    assert "ALL DONE" in matte_run(tmp_path / "paused", full)
    for f in ("best", "last"):
        a = torch.load(tmp_path / "full" / "ckpt" / f"m2_s1_{f}.pth")
        b = torch.load(tmp_path / "paused" / "ckpt" / f"m2_s1_{f}.pth")
        assert all(torch.equal(a[k], b[k]) for k in a), f


def test_notebooks(full, tmp_path):
    """2_baselines paused after one epoch and continued in a second version, then 3_segmentation_and_matting with its output"""
    inp = tmp_path / "input"
    shutil.copytree(full, inp / "p3m-data" / "p3m_full")
    subprocess.run([sys.executable, "prepare_data.py", "--zip", str(full.parent.parent / "fake.zip"), "--out",
                    str(inp / "p3m-data" / "p3m"), "--size", "64", "--val-count", "8", "--workers", "2", "--check-counts",
                    "0", "--encoder", "0"], cwd=ROOT, check=True, capture_output=True)
    common = {"INPUT_ROOT": str(inp), "EPOCHS": 2, "BATCH": 4, "POLL_SECONDS": 1, "EXAMPLES": [0, 1]}
    quick = ["--random-encoder", "1", "--workers", "0"]
    v1, v2, beyond = (tmp_path / d for d in ("thesis-v1", "thesis-v2", "beyond"))
    for d in (v1, v2, beyond):
        d.mkdir()
    thesis = dict(common, MODELS=["effunet", "unet"])
    run_notebook("2_baselines.ipynb", v1, dict(thesis, OUTPUT_DIR=str(v1), EXTRA_ARGS=quick + ["--stop-after-epochs", "1"]))
    assert "NOT FINISHED" in (v1 / "train_effunet.log").read_text() and not (v1 / "eval").exists()
    shutil.copytree(v1, inp / "thesis-version-1")          # version 1's output, added as an input of version 2
    run_notebook("2_baselines.ipynb", v2, dict(thesis, OUTPUT_DIR=str(v2), EXTRA_ARGS=quick))
    for m in ("effunet", "unet"):
        assert json.load(open(v2 / "run" / "logs" / f"{m}_s1.json"))["status"] == "trained"
        s = json.load(open(v2 / "eval" / f"{m}_summary.json"))
        assert s["p500p"]["images"] == 6 and s["p500np"]["images"] == 6
        assert (v2 / "study" / f"{m}_full_summary.json").exists()
    assert len(json.load(open(v2 / "run" / "logs" / "effunet_s1.json"))["sessions"]) == 2
    assert all((v2 / "images" / f).exists() for f in ("validation_iou.png", "test_scores.png", "examples.png"))
    shutil.copytree(v2, inp / "thesis-version-2")
    run_notebook("3_segmentation_and_matting.ipynb", beyond, dict(common, OUTPUT_DIR=str(beyond), EPOCHS=1, GLANCE=64,
                                                            EXTRA_ARGS=quick))
    for m in ("effunet", "unet", "s1", "s2", "m1", "m2"):
        s = json.load(open(beyond / "study" / f"{m}_full_summary.json"))
        assert s["p500p"]["images"] == 6 and s["params"] > 0
    for name in ("m2_off", "m2_edges"):                     # M2 scored again on the same weights
        s = json.load(open(beyond / "study" / f"{name}_full_summary.json"))
        assert s["model"] == "m2" and s["p500np"]["images"] == 6
    assert (beyond / "eval" / "s2_summary.json").exists()
    assert all((beyond / "images" / f).exists() for f in ("sad_by_architecture.png", "error_split.png", "m1_vs_m2.png", "edges.png"))
