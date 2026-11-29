import json, os, shutil, subprocess, sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from fake_p3m import make


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3m")
    make(tmp / "fake.zip")
    out = tmp / "input" / "p3m-prepared"
    subprocess.run([sys.executable, "prepare_data.py", "--zip", str(tmp / "fake.zip"), "--out", str(out), "--size", "64",
                    "--val-count", "8", "--workers", "2", "--check-counts", "0", "--encoder", "0"], cwd=ROOT, check=True,
                   capture_output=True)
    return out


def train(out, data_dir, *extra, model="effunet", nproc=2):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", "train.py",
           "--model", model, "--data-dir", str(data_dir), "--out-dir", str(out), "--epochs", "3", "--batch", "4",
           "--workers", "0", "--random-encoder", "1", *extra]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_prepared_data(data):
    m = json.load(open(data / "manifest.json"))
    assert {k: v["count"] for k, v in m["sets"].items()} == {"train": 48, "p500p": 6, "p500np": 6}
    assert sorted(m["split"]["fit"] + m["split"]["val"]) == list(range(48)) and len(m["split"]["val"]) == 8


def test_paused_twice_matches_uninterrupted(data, tmp_path):
    assert "ALL DONE" in train(tmp_path / "full", data)
    assert "NOT FINISHED" in train(tmp_path / "paused", data, "--stop-after-epochs", "1")
    assert "NOT FINISHED" in train(tmp_path / "paused", data, "--stop-after-epochs", "1")
    assert "ALL DONE" in train(tmp_path / "paused", data)
    for f in ("best", "last"):
        a = torch.load(tmp_path / "full" / "ckpt" / f"effunet_s1_{f}.pth")
        b = torch.load(tmp_path / "paused" / "ckpt" / f"effunet_s1_{f}.pth")
        assert all(torch.equal(a[k], b[k]) for k in a), f
    la = json.load(open(tmp_path / "full" / "logs" / "effunet_s1.json"))
    lb = json.load(open(tmp_path / "paused" / "logs" / "effunet_s1.json"))
    assert [h["val"] for h in la["history"]] == [h["val"] for h in lb["history"]] and len(lb["sessions"]) == 3


def run_notebook(name, cwd, overrides):
    """runs a notebook's code cells as Kaggle would, where %%writefile cells write their file, the settings cell is
    followed by the overrides, and the other cells run in one namespace"""
    nb = json.load(open(ROOT / "notebooks" / name))
    ns = {}
    os.chdir(cwd)
    try:
        for i, c in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
            src = "".join(c["source"])
            if src.startswith("%%writefile"):
                first, body = src.split("\n", 1)
                Path(cwd, first.split()[1]).write_text(body)
                continue
            exec(compile(src, f"{name}[{i}]", "exec"), ns)
            if i == 0:
                ns.update(overrides)
    finally:
        os.chdir(ROOT)
    return ns


def test_notebooks_match_scripts():
    for name in sorted(p.name for p in (ROOT / "notebooks").glob("*.ipynb")):
        for c in json.load(open(ROOT / "notebooks" / name))["cells"]:
            src = "".join(c["source"])
            if src.startswith("%%writefile"):
                first, body = src.split("\n", 1)
                assert body == (ROOT / first.split()[1]).read_text(), f"{name}: {first.split()[1]} differs"
