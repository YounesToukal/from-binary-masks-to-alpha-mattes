# build_notebooks.py - writes the three Kaggle notebooks from the scripts of the repository, saving each script to disk
# with a %%writefile cell so that every notebook runs on its own, and should be run again after any script changes.
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def script(name):
    return nbf.v4.new_code_cell(f"%%writefile {name}\n" + (ROOT / name).read_text())


def notebook(path, cells, accelerator):
    nb = nbf.v4.new_notebook()
    for i, c in enumerate(cells):
        c.id = f"cell-{i}"                    # stable ids, so rebuilding an unchanged notebook changes nothing
    nb.cells = cells
    nb.metadata = dict(KAGGLE, kaggle={"accelerator": accelerator, "isInternetEnabled": accelerator == "none",
                                       "language": "python", "sourceType": "notebook", "isGpuEnabled": accelerator != "none"})
    nbf.write(nb, ROOT / "notebooks" / path)


# ---------------------------------------------------------------------------------------------------------------
#  1 · Prepare the data
# ---------------------------------------------------------------------------------------------------------------
PREPARE_MD = """# 1 · Prepare the data

This notebook prepares P3M-10k twice for the two training notebooks, which can then work without the original zip and
without Internet. It downloads the dataset from the link of its official repository
([JizhiziLi/P3M](https://github.com/JizhiziLi/P3M)), resizes every image and alpha matte to 320 × 320 for the
segmentation architectures, and also packs every image at high resolution, together with the test trimaps, for the matting
architectures and for the evaluation at the original resolution. Both versions hold out the same 500 training images, which
serve to choose the best epoch.

Since the download needs Internet but no GPU, the notebook runs with the accelerator set to **None** and **Internet**
turned on, and running it means accepting the
[release agreement](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf) of
P3M-10k. When the run ends, open the version's **Output** and click **New Dataset** to turn the result into a
**private** dataset, which then becomes an input of `2_baselines` and `3_segmentation_and_matting` and contains the
two folders described below.

| Output | Content |
|---|---|
| `p3m/` | the 9,421 training images and the two test sets, P3M-500-P (faces blurred) and P3M-500-NP (faces not blurred), resized to 320 × 320, with the ImageNet weights of EfficientNet-B0 |
| `p3m_full/` | the same images at high resolution (training images with their longer side capped at 1,536 pixels, test images unchanged), the test trimaps, and the ImageNet weights of ConvNeXt-Tiny |"""

PREPARE_SETTINGS = """
ZIP      = "/tmp/P3M-10k.zip"   # downloaded there (5.8 GB, not part of the output)
OUT      = "/kaggle/working"    # becomes the dataset
SIZE     = 320                  # image size of the thesis protocol
MAX_SIDE = 1536                 # high-resolution training images: longer side at most this; test images are kept as they are
"""

PREPARE_RUN = """
!python prepare_data.py --zip {ZIP} --out {OUT}/p3m --size {SIZE}
!python prepare_fullres.py --zip {ZIP} --out {OUT}/p3m_full --max-side {MAX_SIDE}
!du -sh {OUT}/p3m {OUT}/p3m_full
"""

notebook("1_prepare_data.ipynb", [nbf.v4.new_markdown_cell(PREPARE_MD), code(PREPARE_SETTINGS),
                                  script("prepare_data.py"), script("prepare_fullres.py"), code(PREPARE_RUN)], "none")

# ---------------------------------------------------------------------------------------------------------------
#  Shared by the two training notebooks
# ---------------------------------------------------------------------------------------------------------------
SETTINGS = """
# ══════════════════════════════════════════════════════════════════════════
#  Settings. The defaults follow the protocol of the README (20 epochs, batch 10, Adam 1e-4).
# ══════════════════════════════════════════════════════════════════════════
import time
SESSION_T0 = time.time()        # Kaggle's 12 hours run from the start of the session

MODELS        = {models}   # trained one after the other, then evaluated
SEED          = 1
EPOCHS        = 20
BATCH         = 10              # images per step, shared by the GPUs (5 per T4)
LR            = 1e-4
TIME_BUDGET_H = 11.25           # nothing starts unless it ends before this; with less than 12 h of weekly GPU quota
                                # left, set it to the remaining quota minus 0.75
NCCL_P2P_DISABLE = True         # the T4s exchange gradients through host memory (safe default on Kaggle)
{extra}
INPUT_ROOT   = "/kaggle/input"
OUTPUT_DIR   = "/kaggle/working"
POLL_SECONDS = 300              # progress print interval
EXTRA_ARGS   = []               # quick tests only, e.g. ["--max-images", "200", "--stop-after-epochs", "1"]
"""

LIB = """
# ══════════════════════════════════════════════════════════════════════════
#  Find the data, carry runs forward from the previous version, train a model on every GPU, and run an evaluation
#  only if it ends before the deadline.
# ══════════════════════════════════════════════════════════════════════════
import os, sys, glob, json, shutil, subprocess
import torch

RUN = os.path.join(OUTPUT_DIR, "run")
EVAL, STUDY, IMAGES = (os.path.join(OUTPUT_DIR, d) for d in ("eval", "study", "images"))
DEADLINE = SESSION_T0 + TIME_BUDGET_H * 3600


def find_data(key):
    \"\"\"the folder made by 1_prepare_data whose manifest has this key: "size" (320 x 320) or "max_side_train" (high resolution)\"\"\"
    found = [os.path.dirname(p) for p in glob.glob(os.path.join(INPUT_ROOT, "**", "manifest.json"), recursive=True)
             if key in json.load(open(p))]
    assert len(found) == 1, f"expected one folder made by 1_prepare_data with '{key}' under {INPUT_ROOT}, found {found}"
    return found[0]


def read_log(path):
    return json.load(open(path)) if os.path.exists(path) else {"history": []}


def model_log(model):
    return read_log(os.path.join(RUN, "logs", f"{model}_s{SEED}.json"))


def trained(model):
    return model_log(model).get("status") == "trained"


def carry(model):
    \"\"\"copies this model's run and evaluations from the most advanced earlier version among the inputs\"\"\"
    tag = f"{model}_s{SEED}"
    if os.path.exists(os.path.join(RUN, "logs", f"{tag}.json")):
        return
    logs = glob.glob(os.path.join(INPUT_ROOT, "**", "run", "logs", f"{tag}.json"), recursive=True)
    if not logs:
        return
    src = os.path.dirname(os.path.dirname(os.path.dirname(max(logs, key=lambda p: len(read_log(p)["history"])))))
    for sub, pattern in (("run", f"**/{tag}*"), ("eval", f"{model}_*"), ("study", f"{model}_*")):
        for f in glob.glob(os.path.join(src, sub, pattern), recursive=True):
            if os.path.isfile(f):
                dst = os.path.join(OUTPUT_DIR, os.path.relpath(f, src))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(f, dst)
    print(f"{tag}: continuing from {src} ({len(model_log(model)['history'])} epochs done)")


def train(model, script, data_dir, extra=()):
    \"\"\"one model on every GPU, until it is trained or its next epoch would not end before the deadline\"\"\"
    n_gpu = max(torch.cuda.device_count(), 1)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpu}", script,
           "--model", model, "--seed", str(SEED), "--epochs", str(EPOCHS), "--batch", str(BATCH), "--lr", str(LR),
           "--data-dir", data_dir, "--out-dir", RUN, "--deadline", str(DEADLINE)] + list(extra) + EXTRA_ARGS
    log_path = os.path.join(OUTPUT_DIR, f"train_{model}.log")
    env = dict(os.environ, NCCL_P2P_DISABLE="1" if NCCL_P2P_DISABLE else "0")
    with open(log_path, "a") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        last = time.time()
        while p.poll() is None:
            time.sleep(5)
            if time.time() - last >= POLL_SECONDS:
                lines = open(log_path).read().splitlines()
                print(lines[-1] if lines else "starting...", flush=True)
                last = time.time()
    lines = open(log_path).read().splitlines()
    print("\\n".join(l for l in lines[-25:] if l.startswith(("[", "ALL DONE", "NOT FINISHED"))), flush=True)
    assert p.returncode == 0, f"training {model} failed: see {log_path}\\n" + "\\n".join(lines[-30:])
    return trained(model)


def evaluate(script, model, out, minutes, args, name=""):
    \"\"\"one evaluation; skipped if an earlier version did it, left to the next version if it would not end in time\"\"\"
    name = name or model
    summary = os.path.join(out, f"{name}_full_summary.json" if script == "evaluate_full.py" else f"{name}_summary.json")
    if os.path.exists(summary):
        return True
    if time.time() + minutes * 60 > DEADLINE:
        return False
    subprocess.run([sys.executable, script, "--model", model, "--out", out] + args + (["--name", name] if name != model else []),
                   check=True)
    return True


def weights(model):
    return os.path.join(RUN, "ckpt", f"{model}_s{SEED}_best.pth")


def evaluate_segmentation(model):
    \"\"\"a segmentation model: thesis protocol at 320 x 320, then full resolution\"\"\"
    return (evaluate("evaluate.py", model, EVAL, 5, ["--weights", weights(model), "--data-dir", DATA_320])
            and evaluate("evaluate_full.py", model, STUDY, 20, ["--weights", weights(model), "--data-dir", DATA_FULL,
                                                               "--seg-size", str(model_log(model)["size"])]))


DATA_320, DATA_FULL = find_data("size"), find_data("max_side_train")
"""

# ---------------------------------------------------------------------------------------------------------------
#  2 · Baselines
# ---------------------------------------------------------------------------------------------------------------
THESIS_MD = """# 2 · Train and evaluate the baselines

This notebook trains the three baselines of the study one after the other on Kaggle's two T4s, namely the EfficientNet
U-Net of the thesis, U²-Net and U-Net, and then scores each of them on the two P3M-10k test sets, first at 320 × 320 and
then at the original resolution of every image, where the architectures of `3_segmentation_and_matting` are scored too. All
three follow the same protocol, with 320 × 320 images, batches of 10 images split over the two GPUs, Adam with a
learning rate of 1e-4 and 20 epochs, after each of which the 500 held-out training images are scored so that the
weights of the best epoch can be kept.

| Model | Architecture |
|---|---|
| `effunet` | the EfficientNet U-Net, with an EfficientNet-B0 encoder, a residual U-Net decoder and deep supervision |
| `u2net` | U²-Net (Qin et al., 2020) |
| `unet` | U-Net (Ronneberger et al., 2015) |

The notebook runs with the accelerator set to **GPU T4 x2** and reads the dataset made by `1_prepare_data`, which you
add in the right panel through **Add Input**, **Your Work** and **Datasets**. Clicking **Save Version → Save & Run All
(Commit)** then starts the run, in which an epoch or an evaluation only begins if it can end before `TIME_BUDGET_H`, so
that every version stops before Kaggle's 12-hour limit. When a version ends with `NOT FINISHED`, adding its output as
an input as well, from **Notebooks**, and running **Save & Run All** again lets the work continue where it stopped.

At the end, the weights, logs and resume states are in `run/`, the scores at 320 × 320 in `eval/`, the scores at full
resolution in `study/`, and the figures in `images/`, next to the training logs."""

THESIS_RUN = """
import numpy as np
import figures as Fg

done = True
for m in MODELS:                                  # 1. train, one model after the other
    carry(m)
    if not trained(m) and not train(m, "train.py", DATA_320):
        done = False
        break
for m in MODELS if done else []:                  # 2. evaluate: thesis protocol, then full resolution
    done = evaluate_segmentation(m)
    if not done:
        break

if done:                                          # 3. figures and scores
    logs = {m: model_log(m) for m in MODELS}
    summaries = {m: json.load(open(os.path.join(EVAL, f"{m}_summary.json"))) for m in MODELS}
    os.makedirs(IMAGES, exist_ok=True)
    Fg.architecture(os.path.join(IMAGES, "architecture.png"))
    Fg.curves(logs, os.path.join(IMAGES, "validation_iou.png"))
    Fg.scores(summaries, os.path.join(IMAGES, "test_scores.png"))
    images = np.load(os.path.join(DATA_320, "p500p_images.npy"), mmap_mode="r")
    alpha = np.load(os.path.join(DATA_320, "p500p_alpha.npy"), mmap_mode="r")
    probs = {m: np.load(os.path.join(EVAL, f"{m}_p500p_probs.npy"), mmap_mode="r") for m in MODELS}
    Fg.examples(images, alpha, probs, EXAMPLES, os.path.join(IMAGES, "examples.png"))

    print(f"{'model':10s} {'set':11s} " + " ".join(f"{k:>9s}" for k in ("iou", "precision", "recall", "dice", "mae")))
    for m, s in summaries.items():
        for key in ("p500p", "p500np"):
            print(f"{m:10s} {s[key]['set']:11s} " + " ".join(f"{s[key][k]:9.4f}" for k in ("iou", "precision", "recall", "dice", "mae")))
    for m, log in logs.items():
        print(f"{m}: {log['params']:,} parameters, best epoch {log['best_epoch']} of {log['epochs']}")
print("ALL DONE" if done else "NOT FINISHED, so add this version's output as an input and run Save & Run All again")
"""

THESIS_EXTRA = """EXAMPLES      = [0, 1, 2, 3]    # P3M-500-P images shown in the example figure
"""

notebook("2_baselines.ipynb", [nbf.v4.new_markdown_cell(THESIS_MD),
                            code(SETTINGS.format(models='["effunet", "u2net", "unet"]', extra=THESIS_EXTRA)),
                            script("u2net.py"), script("models.py"), script("data.py"), script("train.py"),
                            script("evaluate.py"), script("figures.py"), script("data_full.py"), script("matting.py"),
                            script("metrics_full.py"), script("evaluate_full.py"), code(LIB), code(THESIS_RUN)],
         "nvidiaTeslaT4")

# ---------------------------------------------------------------------------------------------------------------
#  3 · Stronger networks and matting
# ---------------------------------------------------------------------------------------------------------------
BEYOND_MD = """# 3 · Train and evaluate the segmentation and matting architectures

This notebook trains the four architectures of the study one after the other on Kaggle's two T4s, with the same protocol as
the baselines, and then evaluates them and draws the figures of the study. The first two keep the binary masks of the
thesis but use a stronger architecture, and the last two predict soft alpha mattes instead.

| Model | Architecture |
|---|---|
| `s1` | a ConvNeXt-Tiny encoder pretrained on ImageNet, with the decoder of the thesis, at 320 × 320 |
| `s2` | S1 with a new decoder that adds pyramid pooling, attention-gated skip connections and an image reference at every level |
| `m1` | S2 split into a glance head, which classifies every pixel as background, transition or foreground, and a focus head, which predicts the alpha of the transition band, the two being fused into one alpha matte at 512 × 512 |
| `m2` | M1 with a refiner that re-predicts the alpha at the original resolution on 96 × 96 patches around the edges |

S1 and S2 are scored at 320 × 320 and at the original resolution, while M1 and M2 are scored at the original resolution
only. M2 is then scored twice more on the same weights, once with its refiner turned off and once with the refiner's
output kept only on the edge band, which measures what the refiner adds. Finally, the study compares every architecture
scored at the original resolution, including the three baselines of `2_baselines`.

The notebook runs with the accelerator set to **GPU T4 x2** and reads two inputs, the dataset made by `1_prepare_data`,
found under **Datasets**, and the output of `2_baselines`, found under **Notebooks**, both added through **Add Input**
and **Your Work**. As in `2_baselines`, a version that ends with `NOT FINISHED` continues where it stopped once its
output is added as an input as well and **Save & Run All** is run again, and the same step adds new evaluations
without training the models again.

At the end, the weights and logs are in `run/`, the scores at 320 × 320 in `eval/`, the full-resolution scores of every
architecture in `study/`, and the figures of the study in `images/`, next to the training logs."""

BEYOND_RUN = """
import numpy as np
from PIL import Image
import figures as Fg, data_full as DF

SEGMENTATION = ("s1", "s2")                       # trained and evaluated like the EfficientNet U-Net
convnext = [] if "--random-encoder" in EXTRA_ARGS else ["--encoder-weights", os.path.join(DATA_FULL, "convnext_tiny_imagenet.pth")]

done = True
for m in MODELS:                                  # 1. train, one model after the other
    carry(m)
    if trained(m):
        continue
    ok = (train(m, "train.py", DATA_320, convnext) if m in SEGMENTATION
          else train(m, "train_matte.py", DATA_FULL, ["--glance", str(GLANCE)]))
    if not ok:
        done = False
        break
for m in MODELS if done else []:                  # 2. evaluate
    done = (evaluate_segmentation(m) if m in SEGMENTATION
            else evaluate("evaluate_full.py", m, STUDY, 25, ["--weights", weights(m), "--data-dir", DATA_FULL,
                                                             "--glance", str(GLANCE)]))
    if not done:
        break
for refine in REFINER_TESTS if done else []:      # 3. M2 again, with its refiner limited to the edge band or turned off
    done = evaluate("evaluate_full.py", "m2", STUDY, 25, ["--weights", weights("m2"), "--data-dir", DATA_FULL,
                                                          "--glance", str(GLANCE), "--refine", refine], name=f"m2_{refine}")
    if not done:
        break

if done:                                          # 4. the study: every model scored at full resolution
    for f in glob.glob(os.path.join(INPUT_ROOT, "**", "study", "*"), recursive=True):
        dst = os.path.join(STUDY, os.path.basename(f))
        if os.path.isfile(f) and not os.path.exists(dst):
            shutil.copy2(f, dst)
    summaries = {m: json.load(open(os.path.join(STUDY, f"{m}_full_summary.json"))) for m in Fg.STUDY
                 if os.path.exists(os.path.join(STUDY, f"{m}_full_summary.json"))}
    os.makedirs(IMAGES, exist_ok=True)
    Fg.segmentation_architectures(os.path.join(IMAGES, "segmentation_architectures.png"))
    Fg.matting_architectures(os.path.join(IMAGES, "matting_architectures.png"))
    Fg.progression(summaries, os.path.join(IMAGES, "sad_by_architecture.png"))
    Fg.error_split(summaries, os.path.join(IMAGES, "error_split.png"))
    Fg.per_image(os.path.join(STUDY, "m1_p500np_full.csv"), os.path.join(STUDY, "m2_p500np_full.csv"), "m1", "m2",
                 "P3M-500-NP", os.path.join(IMAGES, "m1_vs_m2.png"))
    close = [m for m in CLOSE_UPS if m in summaries]
    data = DF.Packed(DATA_FULL, "p500p")
    mattes = {m: [np.array(Image.open(os.path.join(STUDY, f"{m}_p500p_{i:03d}.png"))) for i in EXAMPLES] for m in close}
    Fg.edges([data.image(i) for i in EXAMPLES], [data.alpha(i) for i in EXAMPLES], mattes, os.path.join(IMAGES, "edges.png"))

    for m in (m for m in MODELS if m in SEGMENTATION):
        s = json.load(open(os.path.join(EVAL, f"{m}_summary.json")))
        print(f"{m} at 320 x 320: " + " | ".join(f"{s[k]['set']} IoU {s[k]['iou']:.4f}  Dice {s[k]['dice']:.4f}  "
                                                 f"MAE {s[k]['mae']:.4f}" for k in ("p500p", "p500np")))
    cols = ("sad", "mse", "grad", "conn", "sad_t", "iou", "biou")
    for key in ("p500p", "p500np"):
        print(f"\\n{next(iter(summaries.values()))[key]['set']}, full resolution\\n| Model | Parameters | "
              + " | ".join(c.upper().replace("_", "-") for c in cols) + " |")
        print("|---|---|" + "---|" * len(cols))
        for m, s in summaries.items():
            print(f"| {Fg.NAMES[m]} | {s['params'] / 1e6:.1f} M | " + " | ".join(
                f"{s[key][c] * (1000 if c == 'mse' else 1):.4f}" for c in cols) + " |")
    print("\\nMSE is multiplied by 1000. Models in the study: " + ", ".join(summaries))

    refiner = ["m1", "m2_off", "m2_edges", "m2"]  # what M2's refiner adds, on the same weights
    if all(os.path.exists(os.path.join(STUDY, f"{m}_full_summary.json")) for m in refiner):
        print("\\nM2's refiner\\n| Model | Set | SAD | SAD-T | SAD outside the band | Images with SAD > 50 |\\n|---|---|---|---|---|---|")
        for key in ("p500p", "p500np"):
            for m in refiner:
                s = json.load(open(os.path.join(STUDY, f"{m}_full_summary.json")))[key]
                rows = [l.split(",") for l in open(os.path.join(STUDY, f"{m}_{key}_full.csv")).read().splitlines()[1:]]
                sad = np.array([float(r[1]) for r in rows])
                print(f"| {Fg.NAMES[m]} | {s['set']} | {s['sad']:.2f} | {s['sad_t']:.2f} | {s['sad'] - s['sad_t']:.2f} | "
                      f"{int((sad > 50).sum())} |")
    for m in MODELS:
        log = model_log(m)
        print(f"{m}: {log['params']:,} parameters, best epoch {log['best_epoch']} of {log['epochs']}")
print("ALL DONE" if done else "NOT FINISHED, so add this version's output as an input and run Save & Run All again")
"""

BEYOND_EXTRA = """GLANCE        = 512             # size of the whole image seen by the matting models' glance network
EXAMPLES      = [0, 1, 2]       # P3M-500-P images of the close-ups (their mattes are saved by every evaluation)
CLOSE_UPS     = ["effunet", "s2", "m2"]
REFINER_TESTS = ["off", "edges"]                # M2 scored again with its refiner turned off, then only on the edge band
"""

notebook("3_segmentation_and_matting.ipynb", [nbf.v4.new_markdown_cell(BEYOND_MD),
                                       code(SETTINGS.format(models='["s1", "s2", "m1", "m2"]', extra=BEYOND_EXTRA)),
                                       script("u2net.py"), script("models.py"), script("data.py"), script("train.py"),
                                       script("evaluate.py"), script("data_full.py"), script("matting.py"),
                                       script("train_matte.py"), script("metrics_full.py"), script("evaluate_full.py"),
                                       script("figures.py"), code(LIB), code(BEYOND_RUN)], "nvidiaTeslaT4")
