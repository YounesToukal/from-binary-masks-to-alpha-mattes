# evaluate_full.py - the evaluation of the study, in which every model predicts an alpha matte for each P3M-500-P and
# P3M-500-NP image and the matte is scored against the ground truth at the original resolution of the image.
# Segmentation models see the image at their training size (320 x 320) before their probability map is upsampled,
# while matting models see it at the glance size (512 x 512) and M2 then refines its edges at the original resolution.
# With --refine, M2 can also be scored with its refiner kept whole ("all"), kept only on the transition band ("edges")
# or turned off ("off"), under the name given by --name.
import os, json, argparse
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import data as D
import data_full as DF
import metrics_full as MF
from matting import MATTING
from models import build_model

SETS = {"p500p": "P3M-500-P", "p500np": "P3M-500-NP"}
SEG_SIZE = 320


def load(name, weights, device):
    model = MATTING[name]() if name in MATTING else build_model(name)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


@torch.no_grad()
def matte(model, name, img, device, glance=DF.GLANCE, seg_size=SEG_SIZE, refine="all"):
    """uint8 image (H,W,3) -> float32 alpha matte (H,W) at the same resolution"""
    H, W = img.shape[:2]
    size = glance if name in MATTING else seg_size
    small = torch.from_numpy(DF.resize(img, size))
    x = D.normalize(DF.to_float(small, device).unsqueeze(0))
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        if name in MATTING:
            full = D.normalize(DF.to_float(torch.from_numpy(img), device).unsqueeze(0))
            a = model.matte(x, full, refine=refine)
        else:
            a = F.interpolate(torch.sigmoid(model(x)[0].float()), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return a.float().clamp(0, 1).cpu().numpy()


def _score(job):
    pred, gt, trimap = job
    return MF.all_metrics(pred.astype(np.float32) / 255, gt.astype(np.float32) / 255, trimap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)                   # effunet, unet, u2net, s1, s2, m1 or m2
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-dir", required=True)                # the data made by prepare_fullres.py
    ap.add_argument("--out", required=True)
    ap.add_argument("--glance", type=int, default=DF.GLANCE)    # the matting models' glance size
    ap.add_argument("--seg-size", type=int, default=SEG_SIZE)   # the segmentation models' training size
    ap.add_argument("--refine", default="all", choices=["all", "edges", "off"])   # M2 only
    ap.add_argument("--name", default="")                       # name of the output files, by default the model's
    ap.add_argument("--save", default="0,1,2")                  # indices of the images whose mattes are saved
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--max-images", type=int, default=0)        # tests only
    a = ap.parse_args()
    name = a.name or a.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    model = load(a.model, a.weights, device)
    m = DF.manifest(a.data_dir)
    save = {int(i) for i in a.save.split(",") if i}
    summary = {"model": a.model, "name": name, "refine": a.refine, "weights": a.weights, "params": sum(p.numel() for p in model.parameters()),
               "resolution": "original", "threshold_masks": 0.5}
    with Pool(a.workers) as pool:
        for key, title in SETS.items():
            data = DF.Packed(a.data_dir, key)
            n = len(data) if not a.max_images else min(a.max_images, len(data))
            jobs, results = [], []
            for i in range(n):
                img, gt, tri = data.image(i), data.alpha(i), data.trimap(i)
                pred = (matte(model, a.model, img, device, a.glance, a.seg_size, a.refine) * 255 + 0.5).astype(np.uint8)   # stored as an 8-bit matte
                if i in save:
                    Image.fromarray(pred).save(os.path.join(a.out, f"{name}_{key}_{i:03d}.png"))
                jobs.append(pool.apply_async(_score, ((pred, gt, tri),)))
                if len(jobs) >= 4 * a.workers:                  # keep memory bounded
                    results += [j.get() for j in jobs]
                    jobs = []
            results += [j.get() for j in jobs]
            names = m["sets"][key]["names"][:n]
            with open(os.path.join(a.out, f"{name}_{key}_full.csv"), "w") as f:
                f.write("image," + ",".join(MF.NAMES) + "\n")
                f.writelines(f"{nm}," + ",".join(f"{r[k]:.6f}" for k in MF.NAMES) + "\n" for nm, r in zip(names, results))
            summary[key] = {"set": title, "images": n, **{k: float(np.nanmean([r[k] for r in results])) for k in MF.NAMES}}
            print(f"{name} on {title}: " + "  ".join(f"{k} {summary[key][k]:.4f}" for k in MF.NAMES), flush=True)
    with open(os.path.join(a.out, f"{name}_full_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
