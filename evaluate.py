# evaluate.py - scores a trained model at the training resolution on the two P3M-10k test sets, P3M-500-P (faces
# blurred, like the training images) and P3M-500-NP (faces not blurred), and writes the metrics of every image, their
# means, and the uint8 probability maps that the figures use.
import os, json, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

import data as D
from models import build_model

SETS = {"p500p": "P3M-500-P", "p500np": "P3M-500-NP"}


def load(model_name, weights, device):
    model = build_model(model_name)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


@torch.no_grad()
def predict(model, img, device):
    """uint8 images (B,H,W,3) -> foreground probabilities (B,1,H,W)"""
    x, _ = D.to_float(img, torch.zeros(img.shape[:3], dtype=torch.uint8), device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        return torch.sigmoid(model(D.normalize(x))[0].float())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["effunet", "unet", "u2net", "s1", "s2"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    model = load(a.model, a.weights, device)
    names = D.manifest(a.data_dir)["sets"]
    summary = {"model": a.model, "weights": a.weights, "threshold": 0.5}
    for key, title in SETS.items():
        ds = D.P3M(a.data_dir, key)
        probs = np.lib.format.open_memmap(os.path.join(a.out, f"{a.model}_{key}_probs.npy"), "w+", np.uint8,
                                          (len(ds), D.manifest(a.data_dir)["size"], D.manifest(a.data_dir)["size"]))
        rows = []
        for img, alpha, idx in DataLoader(ds, batch_size=a.batch, num_workers=2):
            p = predict(model, img, device)
            m = D.image_metrics(p, D.target(alpha.to(device).unsqueeze(1).float() / 255)).cpu().numpy()
            probs[idx.numpy()] = (p[:, 0].cpu().numpy() * 255 + 0.5).astype(np.uint8)
            rows += [[names[key]["names"][i], *r] for i, r in zip(idx.tolist(), m)]
        probs.flush()
        with open(os.path.join(a.out, f"{a.model}_{key}.csv"), "w") as f:
            f.write("image," + ",".join(D.METRICS) + "\n")
            f.writelines(f"{r[0]}," + ",".join(f"{v:.6f}" for v in r[1:]) + "\n" for r in rows)
        means = np.array([r[1:] for r in rows]).mean(0)
        summary[key] = {"set": title, "images": len(rows), **{k: float(v) for k, v in zip(D.METRICS, means)}}
        print(f"{a.model} on {title}: " + "  ".join(f"{k} {summary[key][k]:.4f}" for k in D.METRICS), flush=True)
    with open(os.path.join(a.out, f"{a.model}_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
