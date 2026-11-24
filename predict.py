# predict.py - removes the background of your own images with a trained model, by resizing each image to the training
# size, predicting its mask, resizing the mask back to the original size and saving the result as a PNG with
# transparency.
import os, glob, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evaluate import load, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="effunet", choices=["effunet", "unet", "u2net", "s1", "s2"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)            # a folder of images, or one image
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=320)       # the training size
    ap.add_argument("--soft", type=int, default=0)         # 1 keeps the probability as transparency (softer edges)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load(a.model, a.weights, device)
    paths = [a.images] if os.path.isfile(a.images) else sorted(
        p for p in glob.glob(os.path.join(a.images, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    os.makedirs(a.out, exist_ok=True)
    for path in paths:
        img = Image.open(path).convert("RGB")
        x = torch.from_numpy(np.array(img.resize((a.size, a.size), Image.BILINEAR))).unsqueeze(0)
        prob = predict(model, x, device)
        prob = F.interpolate(prob, size=img.size[::-1], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        alpha = prob if a.soft else (prob >= 0.5).astype(np.float32)
        rgba = np.dstack([np.asarray(img), (alpha * 255 + 0.5).astype(np.uint8)])
        name = os.path.splitext(os.path.basename(path))[0] + ".png"
        Image.fromarray(rgba, "RGBA").save(os.path.join(a.out, name))
        print(name, flush=True)


if __name__ == "__main__":
    main()
