# prepare_data.py - turns the P3M-10k zip into fixed-size uint8 arrays that the training and evaluation scripts read
# directly from disk (numpy memmap), together with the ImageNet weights of the EfficientNet-B0 encoder. On Kaggle it
# runs in a CPU notebook with Internet on, and its output becomes a private dataset, so the GPU notebook needs no Internet.
import os, io, json, time, hashlib, argparse, zipfile, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image

DRIVE_ID = "1LqUU7BZeiq8I3i5KxApdOJ2haXm-cEv1"     # P3M-10k.zip, link of the official repository (JizhiziLi/P3M)
SETS = {  # name -> (folder of the images, folder of the alpha mattes, expected count)
    "train":  ("train/blurred_image/",       "train/mask/",       9421),
    "p500p":  ("P3M-500-P/blurred_image/",   "P3M-500-P/mask/",   500),
    "p500np": ("P3M-500-NP/original_image/", "P3M-500-NP/mask/",  500),
}
IMAGE_EXT, MASK_EXT = (".jpg", ".jpeg", ".png"), (".png", ".jpg")


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while (b := f.read(chunk)):
            h.update(b)
    return h.hexdigest()


def download(path):
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
    gdown.download(id=DRIVE_ID, output=path, quiet=False)
    assert os.path.exists(path) and os.path.getsize(path) > 1 << 30, \
        "the download failed or is incomplete (Google Drive sometimes limits downloads: try again later)"


def pairs(names, img_dir, msk_dir):
    """(image member, mask member) pairs of one set, matched by file name without extension"""
    stem = lambda n: os.path.splitext(os.path.basename(n))[0]
    names = [n for n in names if "__MACOSX" not in n and not os.path.basename(n).startswith(".")]
    imgs = {stem(n): n for n in names if img_dir in n and n.lower().endswith(IMAGE_EXT)}
    msks = {stem(n): n for n in names if msk_dir in n and n.lower().endswith(MASK_EXT)}
    assert set(imgs) == set(msks), f"{img_dir}: {len(set(imgs) ^ set(msks))} images without a mask or masks without an image"
    return [(imgs[k], msks[k]) for k in sorted(imgs)]


_zip = None


def _load(job):
    """one image and its alpha matte, resized to size x size"""
    global _zip
    zpath, img_name, msk_name, size = job
    if _zip is None:
        _zip = zipfile.ZipFile(zpath)
    img = Image.open(io.BytesIO(_zip.read(img_name))).convert("RGB")
    msk = Image.open(io.BytesIO(_zip.read(msk_name))).convert("L")
    assert img.size == msk.size, f"{img_name}: image {img.size} and mask {msk.size} differ"
    return (np.asarray(img.resize((size, size), Image.BILINEAR), np.uint8),
            np.asarray(msk.resize((size, size), Image.BILINEAR), np.uint8), img.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="/tmp/P3M-10k.zip")       # downloaded there if it does not exist
    ap.add_argument("--out", default="/kaggle/working/p3m")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--val-count", type=int, default=500)      # training images held out to choose the best epoch
    ap.add_argument("--val-seed", type=int, default=2024)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--check-counts", type=int, default=1)     # 0 only for tests on a small fake zip
    ap.add_argument("--encoder", type=int, default=1)          # 0 only for tests without Internet
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if not os.path.exists(a.zip):
        download(a.zip)
    names = zipfile.ZipFile(a.zip).namelist()
    manifest = {"source": "P3M-10k (https://github.com/JizhiziLi/P3M)", "zip_sha256": sha256(a.zip),
                "size": a.size, "resize": "PIL bilinear, aspect ratio not kept", "sets": {}}

    for name, (img_dir, msk_dir, expected) in SETS.items():
        jobs = pairs(names, img_dir, msk_dir)
        if a.check_counts:
            assert len(jobs) == expected, f"{name}: {len(jobs)} images, expected {expected}"
        imgs = np.lib.format.open_memmap(os.path.join(a.out, f"{name}_images.npy"), "w+", np.uint8,
                                         (len(jobs), a.size, a.size, 3))
        alpha = np.lib.format.open_memmap(os.path.join(a.out, f"{name}_alpha.npy"), "w+", np.uint8,
                                          (len(jobs), a.size, a.size))
        sizes = []
        with Pool(a.workers) as pool:
            for i, (im, al, wh) in enumerate(pool.imap(_load, [(a.zip, j, m, a.size) for j, m in jobs], chunksize=8)):
                imgs[i], alpha[i] = im, al
                sizes.append(wh)
                if (i + 1) % 1000 == 0:
                    print(f"{name}: {i + 1}/{len(jobs)}", flush=True)
        imgs.flush(); alpha.flush()
        del imgs, alpha
        manifest["sets"][name] = {"count": len(jobs), "names": [os.path.basename(j) for j, _ in jobs],
                                  "original_sizes": sizes}
        print(f"{name}: {len(jobs)} images", flush=True)

    # validation images, drawn once from the training set with a seed of their own, so the test sets stay untouched
    n = manifest["sets"]["train"]["count"]
    val = sorted(np.random.default_rng(a.val_seed).choice(n, a.val_count, replace=False).tolist())
    held = set(val)
    manifest["split"] = {"val": val, "fit": [i for i in range(n) if i not in held], "seed": a.val_seed}

    if a.encoder:
        import torch, torchvision
        from torchvision.models import efficientnet_b0
        path = os.path.join(a.out, "efficientnet_b0_imagenet.pth")
        torch.save(efficientnet_b0(weights="IMAGENET1K_V1").features.state_dict(), path)
        manifest["encoder"] = {"file": os.path.basename(path), "sha256": sha256(path),
                               "weights": "torchvision EfficientNet_B0_Weights.IMAGENET1K_V1",
                               "torchvision": torchvision.__version__}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    print(f"done in {(time.time() - t0) / 60:.1f} min, " +
          ", ".join(f"{k} {v['count']}" for k, v in manifest["sets"].items()) +
          f" | fit {len(manifest['split']['fit'])}, val {len(val)}", flush=True)


if __name__ == "__main__":
    main()
