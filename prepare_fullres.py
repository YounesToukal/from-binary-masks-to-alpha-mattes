# prepare_fullres.py - the high-resolution data of the study, with every P3M-10k image and alpha matte packed as
# encoded bytes in one file per set, the training images capped at MAX_SIDE pixels on their longer side and the test
# images kept untouched with their trimaps, together with the ImageNet weights of ConvNeXt-Tiny and EfficientNet-B0.
# The split is the one of prepare_data.py, so the same 500 training images are held out.
import os, io, json, time, argparse, zipfile
from multiprocessing import Pool
import numpy as np
from PIL import Image

from prepare_data import SETS, download, pairs, sha256

TRIMAPS = {"p500p": "P3M-500-P/trimap/", "p500np": "P3M-500-NP/trimap/"}
MAX_SIDE = 1536
_zip = None


def _encode(job):
    """a training image is resized so that its longer side is at most MAX_SIDE and stored as JPEG 95 and PNG, while a
    test image keeps its original bytes and comes with its trimap"""
    global _zip
    zpath, img_name, msk_name, tri_name, cap = job
    if _zip is None:
        _zip = zipfile.ZipFile(zpath)
    img_b, msk_b = _zip.read(img_name), _zip.read(msk_name)
    img = Image.open(io.BytesIO(img_b))
    w, h = img.size
    tri_b = _zip.read(tri_name) if tri_name else b""
    if cap and max(w, h) > cap:
        s = cap / max(w, h)
        size = (max(1, round(w * s)), max(1, round(h * s)))
        out_i, out_m = io.BytesIO(), io.BytesIO()
        img.convert("RGB").resize(size, Image.LANCZOS).save(out_i, "JPEG", quality=95)
        Image.open(io.BytesIO(msk_b)).convert("L").resize(size, Image.BOX).save(out_m, "PNG", compress_level=3)
        img_b, msk_b, (w, h) = out_i.getvalue(), out_m.getvalue(), size
    return img_b, msk_b, tri_b, (w, h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="/tmp/P3M-10k.zip")
    ap.add_argument("--out", default="/kaggle/working/p3m_full")
    ap.add_argument("--max-side", type=int, default=MAX_SIDE)
    ap.add_argument("--val-count", type=int, default=500)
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
    manifest = {"source": "P3M-10k (https://github.com/JizhiziLi/P3M), full resolution", "zip_sha256": sha256(a.zip),
                "max_side_train": a.max_side, "sets": {}}
    for name, (img_dir, msk_dir, expected) in SETS.items():
        jobs = pairs(names, img_dir, msk_dir)
        if a.check_counts:
            assert len(jobs) == expected, f"{name}: {len(jobs)} images, expected {expected}"
        tri = {}
        if name in TRIMAPS:
            stem = lambda n: os.path.splitext(os.path.basename(n))[0]
            tri = {stem(n): n for n in names if TRIMAPS[name] in n and not os.path.basename(n).startswith(".")}
            missing = [j for j, _ in jobs if stem(j) not in tri]
            assert not missing, f"{name}: {len(missing)} images without a trimap"
        index, sizes = np.zeros((len(jobs), 6), np.int64), []
        with open(os.path.join(a.out, f"{name}.bin"), "wb") as blob, Pool(a.workers) as pool:
            work = [(a.zip, j, m, tri.get(os.path.splitext(os.path.basename(j))[0], ""), a.max_side if name == "train" else 0)
                    for j, m in jobs]
            for i, (ib, mb, tb, wh) in enumerate(pool.imap(_encode, work, chunksize=4)):
                for k, b in enumerate((ib, mb, tb)):
                    index[i, 2 * k: 2 * k + 2] = blob.tell(), len(b)
                    blob.write(b)
                sizes.append(wh)
                if (i + 1) % 1000 == 0:
                    print(f"{name}: {i + 1}/{len(jobs)}", flush=True)
        np.save(os.path.join(a.out, f"{name}_index.npy"), index)
        manifest["sets"][name] = {"count": len(jobs), "names": [os.path.basename(j) for j, _ in jobs], "sizes": sizes,
                                  "trimaps": name in TRIMAPS}
        print(f"{name}: {len(jobs)} images, {os.path.getsize(os.path.join(a.out, f'{name}.bin')) / 2**30:.2f} GB", flush=True)

    n = manifest["sets"]["train"]["count"]
    val = sorted(np.random.default_rng(a.val_seed).choice(n, a.val_count, replace=False).tolist())
    held = set(val)
    manifest["split"] = {"val": val, "fit": [i for i in range(n) if i not in held], "seed": a.val_seed}

    if a.encoder:
        import torch, torchvision
        from torchvision.models import convnext_tiny, efficientnet_b0
        manifest["encoders"] = {}
        for file, build, weights in (("convnext_tiny_imagenet.pth", convnext_tiny, "IMAGENET1K_V1"),
                                     ("efficientnet_b0_imagenet.pth", efficientnet_b0, "IMAGENET1K_V1")):
            path = os.path.join(a.out, file)
            torch.save(build(weights=weights).features.state_dict(), path)
            manifest["encoders"][file] = {"sha256": sha256(path), "weights": f"torchvision {build.__name__} {weights}",
                                          "torchvision": torchvision.__version__}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
