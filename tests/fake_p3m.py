# fake_p3m.py - a small zip with the folder structure of P3M-10k, holding random images with an elliptical foreground
import io, zipfile, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def make(path, n_train=48, n_test=6, seed=0):
    rng = np.random.default_rng(seed)
    folders = [("P3M-10k/train/blurred_image", "P3M-10k/train/mask", n_train, "t"),
               ("P3M-10k/validation/P3M-500-P/blurred_image", "P3M-10k/validation/P3M-500-P/mask", n_test, "p"),
               ("P3M-10k/validation/P3M-500-NP/original_image", "P3M-10k/validation/P3M-500-NP/mask", n_test, "np")]
    with zipfile.ZipFile(path, "w") as z:
        for img_dir, msk_dir, n, prefix in folders:
            for i in range(n):
                w, h = int(rng.integers(120, 260)), int(rng.integers(120, 260))
                mask = Image.new("L", (w, h), 0)
                x0, y0 = rng.integers(0, w // 3), rng.integers(0, h // 3)
                ImageDraw.Draw(mask).ellipse([x0, y0, x0 + w // 2, y0 + h // 2], fill=255)
                mask = mask.filter(ImageFilter.GaussianBlur(2))          # soft edges, like hair in an alpha matte
                m = np.asarray(mask)[..., None] / 255.0
                img = (rng.uniform(0, 80, (h, w, 3)) * (1 - m) + rng.uniform(150, 255, (h, w, 3)) * m).astype(np.uint8)
                a = np.asarray(mask)
                tri = Image.fromarray(np.where(a == 255, 255, np.where(a == 0, 0, 128)).astype(np.uint8))
                items = [(img_dir, Image.fromarray(img), "JPEG"), (msk_dir, mask, "PNG")]
                if prefix != "t":
                    items.append((msk_dir.replace("/mask", "/trimap"), tri, "PNG"))
                for folder, im, ext in items:
                    b = io.BytesIO()
                    im.save(b, ext)
                    z.writestr(f"{folder}/{prefix}{i:04d}.{'jpg' if ext == 'JPEG' else 'png'}", b.getvalue())
        z.writestr("__MACOSX/P3M-10k/train/blurred_image/._t0000.jpg", b"junk")


if __name__ == "__main__":
    make(sys.argv[1])
