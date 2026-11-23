# data_full.py - the high-resolution data of the matting models, where each training sample is the whole image resized
# for the glance network together with K patches cut at the original resolution around the edges of the person, on
# which the refiner learns. Every random choice comes from the seed, the epoch and the image index.
import io, os, json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

GLANCE = 512          # size of the whole image seen by the glance network
PATCH = 96            # side of a full-resolution patch
PATCHES = 8           # patches per training image
AUG_M = {"p": 0.5, "brightness": (0.7, 1.3)}


def manifest(data_dir):
    with open(os.path.join(data_dir, "manifest.json")) as f:
        return json.load(f)


class Packed:
    """images, alpha mattes and trimaps of one set, read from its packed file"""
    def __init__(self, data_dir, name):
        self.path = os.path.join(data_dir, f"{name}.bin")
        self.index = np.load(os.path.join(data_dir, f"{name}_index.npy"))
        self.f = None

    def _read(self, i, k):
        if self.f is None:
            self.f = open(self.path, "rb")
        off, n = self.index[i, 2 * k: 2 * k + 2]
        self.f.seek(int(off))
        return self.f.read(int(n))

    def image(self, i):
        return np.array(Image.open(io.BytesIO(self._read(i, 0))).convert("RGB"))

    def alpha(self, i):
        return np.array(Image.open(io.BytesIO(self._read(i, 1))).convert("L"))

    def trimap(self, i):
        b = self._read(i, 2)
        return np.array(Image.open(io.BytesIO(b)).convert("L")) if b else None

    def __len__(self):
        return len(self.index)


def resize(a, size, resample=Image.BILINEAR):
    return np.array(Image.fromarray(a).resize((size, size), resample))


def patch_boxes(alpha, rng, k=PATCHES, p=PATCH):
    """k boxes (x0, y0, x1, y1) of p x p pixels, centred on random edge pixels (0 < alpha < 255); anywhere if none"""
    h, w = alpha.shape
    ys, xs = np.nonzero((alpha > 0) & (alpha < 255))
    if len(ys) == 0:
        ys, xs = rng.integers(0, h, k), rng.integers(0, w, k)
    else:
        pick = rng.integers(0, len(ys), k)
        ys, xs = ys[pick], xs[pick]
    x0 = np.clip(xs - p // 2, 0, max(0, w - p))
    y0 = np.clip(ys - p // 2, 0, max(0, h - p))
    return np.stack([x0, y0, x0 + p, y0 + p], 1)


class MattingTrain(Dataset):
    """returns the glance image and alpha (GLANCE x GLANCE), PATCHES full-resolution patches of the image and alpha,
    their boxes in [0, 1] coordinates of the whole image, the brightness gain, and the image index"""
    def __init__(self, data_dir, indices, seed, name="train", augment=True, glance=GLANCE):
        self.data, self.indices, self.seed, self.epoch = Packed(data_dir, name), list(indices), seed, 0
        self.augment, self.glance = augment, glance

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = self.indices[k]
        rng = np.random.default_rng([self.seed, self.epoch, i])
        img, alpha = self.data.image(i), self.data.alpha(i)
        if self.augment and rng.random() < AUG_M["p"]:
            img, alpha = img[:, ::-1].copy(), alpha[:, ::-1].copy()
        gain = rng.uniform(*AUG_M["brightness"]) if self.augment and rng.random() < AUG_M["p"] else 1.0
        h, w = alpha.shape
        if min(h, w) < PATCH:                                   # a very small image is padded to one patch
            ph, pw = max(0, PATCH - h), max(0, PATCH - w)
            img, alpha = np.pad(img, ((0, ph), (0, pw), (0, 0))), np.pad(alpha, ((0, ph), (0, pw)))
            h, w = alpha.shape
        boxes = patch_boxes(alpha, rng)
        p_img = np.stack([img[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes])
        p_alpha = np.stack([alpha[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes])
        norm = boxes / np.array([w, h, w, h], np.float32)
        return (torch.from_numpy(resize(img, self.glance)), torch.from_numpy(resize(alpha, self.glance)), torch.from_numpy(p_img),
                torch.from_numpy(p_alpha), torch.from_numpy(norm.astype(np.float32)), torch.tensor(gain), i)


def to_float(img, device):
    """uint8 (..., H, W, 3) -> float (..., 3, H, W) in [0, 1]"""
    return img.to(device, non_blocking=True).movedim(-1, -3).float().div_(255)


# ---------- the matting losses ----------
def trimap_target(alpha, k=11):
    """the trimap target (0 background, 1 transition, 2 foreground), obtained by eroding the foreground and dilating the
    non-background by k pixels"""
    fg_or_edge = (alpha > 0).float()
    fg = (alpha >= 1).float()
    dil = F.max_pool2d(fg_or_edge, k, 1, k // 2)
    ero = 1 - F.max_pool2d(1 - fg, k, 1, k // 2)
    t = torch.ones_like(alpha, dtype=torch.long)
    t[dil == 0] = 0
    t[ero == 1] = 2
    return t[:, 0]


def gauss_kernel(device, size=5, sigma=1.0):
    ax = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    k = torch.outer(g, g)
    return (k / k.sum()).view(1, 1, size, size)


def laplacian_loss(pred, gt, levels=5):
    """L1 between the Laplacian pyramids of the two mattes (Hou and Liu, 2019), as in P3M-Net's training"""
    k = gauss_kernel(pred.device)
    loss, a, b = 0.0, pred, gt
    for _ in range(levels):
        ga = F.conv2d(F.pad(a, (2, 2, 2, 2), mode="replicate"), k)
        gb = F.conv2d(F.pad(b, (2, 2, 2, 2), mode="replicate"), k)
        loss = loss + (a - ga - (b - gb)).abs().mean()
        if min(ga.shape[2:]) < 4:
            break
        a, b = F.avg_pool2d(ga, 2), F.avg_pool2d(gb, 2)
    return loss


def matting_loss(out, alpha, patch_alpha=None):
    """the matting loss, which adds cross-entropy on the trimap for the glance head and its deep supervision outputs, L1
    in the transition band for the focus head, L1 and Laplacian losses on the whole fused matte, and, for M2, the same
    two losses on the full-resolution patches of the refiner"""
    t = trimap_target(alpha)
    glance = sum(F.cross_entropy(g.float(), t) for g in out["glance"])
    band = (t == 1).float().unsqueeze(1)
    focus = ((out["focus"].float() - alpha).abs() * band).sum() / band.sum().clamp(min=1)
    fused = out["alpha"].float()
    total = glance + focus + (fused - alpha).abs().mean() + laplacian_loss(fused, alpha)
    if patch_alpha is not None and "patch_alpha" in out:
        pa = out["patch_alpha"].float()
        total = total + (pa - patch_alpha).abs().mean() + laplacian_loss(pa, patch_alpha, levels=3)
    return total
