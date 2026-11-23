# data.py - reading the prepared P3M-10k arrays, the train-time augmentation (run on the GPU, every random choice
# drawn from the seed, the epoch and the image index, so that a resumed run sees exactly the same images), the loss
# and the metrics.
import os, json, math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # ImageNet statistics, for every model
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# train-time augmentation (thesis, section 3.4), where each transform is applied to half of the images
AUG = {"p": 0.5, "rotate_deg": 20.0, "crop_area": (0.6, 1.0), "crop_ratio": (3 / 4, 4 / 3),
       "brightness": (0.7, 1.3), "noise_std": 0.05}


def manifest(data_dir):
    with open(os.path.join(data_dir, "manifest.json")) as f:
        return json.load(f)


class P3M(Dataset):
    """images of one set (train, p500p or p500np), read from the memmaps; returns uint8 tensors and the index"""
    def __init__(self, data_dir, name, indices=None):
        self.dir, self.name = data_dir, name
        n = manifest(data_dir)["sets"][name]["count"]
        self.indices = list(range(n)) if indices is None else list(indices)
        self.images = self.alpha = None                       # opened in each worker, on first use

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        if self.images is None:
            self.images = np.load(os.path.join(self.dir, f"{self.name}_images.npy"), mmap_mode="r")
            self.alpha = np.load(os.path.join(self.dir, f"{self.name}_alpha.npy"), mmap_mode="r")
        i = self.indices[k]
        return torch.from_numpy(np.array(self.images[i])), torch.from_numpy(np.array(self.alpha[i])), i


def sample_seed(seed, epoch, index):
    return int(np.random.SeedSequence([seed, epoch, index]).generate_state(1)[0])


def to_float(img, alpha, device):
    """uint8 batches (B,H,W,3) and (B,H,W) -> float images (B,3,H,W) in [0, 1] and alpha (B,1,H,W) in [0, 1]"""
    img = img.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    alpha = alpha.to(device, non_blocking=True).unsqueeze(1).float().div_(255)
    return img, alpha


def augment(img, alpha, seeds):
    """flip, rotation and crop (one affine resampling), then brightness and Gaussian noise, all on the batch's device;
    the mask follows every geometric transform of its image"""
    B, _, H, W = img.shape
    thetas, gains, noise = [], [], []
    for s in seeds:
        g = torch.Generator().manual_seed(s)
        u = lambda lo=0.0, hi=1.0: lo + (hi - lo) * torch.rand(1, generator=g).item()
        flip = -1.0 if u() < AUG["p"] else 1.0
        ang = math.radians(u(-AUG["rotate_deg"], AUG["rotate_deg"])) if u() < AUG["p"] else 0.0
        if u() < AUG["p"]:
            area, ratio = u(*AUG["crop_area"]), math.exp(u(*map(math.log, AUG["crop_ratio"])))
            w, h = min(1.0, math.sqrt(area * ratio)), min(1.0, math.sqrt(area / ratio))
            cx, cy = u(-(1 - w), 1 - w), u(-(1 - h), 1 - h)
        else:
            w = h = 1.0
            cx = cy = 0.0
        c, s_ = math.cos(ang), math.sin(ang)
        thetas.append([[w * c * flip, -h * s_, cx], [w * s_ * flip, h * c, cy]])
        gains.append(u(*AUG["brightness"]) if u() < AUG["p"] else 1.0)
        std = u(0.0, AUG["noise_std"]) if u() < AUG["p"] else 0.0
        noise.append(torch.randn(3, H, W, generator=g) * std)
    theta = torch.tensor(thetas, dtype=img.dtype, device=img.device)
    grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)
    img = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    alpha = F.grid_sample(alpha, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    img = img * torch.tensor(gains, dtype=img.dtype, device=img.device).view(B, 1, 1, 1)
    img = (img + torch.stack(noise).to(img.device, img.dtype)).clamp_(0, 1)
    return img, alpha


def normalize(img):
    return (img - MEAN.to(img.device, img.dtype)) / STD.to(img.device, img.dtype)


def target(alpha):
    """the binary mask, which is foreground where the alpha matte is at least 0.5"""
    return (alpha >= 0.5).float()


def dice_loss(logits, t, smooth=1.0):
    p = torch.sigmoid(logits).flatten(1)
    t = t.flatten(1)
    return (1 - (2 * (p * t).sum(1) + smooth) / (p.sum(1) + t.sum(1) + smooth)).mean()


def loss_fn(outputs, t):
    """binary cross-entropy + Dice on every output, summed over the outputs and computed in float32 (thesis, section 2.3.1)"""
    return sum(F.binary_cross_entropy_with_logits(o.float(), t) + dice_loss(o.float(), t) for o in outputs)


METRICS = ("iou", "precision", "recall", "dice", "mae")


def image_metrics(prob, t):
    """per-image IoU, precision, recall and Dice of the mask prob >= 0.5, and the mean absolute error of the
    probability map; (B,1,H,W) tensors -> (B, 5). An empty prediction and an empty mask count as a perfect match."""
    pred = prob >= 0.5
    gt = t >= 0.5
    tp = (pred & gt).flatten(1).sum(1).double()
    fp = (pred & ~gt).flatten(1).sum(1).double()
    fn = (~pred & gt).flatten(1).sum(1).double()
    ratio = lambda num, den: torch.where(den > 0, num / den.clamp(min=1), torch.ones_like(num))
    iou = ratio(tp, tp + fp + fn)
    prec = torch.where(tp + fp > 0, tp / (tp + fp).clamp(min=1), (fn == 0).double())
    rec = torch.where(tp + fn > 0, tp / (tp + fn).clamp(min=1), (fp == 0).double())
    dice = ratio(2 * tp, 2 * tp + fp + fn)
    mae = (prob.double() - gt.double()).abs().flatten(1).mean(1)
    return torch.stack([iou, prec, rec, dice, mae], 1)
