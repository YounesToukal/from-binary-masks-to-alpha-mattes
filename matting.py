# matting.py - the matting models, which predict a soft alpha matte instead of a binary mask. M1 splits the S2 network
# into a glance head, which finds where the person is by classifying every pixel as background, transition or
# foreground, and a focus head, which predicts how much of each pixel of the transition band belongs to the person, as
# in GFM and P3M-Net. M2 adds a refiner that re-predicts the alpha at the original resolution, only on the patches
# around the edges, as in Background Matting V2.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from data_full import PATCH
from models import ConvNeXtEncoder, Decoder, ResBlock, cbr


class Refiner(nn.Module):
    """a full-resolution patch of the image, with the glance network's outputs and features resampled onto it ->
    a correction of the coarse alpha (added to its logit)"""
    def __init__(self, ctx_c, width=32):
        super().__init__()
        self.body = nn.Sequential(cbr(3 + ctx_c, width), cbr(width, width), ResBlock(width), ResBlock(width),
                                  nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, patch, ctx):
        coarse = ctx[:, :1].clamp(1e-4, 1 - 1e-4)
        return torch.sigmoid(torch.logit(coarse) + self.body(torch.cat([patch, ctx], 1)).float())


class MattingNet(nn.Module):
    def __init__(self, refiner=False):
        super().__init__()
        self.encoder = ConvNeXtEncoder()
        self.decoder = Decoder(ConvNeXtEncoder.CHANNELS, ppm=True, attention=True, reference=True)
        c = Decoder.TOP_C
        self.glance = nn.Conv2d(c, 3, 1)
        self.glance_side = nn.ModuleList(nn.Conv2d(d, 3, 1) for d in Decoder.DEC_C)
        self.focus = nn.Sequential(cbr(c, c), nn.Conv2d(c, 1, 1))
        self.ctx_c = 1 + 3 + c                           # coarse alpha, glance probabilities, level-1 features
        self.refiner = Refiner(self.ctx_c) if refiner else None

    def load_encoder(self, state_dict):
        self.encoder.body.load_state_dict(state_dict, strict=True)

    def forward(self, x, patches=None, boxes=None):
        """x is the normalised (B,3,H,W) image, patches the normalised (B,K,3,P,P) full-resolution patches, and boxes their
        (B,K,4) positions in [0, 1]"""
        d1, ds = self.decoder(x, self.encoder(x))
        g = self.glance(d1)
        sides = [F.interpolate(s(d), size=x.shape[2:], mode="bilinear", align_corners=False)
                 for s, d in zip(self.glance_side, ds)]
        prob = torch.softmax(g.float(), 1)
        focus = torch.sigmoid(self.focus(d1).float())
        alpha = prob[:, 2:3] + prob[:, 1:2] * focus                 # fusion, foreground + transition x focus
        out = {"glance": [g] + sides, "focus": focus, "alpha": alpha, "prob": prob, "feat": d1}
        if self.refiner is not None and patches is not None:
            B, K = boxes.shape[:2]
            H, W = x.shape[2:]
            scale = torch.tensor([W, H, W, H], dtype=torch.float32, device=x.device)
            idx = torch.arange(B, device=x.device, dtype=torch.float32).repeat_interleave(K)[:, None]
            rois = torch.cat([idx, boxes.reshape(-1, 4).float() * scale], 1)
            ctx = roi_align(self.context(out), rois, output_size=patches.shape[-1], aligned=True)
            out["patch_alpha"] = self.refiner(patches.reshape(-1, *patches.shape[2:]), ctx)
        return out

    def context(self, out):
        return torch.cat([out["alpha"], out["prob"], out["feat"].float()], 1)

    @torch.no_grad()
    def matte(self, x, full, tile=PATCH, stride=64, batch=64, band=(0.01, 0.99), refine="all"):
        """the alpha matte at the resolution of `full` (1,3,H,W normalised): the fused matte upsampled and, with the
        refiner, every tile that touches the transition band re-predicted at full resolution, with overlapping tiles
        blended by a Hann window. The refined tiles are kept whole with refine="all", only on the pixels of the
        transition band with refine="edges", and not at all with refine="off"."""
        out = self(x)
        H, W = full.shape[2:]
        up = F.interpolate(out["alpha"], size=(H, W), mode="bilinear", align_corners=False)
        if self.refiner is None or refine == "off":
            return up[0, 0]
        edge = F.interpolate(out["prob"][:, 1:2], size=(H, W), mode="bilinear", align_corners=False)
        unsure = ((edge > 0.5) | ((up > band[0]) & (up < band[1])))[0, 0]
        if not unsure.any():
            return up[0, 0]
        pad_h, pad_w = max(0, tile - H), max(0, tile - W)
        if pad_h or pad_w:                                         # images smaller than one tile
            full, unsure = F.pad(full, (0, pad_w, 0, pad_h)), F.pad(unsure, (0, pad_w, 0, pad_h))
        Hp, Wp = full.shape[2:]
        starts = lambda n: sorted(set(list(range(0, n - tile + 1, stride)) + [n - tile]))
        boxes = [(x0, y0) for y0 in starts(Hp) for x0 in starts(Wp) if unsure[y0:y0 + tile, x0:x0 + tile].any()]
        win = torch.hann_window(tile + 2, periodic=False, device=full.device)[1:-1]
        win = (win[:, None] * win[None]).clamp(min=1e-3)
        acc = torch.zeros(Hp, Wp, device=full.device)
        wsum = torch.zeros(Hp, Wp, device=full.device)
        ctx_map = self.context(out)
        h, w = x.shape[2:]
        for i in range(0, len(boxes), batch):
            chunk = boxes[i:i + batch]
            rois = torch.tensor([[0, x0 * w / W, y0 * h / H, (x0 + tile) * w / W, (y0 + tile) * h / H] for x0, y0 in chunk],
                                dtype=torch.float32, device=full.device)
            ctx = roi_align(ctx_map, rois, output_size=tile, aligned=True)
            patches = torch.stack([full[0, :, y0:y0 + tile, x0:x0 + tile] for x0, y0 in chunk])
            ref = self.refiner(patches, ctx)[:, 0]
            for (x0, y0), r in zip(chunk, ref):
                acc[y0:y0 + tile, x0:x0 + tile] += r * win
                wsum[y0:y0 + tile, x0:x0 + tile] += win
        acc, wsum, unsure = acc[:H, :W], wsum[:H, :W], unsure[:H, :W]
        keep = (wsum > 0) & unsure if refine == "edges" else wsum > 0
        return torch.where(keep, acc / wsum.clamp(min=1e-6), up[0, 0])


MATTING = {"m1": lambda: MattingNet(refiner=False), "m2": lambda: MattingNet(refiner=True)}
