# models.py - the segmentation models, namely the EfficientNet U-Net of the thesis (EfficientNet-B0 encoder, residual
# U-Net decoder, deep supervision), the two baselines it is compared with, U-Net and U^2-Net, and the stronger networks
# S1 and S2. Every model returns a list of logits at the input size with the final output first, so that the loss can
# be applied to all of them while prediction uses only the first one.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_tiny, efficientnet_b0

from u2net import U2NET


def cbr(in_c, out_c):
    """3x3 convolution, batch normalisation, ReLU"""
    return nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    """two Conv-BN-ReLU sequences, their output added to the input (thesis, Figure 2.2)"""
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(cbr(c, c), cbr(c, c))

    def forward(self, x):
        return x + self.body(x)


class DecoderBlock(nn.Module):
    """a decoder level (2 to 5), which concatenates the upsampled deeper features with the encoder's, then applies one
    Conv-BN-ReLU and two residual blocks"""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.body = nn.Sequential(cbr(in_c, out_c), ResBlock(out_c), ResBlock(out_c))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
        return self.body(torch.cat([x, skip], 1))


class EffUNet(nn.Module):
    """The EfficientNet U-Net (thesis, Figure 2.5). It has six levels. Level 1 is the input resolution, and levels 2 to 6
    are the EfficientNet-B0 features at 1/2, 1/4, 1/8, 1/16 and 1/32 of it. The decoder goes from level 6 back to level 1 with nearest-neighbour
    upsampling; levels 2 to 5 each give a deep-supervision output (1x1 convolution, upsampled to the input size)."""
    SKIPS = (1, 2, 3, 5, 7)          # efficientnet_b0().features blocks whose outputs are levels 2 to 6
    ENC_C = (16, 24, 40, 112, 320)   # their channels
    DEC_C = (32, 64, 128, 256)       # decoder channels of levels 2 to 5
    TOP_C = 16                       # level 1

    def __init__(self):
        super().__init__()
        self.encoder = efficientnet_b0(weights=None).features[:8]
        c2, c3, c4, c5, c6 = self.ENC_C
        d2, d3, d4, d5 = self.DEC_C
        self.dec5 = DecoderBlock(c6 + c5, d5)
        self.dec4 = DecoderBlock(d5 + c4, d4)
        self.dec3 = DecoderBlock(d4 + c3, d3)
        self.dec2 = DecoderBlock(d3 + c2, d2)
        self.top = nn.Sequential(cbr(3, self.TOP_C), cbr(self.TOP_C, self.TOP_C))
        self.dec1 = DecoderBlock(d2 + self.TOP_C, self.TOP_C)
        self.out = nn.Conv2d(self.TOP_C, 1, 1)
        self.side = nn.ModuleList(nn.Conv2d(c, 1, 1) for c in (d2, d3, d4, d5))

    def load_encoder(self, state_dict):
        """ImageNet weights of torchvision's efficientnet_b0().features (blocks 0 to 7 are used)"""
        own = self.encoder.state_dict()
        self.encoder.load_state_dict({k: v for k, v in state_dict.items() if k in own}, strict=True)

    def forward(self, x):
        size, feats, h = x.shape[2:], [], x
        for i, block in enumerate(self.encoder):
            h = block(h)
            if i in self.SKIPS:
                feats.append(h)
        e2, e3, e4, e5, e6 = feats
        d5 = self.dec5(e6, e5)
        d4 = self.dec4(d5, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, self.top(x))
        sides = [F.interpolate(s(d), size=size, mode="bilinear", align_corners=False)
                 for s, d in zip(self.side, (d2, d3, d4, d5))]
        return [self.out(d1)] + sides


class UNet(nn.Module):
    """U-Net (Ronneberger et al., 2015) with batch normalisation and same-size convolutions"""
    def __init__(self, base=64):
        super().__init__()
        c = [base * 2 ** i for i in range(5)]
        self.down = nn.ModuleList([nn.Sequential(cbr(3, c[0]), cbr(c[0], c[0]))] +
                                  [nn.Sequential(cbr(c[i - 1], c[i]), cbr(c[i], c[i])) for i in range(1, 5)])
        self.up = nn.ModuleList(nn.ConvTranspose2d(c[i], c[i - 1], 2, stride=2) for i in range(4, 0, -1))
        self.dec = nn.ModuleList(nn.Sequential(cbr(2 * c[i - 1], c[i - 1]), cbr(c[i - 1], c[i - 1]))
                                 for i in range(4, 0, -1))
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            s = skips.pop()
            x = up(x)
            if x.shape[2:] != s.shape[2:]:
                x = F.interpolate(x, size=s.shape[2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, s], 1))
        return [self.out(x)]


class U2Net(nn.Module):
    """U^2-Net (Qin et al., 2020), returning the fused output first, then its six side outputs"""
    def __init__(self):
        super().__init__()
        self.net = U2NET(3, 1)

    def forward(self, x):
        return list(self.net(x))


# ---------------------------------------------------------------------------------------------------------------
#  Stronger segmentation networks. S1 replaces the encoder with ConvNeXt-Tiny and keeps the thesis decoder, while S2
#  also upgrades the decoder.
# ---------------------------------------------------------------------------------------------------------------
class PPM(nn.Module):
    """pyramid pooling (Zhao et al., 2017), which adds to the deepest features their averages over 1x1, 2x2, 3x3 and 6x6
    cells"""
    def __init__(self, in_c, out_c, bins=(1, 2, 3, 6)):
        super().__init__()
        self.bins = bins
        self.reduce = nn.ModuleList(nn.Sequential(nn.Conv2d(in_c, in_c // 4, 1, bias=False), nn.BatchNorm2d(in_c // 4),
                                                  nn.ReLU(inplace=True)) for _ in bins)
        self.out = cbr(in_c + len(bins) * (in_c // 4), out_c)

    def forward(self, x):
        size = x.shape[2:]
        pooled = [F.interpolate(r(F.adaptive_avg_pool2d(x, b)), size=size, mode="bilinear", align_corners=False)
                  for b, r in zip(self.bins, self.reduce)]
        return self.out(torch.cat([x] + pooled, 1))


class AttentionGate(nn.Module):
    """attention gate (Oktay et al., 2018), in which the decoder's deeper features decide, pixel by pixel, how much of an
    encoder skip connection passes"""
    def __init__(self, skip_c, gate_c, mid_c):
        super().__init__()
        self.x = nn.Conv2d(skip_c, mid_c, 1, bias=False)
        self.g = nn.Conv2d(gate_c, mid_c, 1, bias=True)
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(mid_c, 1, 1), nn.Sigmoid())

    def forward(self, skip, gate):
        return skip * self.psi(self.x(skip) + self.g(gate))


class ImageReference(nn.Module):
    """the input image at the resolution of a decoder level, rearranged without loss by pixel unshuffle, so that every
    s x s block of pixels becomes 3 s^2 channels, and projected to a few channels. Following the inward reference of
    BiRefNet (Zheng et al., 2024), it gives every decoder level the original pixels instead of a blurred, downsampled
    image"""
    def __init__(self, scale, out_c=32):
        super().__init__()
        self.scale = scale
        self.proj = nn.Sequential(nn.Conv2d(3 * scale * scale, out_c, 1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))

    def forward(self, image, size):
        x = F.interpolate(image, size=(size[0] * self.scale, size[1] * self.scale), mode="bilinear", align_corners=False) \
            if image.shape[2:] != (size[0] * self.scale, size[1] * self.scale) else image
        return self.proj(F.pixel_unshuffle(x, self.scale))


class ConvNeXtEncoder(nn.Module):
    """levels 3 to 6 are ConvNeXt-Tiny's stages (1/4 to 1/32); ConvNeXt has no 1/2 stage, so level 2 comes from a small
    stride-2 stem on the image"""
    STAGES = (1, 3, 5, 7)
    CHANNELS = (32, 96, 192, 384, 768)

    def __init__(self):
        super().__init__()
        self.body = convnext_tiny(weights=None).features
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32),
                                  nn.ReLU(inplace=True), cbr(32, 32))

    def forward(self, x):
        feats, h = [self.stem(x)], x
        for i, block in enumerate(self.body):
            h = block(h)
            if i in self.STAGES:
                feats.append(h)
        return feats


class Decoder(nn.Module):
    """the thesis decoder (levels 5 to 1, a Conv-BN-ReLU and two residual blocks per level), with the three optional
    upgrades of S2: pyramid pooling at level 6, attention-gated skip connections, and the image reference"""
    DEC_C = (32, 64, 128, 256)
    TOP_C = 16

    def __init__(self, enc_c, ppm=False, attention=False, reference=False):
        super().__init__()
        c2, c3, c4, c5, c6 = enc_c
        d2, d3, d4, d5 = self.DEC_C
        self.ppm = PPM(c6, 256) if ppm else None
        c6 = 256 if ppm else c6
        ref = 32 if reference else 0
        self.gates = nn.ModuleList(AttentionGate(cs, cg, max(cs // 2, 16)) for cs, cg in
                                   ((c5, c6), (c4, d5), (c3, d4), (c2, d3))) if attention else None
        self.refs = nn.ModuleList(ImageReference(s) for s in (16, 8, 4, 2)) if reference else None
        self.dec5 = DecoderBlock(c6 + c5 + ref, d5)
        self.dec4 = DecoderBlock(d5 + c4 + ref, d4)
        self.dec3 = DecoderBlock(d4 + c3 + ref, d3)
        self.dec2 = DecoderBlock(d3 + c2 + ref, d2)
        self.top = nn.Sequential(cbr(3, self.TOP_C), cbr(self.TOP_C, self.TOP_C))
        self.dec1 = DecoderBlock(d2 + self.TOP_C, self.TOP_C)

    def forward(self, x, feats):
        e2, e3, e4, e5, e6 = feats
        if self.ppm is not None:
            e6 = self.ppm(e6)
        deeper, outs = e6, []
        for i, (dec, skip) in enumerate(zip((self.dec5, self.dec4, self.dec3, self.dec2), (e5, e4, e3, e2))):
            if self.gates is not None:
                skip = self.gates[i](skip, F.interpolate(deeper, size=skip.shape[2:], mode="nearest"))
            if self.refs is not None:
                skip = torch.cat([skip, self.refs[i](x, skip.shape[2:])], 1)
            deeper = dec(deeper, skip)
            outs.append(deeper)
        d1 = self.dec1(deeper, self.top(x))
        d5, d4, d3, d2 = outs
        return d1, (d2, d3, d4, d5)


class ConvNeXtUNet(nn.Module):
    """S1 (ConvNeXt-Tiny encoder, thesis decoder) and S2 (with the upgraded decoder), which return their outputs like
    EffUNet, with the final logits first and the deep supervision of levels 2 to 5 after them"""
    def __init__(self, ppm=False, attention=False, reference=False):
        super().__init__()
        self.encoder = ConvNeXtEncoder()
        self.decoder = Decoder(ConvNeXtEncoder.CHANNELS, ppm, attention, reference)
        self.out = nn.Conv2d(Decoder.TOP_C, 1, 1)
        self.side = nn.ModuleList(nn.Conv2d(c, 1, 1) for c in Decoder.DEC_C)

    def load_encoder(self, state_dict):
        """ImageNet weights of torchvision's convnext_tiny().features"""
        self.encoder.body.load_state_dict(state_dict, strict=True)

    def forward(self, x):
        d1, ds = self.decoder(x, self.encoder(x))
        sides = [F.interpolate(s(d), size=x.shape[2:], mode="bilinear", align_corners=False) for s, d in zip(self.side, ds)]
        return [self.out(d1)] + sides


MODELS = {"effunet": EffUNet, "unet": UNet, "u2net": U2Net,
          "s1": ConvNeXtUNet, "s2": lambda: ConvNeXtUNet(ppm=True, attention=True, reference=True)}
ENCODER_WEIGHTS = {"effunet": "efficientnet_b0_imagenet.pth", "s1": "convnext_tiny_imagenet.pth",
                   "s2": "convnext_tiny_imagenet.pth"}


def build_model(name):
    return MODELS[name]()


def n_params(model):
    return sum(p.numel() for p in model.parameters())
