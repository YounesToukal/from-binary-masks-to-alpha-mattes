# figures.py - the figures of the README, made by the evaluation notebook from the training logs, the evaluation
# summaries and the saved probability maps.
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"effunet": "EfficientNet U-Net", "u2net": "U²-Net", "unet": "U-Net", "s1": "S1 · ConvNeXt encoder",
         "s2": "S2 · + new decoder", "m1": "M1 · + matting", "m2": "M2 · + high-res refiner",
         "m2_off": "M2 without its refiner", "m2_edges": "M2, refiner on the edge band only"}
COLORS = {"effunet": "#2a78d6", "u2net": "#eb6834", "unet": "#1baf7a", "s1": "#eda100", "s2": "#e87ba4",
          "m1": "#008300", "m2": "#6250d6"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "legend.frameon": False, "figure.constrained_layout.use": True})
SIZE = (7, 4)                                         # every chart has the same size, so they pair in the README


def curves(logs, path):
    """validation IoU after every epoch, from logs = {model: training log}"""
    fig, ax = plt.subplots(figsize=SIZE)
    for m, log in logs.items():
        e = [h["epoch"] for h in log["history"]]
        v = [h["val"]["iou"] for h in log["history"]]
        ax.plot(e, v, color=COLORS[m], lw=2, label=NAMES[m])
        b = log["best_epoch"]
        ax.plot([b], [v[b - 1]], "o", ms=8, color=COLORS[m], mec="white", mew=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation IoU")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def scores(summaries, path, metrics=("iou", "precision", "recall", "dice")):
    """test metrics of every model on P3M-500-P and P3M-500-NP, from summaries = {model: evaluation summary}, drawn as
    dots because the axis does not start at zero"""
    labels = {"iou": "IoU", "precision": "Precision", "recall": "Recall", "dice": "Dice"}
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True, sharex=True)
    vals = [s[k][m] for s in summaries.values() for k in ("p500p", "p500np") for m in metrics]
    lo = max(0.0, np.floor((min(vals) - 0.01) * 50) / 50)
    for ax, key in zip(axes, ("p500p", "p500np")):
        off = np.linspace(0.18, -0.18, len(summaries))
        for j, (m, s) in enumerate(summaries.items()):
            y = np.arange(len(metrics))[::-1] + off[j]
            ax.plot([s[key][k] for k in metrics], y, "o", ms=8, color=COLORS[m], mec="white", mew=1.5, label=NAMES[m])
        ax.set_yticks(range(len(metrics))[::-1], [labels[k] for k in metrics])
        ax.set_title(next(iter(summaries.values()))[key]["set"], color=INK)
        ax.set_xlim(lo, 1.005)
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=len(summaries))
    fig.savefig(path)
    plt.close(fig)


def cutout(img, prob, cell=8):
    """the image kept where the mask (prob >= 0.5) is foreground, on a light checkerboard elsewhere"""
    h, w = prob.shape
    board = np.where(((np.arange(h)[:, None] // cell + np.arange(w)[None] // cell) % 2)[..., None], 236, 255)
    return np.where((prob >= 128)[..., None], img, board).astype(np.uint8)


def examples(images, alpha, probs, rows, path):
    """for each chosen image, the image, the ground-truth cut-out and every model's cut-out, from
    probs = {model: (N,H,W) uint8 probability maps}"""
    cols = ["Image", "Ground truth"] + [NAMES[m] for m in probs]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.7 * len(cols), 1.7 * len(rows)))
    for r, i in enumerate(rows):
        panels = [images[i], cutout(images[i], alpha[i])] + [cutout(images[i], p[i]) for p in probs.values()]
        for c, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=9, color=INK)
    fig.savefig(path)
    plt.close(fig)


def architecture(path):
    """the EfficientNet U-Net drawn as a U, with the encoder going down on the left and the decoder going up on the right"""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_xlim(0, 10); ax.set_ylim(-0.2, 7.2); ax.axis("off")
    enc = ("#dbe9f9", "#2a78d6"); dec = ("#fbe1d6", "#eb6834"); grey = ("#f1f0ec", "#8a8984")

    def box(x, y, w, text, colors, h=0.62, size=8.5):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=colors[0], ec=colors[1], lw=1.2))
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)

    def arrow(x0, y0, x1, y1, dashed=False, color=MUTED):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1,
                                                           ls=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))

    levels = [(2, "1/2", 16, 32), (3, "1/4", 24, 64), (4, "1/8", 40, 128), (5, "1/16", 112, 256)]
    ys = {1: 6.4, 2: 5.3, 3: 4.2, 4: 3.1, 5: 2.0, 6: 0.6}
    xe, xd, w = 1.9, 6.4, 2.3
    box(xe, ys[1], w, "Input image\n320 × 320", grey)
    box(xd, ys[1], w, "Level 1 · 16 ch", dec)
    box(9.0, ys[1], 1.4, "Mask", grey)
    arrow(xe + w / 2, ys[1], xd - w / 2, ys[1], dashed=True)
    ax.text((xe + xd) / 2, ys[1] + 0.12, "2 × Conv-BN-ReLU", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    arrow(xd + w / 2, ys[1], 9.0 - 0.7, ys[1])
    arrow(xe, ys[1] - 0.31, xe, ys[2] + 0.31)
    for n, scale, ce, cd in levels:
        box(xe, ys[n], w, f"Level {n} · {scale} · {ce} ch", enc)
        box(xd, ys[n], w, f"Level {n} · {cd} ch", dec)
        arrow(xe + w / 2, ys[n], xd - w / 2, ys[n], dashed=True)
        box(9.0, ys[n], 1.4, "Side output\n(training only)", grey, size=7)
        arrow(xd + w / 2, ys[n], 9.0 - 0.7, ys[n], color="#b5b4ae")
        if n < 5:
            arrow(xe, ys[n] - 0.31, xe, ys[n + 1] + 0.31)
        arrow(xd, ys[n] + 0.31, xd, ys[n - 1] - 0.31)
    box((xe + xd) / 2, ys[6], w, "Level 6 · 1/32 · 320 ch", enc)
    arrow(xe, ys[5] - 0.31, (xe + xd) / 2 - w / 2, ys[6])
    arrow((xe + xd) / 2 + w / 2, ys[6], xd, ys[5] - 0.31)
    ax.text(xe, 7.05, "Encoder: EfficientNet-B0 (ImageNet)", ha="center", fontsize=9, color="#2a78d6", weight="bold")
    ax.text(xd, 7.05, "Decoder", ha="center", fontsize=9, color="#eb6834", weight="bold")
    ax.text(9.0, 7.05, "Outputs", ha="center", fontsize=9, color=MUTED, weight="bold")
    ax.text((xe + xd) / 2, -0.15, "each decoder level: upsample ×2 (nearest) → concatenate the dashed input → "
            "Conv-BN-ReLU → 2 residual blocks", ha="center", fontsize=7.5, color=MUTED)
    fig.savefig(path)
    plt.close(fig)


def _diagram(size, xlim, ylim):
    """an empty canvas for a block diagram, with helpers that draw a rounded box and an arrow"""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")

    def box(x, y, w, text, colors, h=0.62, size=8.5, lw=1.2):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=colors[0], ec=colors[1], lw=lw))
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)

    def arrow(x0, y0, x1, y1, dashed=False, color=MUTED):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1,
                                                           ls=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))
    return fig, ax, box, arrow


ENC_COLORS, DEC_COLORS, GREY_COLORS = ("#dbe9f9", "#2a78d6"), ("#fbe1d6", "#eb6834"), ("#f1f0ec", "#8a8984")
NEW_COLORS = ("#e6e2fa", "#6250d6")                  # what S2 adds to S1, and what M2 adds to M1


def segmentation_architectures(path):
    """S1 and S2 drawn as a U, with the ConvNeXt-Tiny encoder going down on the left, the decoder going up on the right,
    and the three additions of S2 in purple"""
    fig, ax, box, arrow = _diagram((7.4, 5.2), (0, 10.4), (-0.35, 7.3))
    ys = {1: 6.4, 2: 5.3, 3: 4.2, 4: 3.1, 5: 2.0, 6: 0.6}
    xe, xd, w, xr = 1.9, 6.3, 2.2, 9.3
    enc = {2: ("1/2", 32), 3: ("1/4", 96), 4: ("1/8", 192), 5: ("1/16", 384)}
    dec = {2: 32, 3: 64, 4: 128, 5: 256}
    box(xe, ys[1], w, "Input image\n320 × 320", GREY_COLORS)
    box(xd, ys[1], w, "Level 1 · 16 ch", DEC_COLORS)
    box(xr, ys[1], 1.5, "Mask", GREY_COLORS)
    arrow(xe + w / 2, ys[1], xd - w / 2, ys[1], dashed=True)
    arrow(xd + w / 2, ys[1], xr - 0.75, ys[1])
    arrow(xe, ys[1] - 0.31, xe, ys[2] + 0.31)
    for n in (2, 3, 4, 5):
        scale, c = enc[n]
        box(xe, ys[n], w, f"Level {n} · {scale} · {c} ch" + ("\n(stem)" if n == 2 else ""), ENC_COLORS,
            size=8 if n == 2 else 8.5)
        box(xd, ys[n], w, f"Level {n} · {dec[n]} ch", DEC_COLORS)
        arrow(xe + w / 2, ys[n], xd - w / 2, ys[n], dashed=True)
        gx = (xe + xd) / 2
        ax.add_patch(plt.Circle((gx, ys[n]), 0.2, fc=NEW_COLORS[0], ec=NEW_COLORS[1], lw=1.2, zorder=3))
        ax.text(gx, ys[n], "AG", ha="center", va="center", fontsize=6.5, color=NEW_COLORS[1], zorder=4)
        if n < 5:
            arrow(xe, ys[n] - 0.31, xe, ys[n + 1] + 0.31)
        arrow(xd, ys[n] + 0.31, xd, ys[n - 1] - 0.31)
        arrow(xr - 0.4, ys[n], xd + w / 2, ys[n], color=NEW_COLORS[1])
    box(xr, (ys[2] + ys[5]) / 2, 0.8, "Image\nreference\n(pixel\nunshuffle)", NEW_COLORS, h=ys[2] - ys[5] + 0.62, size=7.5)
    box(xe, ys[6], w, "Level 6 · 1/32 · 768 ch", ENC_COLORS)
    box(xd, ys[6], w, "Pyramid pooling", NEW_COLORS)
    arrow(xe, ys[5] - 0.31, xe, ys[6] + 0.31)
    arrow(xe + w / 2, ys[6], xd - w / 2, ys[6], color=NEW_COLORS[1])
    arrow(xd, ys[6] + 0.31, xd, ys[5] - 0.31)
    ax.text(xe, 7.05, "Encoder · ConvNeXt-Tiny (ImageNet)", ha="center", fontsize=9, color=ENC_COLORS[1], weight="bold")
    ax.text(xd, 7.05, "Decoder", ha="center", fontsize=9, color=DEC_COLORS[1], weight="bold")
    ax.text(xr, 7.05, "Added in S2", ha="center", fontsize=9, color=NEW_COLORS[1], weight="bold")
    ax.text(5.2, -0.3, "S1 has the grey, blue and orange blocks only, and S2 adds the purple ones. AG marks an attention gate "
            "on a skip connection.", ha="center", fontsize=7.5, color=MUTED)
    fig.savefig(path)
    plt.close(fig)


def matting_architectures(path):
    """M1 and M2 as a flow from left to right, with the glance and focus heads of M1 on the top row and the refiner that
    M2 adds on the bottom row, in purple"""
    fig, ax, box, arrow = _diagram((7.4, 3.9), (0, 10.4), (0.4, 5.55))
    y1, y2 = 3.85, 1.0
    box(0.95, y1, 1.6, "Image\n512 × 512", GREY_COLORS, h=0.8)
    box(2.95, y1, 1.8, "S2 encoder\nand decoder", ENC_COLORS, h=0.8)
    box(5.1, y1 + 0.75, 1.9, "Glance head\nbackground, transition,\nforeground", DEC_COLORS, h=0.95, size=7.5)
    box(5.1, y1 - 0.75, 1.9, "Focus head\nalpha of the\ntransition band", DEC_COLORS, h=0.95, size=7.5)
    box(7.3, y1, 1.6, "Fusion", DEC_COLORS, h=0.8)
    box(9.35, y1, 1.6, "Alpha matte\n512 × 512", GREY_COLORS, h=0.8)
    arrow(1.75, y1, 2.05, y1)
    arrow(3.85, y1 + 0.15, 4.15, y1 + 0.6)
    arrow(3.85, y1 - 0.15, 4.15, y1 - 0.6)
    arrow(6.05, y1 + 0.6, 6.5, y1 + 0.15)
    arrow(6.05, y1 - 0.6, 6.5, y1 - 0.15)
    arrow(8.1, y1, 8.55, y1)
    box(0.95, y2, 1.6, "Original\nimage", GREY_COLORS, h=0.8)
    box(3.4, y2, 2.4, "96 × 96 patches around\nthe predicted edges", NEW_COLORS, h=0.8, size=8)
    box(6.4, y2, 1.8, "Refiner", NEW_COLORS, h=0.8)
    box(9.35, y2, 1.6, "Alpha matte at\nfull resolution", GREY_COLORS, h=0.8, size=8)
    arrow(1.75, y2, 2.2, y2, color=NEW_COLORS[1])
    arrow(4.6, y2, 5.5, y2, color=NEW_COLORS[1])
    arrow(7.3, y2, 8.55, y2, color=NEW_COLORS[1])
    arrow(7.3, y1 - 0.4, 6.6, y2 + 0.4, color=NEW_COLORS[1])
    ax.text(7.25, (y1 + y2) / 2 - 0.05, "matte and features\nresampled onto\neach patch", ha="left", va="center",
            fontsize=7, color=NEW_COLORS[1])
    ax.text(5.2, 5.35, "M1", ha="center", fontsize=9.5, color=DEC_COLORS[1], weight="bold")
    ax.text(5.2, 1.75, "Added in M2", ha="center", fontsize=9.5, color=NEW_COLORS[1], weight="bold")
    fig.savefig(path)
    plt.close(fig)


STUDY = ("unet", "u2net", "effunet", "s1", "s2", "m1", "m2")
SET_COLORS = {"p500p": "#2a78d6", "p500np": "#eb6834"}


STEPS = ("effunet", "s1", "s2", "m1", "m2")       # the architectures of the study, each building on the previous one
STEP_LABELS = {"effunet": "EfficientNet\nU-Net", "s1": "S1\n+ ConvNeXt", "s2": "S2\n+ decoder",
               "m1": "M1\n+ matting", "m2": "M2\n+ refiner"}
PART_COLORS = {"band": "#6250d6", "rest": "#1baf7a"}


def progression(summaries, path):
    """the SAD of each architecture of the study on both test sets, in the order in which the architectures build on each other,
    from summaries = {model: evaluate_full summary}"""
    steps = [m for m in STEPS if m in summaries]
    x = np.arange(len(steps))
    fig, ax = plt.subplots(figsize=SIZE)
    for key in ("p500p", "p500np"):
        v = [summaries[m][key]["sad"] for m in steps]
        ax.plot(x, v, "-o", lw=2, ms=7, color=SET_COLORS[key], mec="white", mew=1.5, label=summaries[steps[0]][key]["set"])
        for xi, vi in zip(x, v):
            ax.annotate(f"{vi:.1f}", (xi, vi), textcoords="offset points", xytext=(0, 9 if key == "p500np" else -15),
                        ha="center", fontsize=8, color=MUTED)
    ax.set_xticks(x, [STEP_LABELS[m] for m in steps])
    ax.set_ylabel("SAD (lower is better)")
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def error_split(summaries, path):
    """where the error of each architecture of the study lies, with its SAD split into the part inside the transition band of
    the ground-truth trimap (SAD-T) and the part away from the edges, on both test sets"""
    steps = [m for m in STEPS if m in summaries]
    x = np.arange(len(steps))
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
    for ax, key in zip(axes, ("p500p", "p500np")):
        band = np.array([summaries[m][key]["sad_t"] for m in steps])
        rest = np.array([summaries[m][key]["sad"] for m in steps]) - band
        ax.bar(x, band, 0.6, color=PART_COLORS["band"], edgecolor="white", lw=1, label="Error on the edge band (SAD-T)")
        ax.bar(x, rest, 0.6, bottom=band, color=PART_COLORS["rest"], edgecolor="white", lw=1,
               label="Error away from the edges")
        ax.set_xticks(x, [STEP_LABELS[m] for m in steps], fontsize=7.5)
        ax.set_title(summaries[steps[0]][key]["set"], color=INK, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("SAD (lower is better)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    fig.savefig(path)
    plt.close(fig)


def read_sad(csv):
    """the per-image SAD of an evaluate_full CSV, as {image: SAD}"""
    rows = [l.split(",") for l in open(csv).read().splitlines()]
    col = rows[0].index("sad")
    return {r[0]: float(r[col]) for r in rows[1:]}


def per_image(csv_a, csv_b, a, b, set_name, path):
    """the SAD of two networks on every image of one test set, one point per image, with the diagonal where both
    networks score the same"""
    sa, sb = read_sad(csv_a), read_sad(csv_b)
    names = sorted(sa)
    va, vb = np.array([sa[n] for n in names]), np.array([sb[n] for n in names])
    fig, ax = plt.subplots(figsize=SIZE)
    lo, hi = 0.8 * min(va.min(), vb.min()), 1.25 * max(va.max(), vb.max())
    ax.plot([lo, hi], [lo, hi], "--", lw=1, color=MUTED)
    ax.plot(va, vb, "o", ms=4, color=SET_COLORS["p500p"], alpha=0.55, mec="none")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"SAD of {NAMES[a].split(' ')[0]} (lower is better)")
    ax.set_ylabel(f"SAD of {NAMES[b].split(' ')[0]} (lower is better)")
    better = int((vb < va).sum())
    ax.text(0.97, 0.04, f"{NAMES[b].split(' ')[0]} lower on {better} images", transform=ax.transAxes, ha="right",
            color=MUTED, fontsize=9)
    ax.text(0.03, 0.95, f"{NAMES[b].split(' ')[0]} higher on {len(names) - better} images", transform=ax.transAxes,
            va="top", color=MUTED, fontsize=9)
    ax.set_title(set_name, color=INK, fontsize=10)
    ax.set_aspect("equal")
    fig.savefig(path)
    plt.close(fig)


def edge_crop(alpha, frac=0.35):
    """the square window (a fraction of the shorter side) holding the most transition pixels (0 < alpha < 255)"""
    h, w = alpha.shape
    s = max(16, int(min(h, w) * frac))
    edge = ((alpha > 0) & (alpha < 255)).astype(np.float64)
    ii = np.pad(edge.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    step = max(1, s // 8)
    best, at = -1, (0, 0)
    for y in range(0, h - s + 1, step):
        for x in range(0, w - s + 1, step):
            v = ii[y + s, x + s] - ii[y, x + s] - ii[y + s, x] + ii[y, x]
            if v > best:
                best, at = v, (y, x)
    return at[0], at[1], s


def edges(images, alphas, mattes, path):
    """close-ups of the edges, showing for each image its window with the most transition pixels, then the ground-truth
    matte and each model's matte in that window, from lists of full-resolution images and alphas and from
    mattes = {model: list of mattes}"""
    cols = ["Image", "Ground truth"] + [NAMES[m] for m in mattes]
    fig, axes = plt.subplots(len(images), len(cols), figsize=(1.9 * len(cols), 1.9 * len(images)), squeeze=False)
    for r, (img, gt) in enumerate(zip(images, alphas)):
        y, x, s = edge_crop(gt)
        panels = [img[y:y + s, x:x + s], gt[y:y + s, x:x + s]] + [m[r][y:y + s, x:x + s] for m in mattes.values()]
        for c, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=8.5, color=INK)
    fig.savefig(path)
    plt.close(fig)
