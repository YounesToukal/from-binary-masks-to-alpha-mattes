# metrics_full.py - the metrics of the study, computed at the original resolution of each test image. The matting
# metrics follow the definitions of the official P3M code (https://github.com/JizhiziLi/P3M, core/evaluate.py, MIT
# License, Copyright (c) 2021 Jizhizi Li and Sihan Ma), so that they can be read next to published P3M-500 numbers.
# SAD and SAD-T are sums of absolute differences divided by 1000, MSE and MAD are means over the whole image, and Grad
# and Conn follow Rhemann et al. (2009). The mask metrics use the matte thresholded at 0.5, and Boundary IoU follows
# Cheng et al. (2021).
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.measure import label, regionprops

NAMES = ("sad", "mse", "mad", "grad", "conn", "sad_t", "iou", "biou")


def gradient_error(pd, gt):
    pd_x = gaussian_filter(pd, sigma=1.4, order=[1, 0], output=np.float32)
    pd_y = gaussian_filter(pd, sigma=1.4, order=[0, 1], output=np.float32)
    gt_x = gaussian_filter(gt, sigma=1.4, order=[1, 0], output=np.float32)
    gt_y = gaussian_filter(gt, sigma=1.4, order=[0, 1], output=np.float32)
    return float(np.sum(np.square(np.sqrt(pd_x ** 2 + pd_y ** 2) - np.sqrt(gt_x ** 2 + gt_y ** 2))) / 10)


def connectivity_error(pd, gt, step=0.1):
    """P3M's connectivity error, without its distance map, which does not enter the result"""
    h, w = pd.shape
    thresh = np.arange(0, 1.1, step)
    l_map = -1 * np.ones((h, w), dtype=np.float32)
    for i in range(1, thresh.size):
        both = (pd >= thresh[i]) & (gt >= thresh[i])
        cc = regionprops(label(both, connectivity=1))
        if not cc:
            continue
        coords = cc[int(np.argmax([c.area for c in cc]))].coords
        omega = np.zeros((h, w), dtype=bool)
        omega[coords[:, 0], coords[:, 1]] = True
        l_map[(l_map == -1) & ~omega] = thresh[i - 1]
    l_map[l_map == -1] = 1
    d_pd, d_gt = pd - l_map, gt - l_map
    phi_pd = 1 - d_pd * (d_pd >= 0.15).astype(np.float32)
    phi_gt = 1 - d_gt * (d_gt >= 0.15).astype(np.float32)
    return float(np.sum(np.abs(phi_pd - phi_gt)) / 1000)


def boundary_iou(pred_mask, gt_mask, ratio=0.02):
    """IoU of the bands of width d inside the two mask boundaries, d = 2% of the image diagonal"""
    h, w = gt_mask.shape
    d = max(1, int(round(ratio * np.sqrt(h * h + w * w))))
    band = lambda m: m & (distance_transform_edt(m) <= d)
    p, g = band(pred_mask), band(gt_mask)
    union = (p | g).sum()
    return 1.0 if union == 0 else float((p & g).sum() / union)


def all_metrics(pred, gt, trimap):
    """every metric for one image, where pred and gt are float32 alpha mattes in [0, 1] of the same shape and trimap is a
    uint8 map of 0, 128 and 255, or None"""
    diff = np.abs(pred - gt)
    n = pred.size
    pm, gm = pred >= 0.5, gt >= 0.5
    union = (pm | gm).sum()
    return {"sad": float(diff.sum() / 1000), "mse": float((diff ** 2).sum() / n), "mad": float(diff.sum() / n),
            "grad": gradient_error(pred, gt), "conn": connectivity_error(pred, gt),
            "sad_t": float(diff[trimap == 128].sum() / 1000) if trimap is not None else float("nan"),
            "iou": 1.0 if union == 0 else float((pm & gm).sum() / union), "biou": boundary_iou(pm, gm)}
