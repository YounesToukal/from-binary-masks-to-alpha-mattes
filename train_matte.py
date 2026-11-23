# train_matte.py - trains a matting model, m1 with its glance and focus heads or m2 with the full-resolution refiner, on
# both GPUs with the protocol of train.py. It uses DistributedDataParallel with batch statistics shared across GPUs and
# mixed precision, validates after every epoch on the 500 held-out training images, keeps the best and the last weights,
# and resumes in the next Kaggle version exactly where it stopped.
import os, copy, json, time, argparse, hashlib
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

import data as D
import data_full as DF
from matting import MATTING

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(MATTING))
ap.add_argument("--data-dir", required=True)                  # the data made by prepare_fullres.py
ap.add_argument("--out-dir", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--batch", type=int, default=10)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--glance", type=int, default=DF.GLANCE)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--deadline", type=float, default=0)
ap.add_argument("--random-encoder", type=int, default=0)      # tests only
ap.add_argument("--max-images", type=int, default=0)          # tests only
ap.add_argument("--stop-after-epochs", type=int, default=0)   # tests only
args = ap.parse_args()

RANK, WORLD, LOCAL = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
CUDA = torch.cuda.is_available()
dev = torch.device("cuda", LOCAL) if CUDA else torch.device("cpu")
if CUDA:
    torch.cuda.set_device(LOCAL)
dist.init_process_group("nccl" if CUDA else "gloo")
assert args.batch % WORLD == 0, f"batch {args.batch} cannot be shared by {WORLD} GPUs"
PER_GPU = args.batch // WORLD
REFINE = args.model == "m2"

M = DF.manifest(args.data_dir)
FIT, VAL = M["split"]["fit"], M["split"]["val"]
if args.max_images:
    FIT, VAL = FIT[:args.max_images], VAL[:max(2, args.max_images // 4)]
OUT = args.out_dir
TAG = f"{args.model}_s{args.seed}"
P = {"state": f"{OUT}/state/{TAG}_state.pt", "log": f"{OUT}/logs/{TAG}.json",
     "best": f"{OUT}/ckpt/{TAG}_best.pth", "best_json": f"{OUT}/ckpt/{TAG}_best.json", "last": f"{OUT}/ckpt/{TAG}_last.pth"}
EPOCH_MIN_DEFAULT = {"m1": 25.0, "m2": 30.0}[args.model]
SAFETY = 1.15


def say(*a):
    if RANK == 0:
        print(*a, flush=True)


def agree(flag):
    t = torch.tensor([int(flag)], device=dev)
    dist.broadcast(t, src=0)
    return bool(t.item())


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def save_weights(path, sd):
    torch.save(sd, path + ".tmp")
    os.replace(path + ".tmp", path)


def weights_hash(sd):
    h = hashlib.sha256()
    for k, v in sd.items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


# ---------- model ----------
torch.manual_seed(args.seed)
model = MATTING[args.model]()
if args.random_encoder:
    say("WARNING: encoder without ImageNet weights (tests only)")
else:
    model.load_encoder(torch.load(os.path.join(args.data_dir, "convnext_tiny_imagenet.pth"), map_location="cpu",
                                  weights_only=True))
init_hash = weights_hash(model.state_dict())
N_PARAMS = sum(p.numel() for p in model.parameters())
if CUDA and WORLD > 1:
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
model = model.to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
scaler = torch.amp.GradScaler("cuda", enabled=CUDA)

# ---------- resume ----------
os.makedirs(os.path.dirname(P["state"]), exist_ok=True)
if RANK == 0:
    for d in ("logs", "ckpt"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
log = {"model": args.model, "seed": args.seed, "params": N_PARAMS, "init_hash": init_hash, "epochs": args.epochs,
       "batch": args.batch, "per_gpu": PER_GPU, "gpus": WORLD, "lr": args.lr, "glance": args.glance, "patch": DF.PATCH,
       "patches": DF.PATCHES, "n_fit": len(FIT), "n_val": len(VAL), "augmentation": DF.AUG_M, "torch": torch.__version__,
       "best_rule": "lowest validation loss; ties -> the later epoch", "status": "training", "sessions": [], "history": []}
best = None
if os.path.exists(P["state"]):
    S = torch.load(P["state"], map_location="cpu", weights_only=False)
    same = {k: (S["log"][k], log[k]) for k in ("init_hash", "gpus", "epochs", "batch", "lr", "glance", "n_fit", "n_val")}
    assert all(a == b for a, b in same.values()), \
        (f"{P['state']} belongs to another run: " + ", ".join(f"{k} {a} vs {b}" for k, (a, b) in same.items() if a != b) +
         ". Start a new version without that output, or delete the run folder")
    model.load_state_dict(S["model"]); opt.load_state_dict(S["opt"]); scaler.load_state_dict(S["scaler"])
    log, best = S["log"], S["best"]
    R = S["rng"][RANK]
    torch.set_rng_state(R["cpu"])
    if CUDA and R["cuda"] is not None:
        torch.cuda.set_rng_state(R["cuda"])
    say(f"[{TAG}] resumed after epoch {len(log['history'])} of {args.epochs}")
else:
    torch.manual_seed(args.seed * 1000 + RANK)
log["sessions"].append({"start_epoch": len(log["history"]), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "devices": [torch.cuda.get_device_name(i) for i in range(WORLD)] if CUDA else ["cpu"] * WORLD})
ddp = DDP(model, device_ids=[LOCAL] if CUDA else None)


def save_state():
    mine = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if CUDA else None}
    rngs = [None] * WORLD
    dist.all_gather_object(rngs, mine)
    if RANK == 0:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "log": log, "best": best, "rng": rngs}, P["state"] + ".tmp")
        os.replace(P["state"] + ".tmp", P["state"])
        write_json(P["log"], log)
    dist.barrier()


def batch_to(batch):
    """a batch of MattingTrain -> normalised glance images, alpha, patches, patch alpha and boxes on the device"""
    g_img, g_alpha, p_img, p_alpha, boxes, gain, idx = batch
    gain = gain.to(dev).float()
    img = D.normalize((DF.to_float(g_img, dev) * gain.view(-1, 1, 1, 1)).clamp(0, 1))
    alpha = g_alpha.to(dev).float().div(255).unsqueeze(1)
    patches = D.normalize((DF.to_float(p_img, dev) * gain.view(-1, 1, 1, 1, 1)).clamp(0, 1).flatten(0, 1)) \
        .view(*p_img.shape[:2], 3, *p_img.shape[2:4])
    patch_alpha = p_alpha.to(dev).float().div(255).flatten(0, 1).unsqueeze(1)
    return img, alpha, patches, patch_alpha, boxes.to(dev)


# ---------- data ----------
train_set = DF.MattingTrain(args.data_dir, FIT, args.seed, glance=args.glance)
val_set = DF.MattingTrain(args.data_dir, VAL[RANK::WORLD], args.seed, augment=False, glance=args.glance)
sampler = DistributedSampler(train_set, num_replicas=WORLD, rank=RANK, shuffle=True, seed=args.seed, drop_last=True)
STEPS = len(sampler) // PER_GPU


def validate():
    """validation loss, and the MAD and IoU of the fused matte at the glance size (plus the refined patches' MAD)"""
    ddp.eval()
    sums = torch.zeros(5, dtype=torch.float64, device=dev)      # loss, MAD, IoU, patch MAD, images
    with torch.no_grad():
        for batch in DataLoader(val_set, batch_size=PER_GPU, num_workers=args.workers):
            img, alpha, patches, patch_alpha, boxes = batch_to(batch)
            with torch.autocast("cuda" if CUDA else "cpu", enabled=CUDA):
                out = ddp.module(img, patches, boxes) if REFINE else ddp.module(img)
            n = img.shape[0]
            sums[0] += DF.matting_loss(out, alpha, patch_alpha if REFINE else None).item() * n
            sums[1] += (out["alpha"].float() - alpha).abs().flatten(1).mean(1).sum()
            sums[2] += D.image_metrics(out["alpha"].float(), alpha)[:, 0].sum()
            if REFINE:
                sums[3] += (out["patch_alpha"].float() - patch_alpha).abs().view(n, -1).mean(1).sum()
            sums[4] += n
    dist.all_reduce(sums)
    ddp.train()
    n = sums[4].clamp(min=1)
    return {"loss": (sums[0] / n).item(), "mad": (sums[1] / n).item(), "iou": (sums[2] / n).item(),
            **({"patch_mad": (sums[3] / n).item()} if REFINE else {})}


# ---------- train ----------
say(f"[{TAG}] {N_PARAMS:,} parameters | {WORLD} GPU(s) x {PER_GPU} images per step | {STEPS} steps per epoch | "
    f"{len(FIT)} training and {len(VAL)} validation images | glance {args.glance} px"
    + (f", {DF.PATCHES} patches of {DF.PATCH} px per image" if REFINE else ""))
done_now = 0
while len(log["history"]) < args.epochs:
    epoch = len(log["history"]) + 1
    minutes = [h["minutes"] for h in log["history"][-3:]]
    est = float(np.median(minutes)) if minutes else EPOCH_MIN_DEFAULT
    fits = args.deadline == 0 or time.time() + SAFETY * est * 60 < args.deadline
    if args.stop_after_epochs and done_now >= args.stop_after_epochs:
        fits = False
    if not agree(fits):
        break
    t0 = time.time()
    sampler.set_epoch(epoch)
    train_set.epoch = epoch
    loader = DataLoader(train_set, batch_size=PER_GPU, sampler=sampler, num_workers=args.workers, drop_last=True,
                        pin_memory=CUDA, generator=torch.Generator().manual_seed(args.seed * 100000 + epoch))
    ddp.train()
    loss_sum = torch.zeros(2, dtype=torch.float64, device=dev)
    skipped = 0
    for batch in loader:
        img, alpha, patches, patch_alpha, boxes = batch_to(batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda" if CUDA else "cpu", enabled=CUDA):
            out = ddp(img, patches, boxes) if REFINE else ddp(img)
        loss = DF.matting_loss(out, alpha, patch_alpha if REFINE else None)
        bad = torch.tensor([int(not torch.isfinite(loss))], device=dev)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.item():
            skipped += 1
            continue
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_sum += torch.tensor([loss.item(), 1.0], dtype=torch.float64, device=dev)
    dist.all_reduce(loss_sum)
    val = validate()
    h = {"epoch": epoch, "train_loss": (loss_sum[0] / loss_sum[1].clamp(min=1)).item(), "skipped_steps": skipped,
         "val": val, "minutes": (time.time() - t0) / 60}
    log["history"].append(h)
    improved = best is None or val["loss"] <= best["loss"]
    if improved:
        best = {"epoch": epoch, "loss": val["loss"],
                "weights": copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})}
    save_state()
    if RANK == 0 and improved:
        save_weights(P["best"], best["weights"])
        write_json(P["best_json"], {"tag": TAG, "epoch": epoch, "val": val, "weights_hash": weights_hash(best["weights"])})
    done_now += 1
    say(f"[{TAG}] epoch {epoch}/{args.epochs}  loss {h['train_loss']:.4f}  val loss {val['loss']:.4f}  "
        f"MAD {val['mad']:.4f}  IoU {val['iou']:.4f}" + (f"  patch MAD {val['patch_mad']:.4f}" if REFINE else "") +
        f"  ({h['minutes']:.1f} min){'  best' if improved else ''}")

if len(log["history"]) == args.epochs:
    log["status"] = "trained"
    log["best_epoch"] = best["epoch"]
    if RANK == 0:
        save_weights(P["last"], {k: v.cpu() for k, v in model.state_dict().items()})
        write_json(P["log"], log)
    say(f"ALL DONE, best epoch {best['epoch']} (validation loss {best['loss']:.4f})")
else:
    say(f"NOT FINISHED, paused after epoch {len(log['history'])} of {args.epochs}, so run the next version")
dist.destroy_process_group()
