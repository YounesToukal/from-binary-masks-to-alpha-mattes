# train.py - trains one segmentation model (effunet, unet, u2net, s1 or s2) on both GPUs of the machine with PyTorch
# DistributedDataParallel, one process per GPU launched by torchrun. The model is validated on the held-out training
# images after every epoch, and the weights of the best and of the last epoch are kept, together with the optimiser, the
# gradient scaler and every random state, so that a run stopped by the time limit resumes in the next Kaggle version
# exactly where it stopped.
import os, copy, json, time, argparse, hashlib
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

import data as D
from models import ENCODER_WEIGHTS, build_model, n_params

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["effunet", "unet", "u2net", "s1", "s2"])
ap.add_argument("--data-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--batch", type=int, default=10)              # the whole step, shared by the GPUs (10 in the thesis)
ap.add_argument("--lr", type=float, default=1e-4)             # found by the genetic algorithm of the thesis
ap.add_argument("--workers", type=int, default=2)             # data-loading workers per GPU
ap.add_argument("--deadline", type=float, default=0)          # unix time by which this version must stop; 0 = none
ap.add_argument("--encoder-weights", default="")              # ImageNet weights, by default the copy in the data folder
ap.add_argument("--random-encoder", type=int, default=0)      # for tests, no ImageNet weights for the encoder
ap.add_argument("--max-images", type=int, default=0)          # for tests, fewer training and validation images
ap.add_argument("--stop-after-epochs", type=int, default=0)   # for tests, pause after this many epochs
args = ap.parse_args()

# ---------- who am I ----------
RANK, WORLD, LOCAL = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
CUDA = torch.cuda.is_available()
dev = torch.device("cuda", LOCAL) if CUDA else torch.device("cpu")
if CUDA:
    torch.cuda.set_device(LOCAL)
dist.init_process_group("nccl" if CUDA else "gloo")
assert args.batch % WORLD == 0, f"batch {args.batch} cannot be shared by {WORLD} GPUs"
PER_GPU = args.batch // WORLD

M = D.manifest(args.data_dir)
FIT, VAL = M["split"]["fit"], M["split"]["val"]
if args.max_images:
    FIT, VAL = FIT[:args.max_images], VAL[:max(2, args.max_images // 4)]
OUT = args.out_dir
TAG = f"{args.model}_s{args.seed}"
P = {"state": f"{OUT}/state/{TAG}_state.pt", "log": f"{OUT}/logs/{TAG}.json",
     "best": f"{OUT}/ckpt/{TAG}_best.pth", "best_json": f"{OUT}/ckpt/{TAG}_best.json", "last": f"{OUT}/ckpt/{TAG}_last.pth"}
EPOCH_MIN_DEFAULT = {"effunet": 12.0, "unet": 20.0, "u2net": 35.0, "s1": 15.0, "s2": 18.0}[args.model]   # until one epoch has been timed
SAFETY = 1.15


def say(*a):
    if RANK == 0:
        print(*a, flush=True)


def agree(flag):
    """process 0 decides and every process follows, so no GPU waits for a partner that has already stopped"""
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


# ---------- model, with the same initial weights on every GPU ----------
torch.manual_seed(args.seed)
model = build_model(args.model)
if args.model in ENCODER_WEIGHTS:
    if args.random_encoder:
        say("WARNING: encoder without ImageNet weights (tests only)")
    else:
        path = args.encoder_weights or os.path.join(args.data_dir, ENCODER_WEIGHTS[args.model])
        assert os.path.exists(path), f"no encoder weights at {path}, so add the dataset that holds them or pass --encoder-weights"
        model.load_encoder(torch.load(path, map_location="cpu", weights_only=True))
init_hash = weights_hash(model.state_dict())
N_PARAMS = n_params(model)
if CUDA and WORLD > 1:
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)   # batch statistics over the whole step of 10
model = model.to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
scaler = torch.amp.GradScaler("cuda", enabled=CUDA)

# ---------- resume ----------
os.makedirs(os.path.dirname(P["state"]), exist_ok=True)
if RANK == 0:
    for d in ("logs", "ckpt"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
log = {"model": args.model, "seed": args.seed, "params": N_PARAMS, "init_hash": init_hash, "epochs": args.epochs,
       "batch": args.batch, "per_gpu": PER_GPU, "gpus": WORLD, "lr": args.lr, "size": M["size"],
       "n_fit": len(FIT), "n_val": len(VAL), "augmentation": D.AUG, "torch": torch.__version__,
       "best_rule": "highest validation IoU; ties -> the later epoch", "status": "training", "sessions": [],
       "history": []}
best = None                                     # {"epoch", "iou", "weights" (a CPU copy)}
if os.path.exists(P["state"]):
    S = torch.load(P["state"], map_location="cpu", weights_only=False)
    same = {k: (S["log"][k], log[k]) for k in ("init_hash", "gpus", "epochs", "batch", "lr", "size", "n_fit", "n_val")}
    assert all(a == b for a, b in same.values()), \
        (f"{P['state']} belongs to another run, with " + ", ".join(f"{k} {a} vs {b}" for k, (a, b) in same.items() if a != b) +
         ". Start a new version without that output, or delete the run folder")
    model.load_state_dict(S["model"]); opt.load_state_dict(S["opt"]); scaler.load_state_dict(S["scaler"])
    log, best = S["log"], S["best"]
    R = S["rng"][RANK]                          # this GPU's random states, saved with the rest
    torch.set_rng_state(R["cpu"])
    if CUDA and R["cuda"] is not None:
        torch.cuda.set_rng_state(R["cuda"])
    say(f"[{TAG}] resumed after epoch {len(log['history'])} of {args.epochs}")
else:
    torch.manual_seed(args.seed * 1000 + RANK)  # stochastic depth and dropout differ on each GPU but stay reproducible
log["sessions"].append({"start_epoch": len(log["history"]), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "devices": [torch.cuda.get_device_name(i) for i in range(WORLD)] if CUDA else ["cpu"] * WORLD})
ddp = DDP(model, device_ids=[LOCAL] if CUDA else None)


def save_state():
    mine = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if CUDA else None}
    rngs = [None] * WORLD
    dist.all_gather_object(rngs, mine)          # every GPU's random states, written by process 0 in the same file
    if RANK == 0:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "log": log, "best": best, "rng": rngs}, P["state"] + ".tmp")
        os.replace(P["state"] + ".tmp", P["state"])   # atomic, so the file holds the old state or the new one, never a mix
        write_json(P["log"], log)
    dist.barrier()


# ---------- data ----------
train_set = D.P3M(args.data_dir, "train", FIT)
val_set = D.P3M(args.data_dir, "train", VAL[RANK::WORLD])          # each GPU scores its share, no padding
sampler = DistributedSampler(train_set, num_replicas=WORLD, rank=RANK, shuffle=True, seed=args.seed, drop_last=True)
STEPS = len(sampler) // PER_GPU


def validate():
    ddp.eval()
    sums = torch.zeros(len(D.METRICS) + 1, dtype=torch.float64, device=dev)
    loader = DataLoader(val_set, batch_size=PER_GPU, num_workers=args.workers)
    with torch.no_grad():
        for img, alpha, _ in loader:
            img, alpha = D.to_float(img, alpha, dev)
            with torch.autocast("cuda" if CUDA else "cpu", enabled=CUDA):
                prob = torch.sigmoid(ddp.module(D.normalize(img))[0].float())
            m = D.image_metrics(prob, D.target(alpha))
            sums[:-1] += m.sum(0)
            sums[-1] += m.shape[0]
    dist.all_reduce(sums)
    ddp.train()
    return {k: (sums[i] / sums[-1]).item() for i, k in enumerate(D.METRICS)}


# ---------- train ----------
say(f"[{TAG}] {N_PARAMS:,} parameters | {WORLD} GPU(s) x {PER_GPU} images per step | {STEPS} steps per epoch | "
    f"{len(FIT)} training and {len(VAL)} validation images of {M['size']} px")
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
    loader = DataLoader(train_set, batch_size=PER_GPU, sampler=sampler, num_workers=args.workers, drop_last=True,
                        pin_memory=CUDA, persistent_workers=False,
                        generator=torch.Generator().manual_seed(args.seed * 100000 + epoch))  # global RNG untouched
    ddp.train()
    loss_sum = torch.zeros(2, dtype=torch.float64, device=dev)
    skipped = 0
    for img, alpha, idx in loader:
        img, alpha = D.to_float(img, alpha, dev)
        img, alpha = D.augment(img, alpha, [D.sample_seed(args.seed, epoch, int(i)) for i in idx])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda" if CUDA else "cpu", enabled=CUDA):
            outputs = ddp(D.normalize(img))
        loss = D.loss_fn(outputs, D.target(alpha))
        bad = torch.tensor([int(not torch.isfinite(loss))], device=dev)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)                 # a bad loss on any GPU skips the step on all
        if bad.item():
            skipped += 1
            continue
        scaler.scale(loss).backward()                              # DDP averages the gradients of the GPUs here
        scaler.step(opt)
        scaler.update()
        loss_sum += torch.tensor([loss.item(), 1.0], dtype=torch.float64, device=dev)
    dist.all_reduce(loss_sum)
    train_min = (time.time() - t0) / 60
    val = validate()
    h = {"epoch": epoch, "train_loss": (loss_sum[0] / loss_sum[1].clamp(min=1)).item(), "skipped_steps": skipped,
         "val": val, "train_minutes": train_min, "minutes": (time.time() - t0) / 60}
    log["history"].append(h)
    improved = best is None or val["iou"] >= best["iou"]
    if improved:
        best = {"epoch": epoch, "iou": val["iou"], "weights": copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})}
    save_state()                                                   # the resume state first, then the weight files
    if RANK == 0 and improved:
        save_weights(P["best"], best["weights"])
        write_json(P["best_json"], {"tag": TAG, "epoch": epoch, "val": val, "weights_hash": weights_hash(best["weights"])})
    done_now += 1
    say(f"[{TAG}] epoch {epoch}/{args.epochs}  loss {h['train_loss']:.4f}  val IoU {val['iou']:.4f}  "
        f"Dice {val['dice']:.4f}  MAE {val['mae']:.4f}  ({h['minutes']:.1f} min){'  best' if improved else ''}")

if len(log["history"]) == args.epochs:
    log["status"] = "trained"
    log["best_epoch"] = best["epoch"]
    if RANK == 0:
        save_weights(P["last"], {k: v.cpu() for k, v in model.state_dict().items()})
        write_json(P["log"], log)
    say(f"ALL DONE, best epoch {best['epoch']} (validation IoU {best['iou']:.4f})")
else:
    say(f"NOT FINISHED, paused after epoch {len(log['history'])} of {args.epochs}, so run the next version")
dist.destroy_process_group()
