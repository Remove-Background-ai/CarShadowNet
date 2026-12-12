#!/usr/bin/env python
"""Train ShadowUNet to predict a car's ground shadow from its rembg matte.

Input  : <car>_az<AAA>_el<EE>_rembg.png  (8-bit car matte)
Target : <car>_az<AAA>_el<EE>_mask.png   (16-bit shadow matte)
Details: dataset_512/README.md

The whole dataset is loaded once onto the training device (about 0.8 MB per pair: the 8-bit matte
and the exact 16-bit target), and augmentation runs there in batches, so there is no DataLoader.

Usage:
    python train.py --config config_v3.yaml          # v3: dataset_512 + dataset_512_persp, 4.37M params
    python train.py --config config_v2.yaml          # v2: dataset_512 (2,040 pairs), 4.37M params (default)
    python train.py --config config_v1.yaml          # v1: dataset_512_v1 (420 pairs), 1.94M params
    python train.py --config config_v2.yaml --epochs 50 --batch-size 4
    python train.py --config config_v2.yaml --val-cars car7      # hold out other cars
    python train.py --config config_v2.yaml --val-cars           # no validation: train on all cars
    python train.py --resume <run>/last.pt           # continue (its saved config is used; --epochs N extends)

Outputs in the run folder: config.yaml, metrics.csv, last.pt, best.pt, previews/epoch_XXXX.png
(preview rows = validation samples; columns = input | target | prediction | |error| x5).
"""

import argparse
import csv
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from model import ShadowUNet, count_parameters

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- config

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=HERE / "config_v2.yaml")
    p.add_argument("--resume", type=Path, help="last.pt to continue from (its saved config is used)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--val-cars", nargs="*", help="held-out cars, e.g. car7; give no value to train on all cars")
    p.add_argument("--out", type=Path, help="run folder (default: <out_dir>/<timestamp>_val-<cars>)")
    p.add_argument("--device", help="auto | cuda | cpu")
    return p.parse_args()


def load_config(args):
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
    else:
        cfg = yaml.safe_load(args.config.read_text())
        base = args.config.resolve().parent
        cfg["data"]["root"] = str((base / cfg["data"]["root"]).resolve())
        cfg["train"]["out_dir"] = str((base / cfg["train"]["out_dir"]).resolve())

    t = cfg["train"]
    if args.epochs is not None:
        t["epochs"] = args.epochs
    if args.batch_size is not None:
        t["batch_size"] = args.batch_size
    if args.lr is not None:
        t["lr"] = args.lr
    if args.device is not None:
        t["device"] = args.device
    if args.val_cars is not None:
        cfg["data"]["val_cars"] = args.val_cars
    return cfg


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- data

@dataclass
class Split:
    x: torch.Tensor  # (N, 1, H, W) uint8 car matte
    y: torch.Tensor  # (N, 1, H, W) int16 shadow matte: the 16-bit PNG value - 32768 (exact, half of float32's memory)
    names: list

    def __len__(self):
        return len(self.names)

    def batch(self, idx):
        """Float32 input in [0, 1] and float32 target in [0, 1] (the same values as PNG value / 65535)."""
        return self.x[idx].float() / 255.0, (self.y[idx].int() + 32768).float() / 65535.0


def load_pair(root: Path, row):
    x_img = Image.open(root / row["input_car_matte"])
    if x_img.mode != "L":
        raise ValueError(f"{row['input_car_matte']}: expected 8-bit 'L' matte, got mode {x_img.mode}")
    y_img = Image.open(root / row["target_shadow_matte"])
    if not y_img.mode.startswith("I;16"):
        raise ValueError(f"{row['target_shadow_matte']}: expected 16-bit 'I;16' matte, got mode {y_img.mode}")
    x = np.asarray(x_img, dtype=np.uint8)
    y = np.asarray(y_img, dtype=np.uint16)
    if x.shape != y.shape:
        raise ValueError(f"{row['input_car_matte']}: input {x.shape} and target {y.shape} differ")
    return x, y


def sample_name(r):
    if r.get("standoff_m"):  # dataset_512_persp view: standoff (dm), camera height (cm), azimuth
        return (f"{r['car']}_s{round(float(r['standoff_m']) * 10):03d}_h{round(float(r['height_m']) * 100):03d}"
                f"_az{int(r['azimuth']):03d}")
    return f"{r['car']}_az{int(r['azimuth']):03d}_el{int(r['elevation']):02d}"


def load_split(root: Path, rows, cars, target_floor, device) -> Split:
    rows = [r for r in rows if r["car"] in cars]
    xs, ys = zip(*(load_pair(root, r) for r in rows))
    x = torch.from_numpy(np.stack(xs)).unsqueeze(1)
    y = np.stack(ys)
    if target_floor > 0:
        y[y.astype(np.float32) / 65535.0 < target_floor] = 0
    y = torch.from_numpy((y.astype(np.int32) - 32768).astype(np.int16)).unsqueeze(1)
    return Split(x.to(device), y.to(device), [sample_name(r) for r in rows])


# --------------------------------------------------------------------------- augmentation

def geometric_augment(x, y, aug):
    """One random flip/scale/rotation/translation per sample, applied identically to input and target.

    Bilinear resampling in float32, uncovered areas filled with 0.
    """
    b, dev = x.shape[0], x.device

    def uniform(lo, hi):
        return torch.rand(b, device=dev) * (hi - lo) + lo

    fx = torch.where(torch.rand(b, device=dev) < aug["horizontal_flip_probability"], -1.0, 1.0)
    fy = torch.where(torch.rand(b, device=dev) < aug["vertical_flip_probability"], -1.0, 1.0)
    s = uniform(*aug["scale_range"])  # uniform zoom about the centre, aspect ratio kept
    a = torch.deg2rad(uniform(*aug["rotation_range"]))
    t = torch.stack([uniform(*aug["translation_range"]), uniform(*aug["translation_range"])], 1) * 2.0
    # (*2: a fraction of the image size -> affine_grid's [-1, 1] coordinates)

    # Forward map p_out = s * R * Flip * p_in + t, so grid_sample needs p_in = Flip * R^T * (p_out - t) / s.
    cos, sin = a.cos(), a.sin()
    m = torch.stack([
        torch.stack([fx * cos, fx * sin], 1),
        torch.stack([-fy * sin, fy * cos], 1),
    ], 1) / s.view(b, 1, 1)
    theta = torch.cat([m, -(m @ t.unsqueeze(-1))], dim=2)

    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    xy = F.grid_sample(torch.cat([x, y], 1), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return xy[:, :1], xy[:, 1:]


def gaussian_blur(m, sigma):
    r = max(1, math.ceil(3 * sigma))
    k = torch.arange(-r, r + 1, device=m.device, dtype=m.dtype)
    k = torch.exp(-0.5 * (k / sigma) ** 2)
    k = k / k.sum()
    m = F.conv2d(F.pad(m, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(m, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def dilate(m, r):
    return F.max_pool2d(m, 2 * r + 1, stride=1, padding=r)


def erode(m, r):
    return -F.max_pool2d(-m, 2 * r + 1, stride=1, padding=r)


def morph(m, r, grow):
    """Dilate (grow=True) or erode by a fractional radius r in px: blend of the two nearest integer radii."""
    op = dilate if grow else erode
    lo = math.floor(r)
    a = op(m, lo) if lo > 0 else m
    return a + (r - lo) * (op(m, lo + 1) - a)


def edge_band(m, r):
    return ((dilate(m, r) - erode(m, r)) > 0.05).float()


# A car is only about 280 x 100 px in frame, so a 1 px erode/dilate already costs 3-4 % IoU and 3 px
# about 12 %. The radius is therefore capped at 2 px to stay close to rembg's own error (IoU >= 0.985).
MORPH_RADIUS = (0.5, 2.0)


def perturb_matte(m):
    """Subtle rembg-like error on one matte (1, 1, H, W)."""
    op = random.choice(["blur", "erode", "dilate", "edge_noise", "blobs"])
    if op == "blur":
        m = gaussian_blur(m, random.uniform(0.5, 1.5))
    elif op in ("erode", "dilate"):
        m = morph(m, random.uniform(*MORPH_RADIUS), grow=op == "dilate")
    elif op == "edge_noise":
        noise = torch.randn_like(m) * random.uniform(0.05, 0.2)
        noise = F.avg_pool2d(noise, 3, stride=1, padding=1) * 3.0  # slightly correlated, same std
        m = m + edge_band(m, 2) * noise
    else:  # blobs: bite a few small holes out of the edge, or add a few small specks along it
        h, w = m.shape[-2:]
        field = F.interpolate(torch.rand(1, 1, h // 8, w // 8, device=m.device), size=(h, w),
                              mode="bilinear", align_corners=False)
        blobs = (field > 0.93).float() * edge_band(m, 4)
        value = 0.0 if random.random() < 0.5 else 1.0
        m = gaussian_blur(m * (1 - blobs) + value * blobs, 0.7)
    return m.clamp(0.0, 1.0)


def augment(x, y, aug):
    x, y = geometric_augment(x, y, aug)
    p = aug["matte_noise_probability"]
    for i in (torch.rand(x.shape[0]) < p).nonzero().flatten().tolist():  # input only, never the target
        x[i:i + 1] = perturb_matte(x[i:i + 1])
    return x, y


# --------------------------------------------------------------------------- loss & metrics

def compute_loss(pred, y, x, lc):
    """Weighted L1 (+ gradient L1). pred, y, x: (B, 1, H, W) float32 in [0, 1]."""
    w = 1.0 + lc["shadow_weight"] * y
    if lc["inside_car_weight"] != 1.0:
        w = w * (1.0 + (lc["inside_car_weight"] - 1.0) * x)
    l1 = (w * (pred - y).abs()).sum() / w.sum()
    parts = {"l1": l1.detach()}
    loss = l1
    if lc["gradient_weight"] > 0:
        gx = ((pred[..., :, 1:] - pred[..., :, :-1]) - (y[..., :, 1:] - y[..., :, :-1])).abs().mean()
        gy = ((pred[..., 1:, :] - pred[..., :-1, :]) - (y[..., 1:, :] - y[..., :-1, :])).abs().mean()
        grad = gx + gy
        parts["grad"] = grad.detach()
        loss = loss + lc["gradient_weight"] * grad
    return loss, parts


@torch.no_grad()
def evaluate(net, split: Split, lc, batch_size, amp, device):
    """Validation metrics, no augmentation.

    mae         : mean |pred - target| over the whole image
    mae_outside : same, only outside the car matte (the part visible after compositing)
    mae_shadow  : same, only where target > 0.05 (drops sharply if the model collapses to zero)
    """
    net.eval()
    loss_sum = 0.0
    err_sum = err_out = err_sh = 0.0
    n_all = n_out = n_sh = 0
    for i in range(0, len(split), batch_size):
        x, y = split.batch(slice(i, i + batch_size))
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            p = net(x)
        loss, _ = compute_loss(p, y, x, lc)
        loss_sum += loss.item() * x.shape[0]
        err = (p - y).abs()
        out, sh = x < 0.5, y > 0.05
        err_sum += err.sum().item()
        err_out += err[out].sum().item()
        err_sh += err[sh].sum().item()
        n_all += err.numel()
        n_out += out.sum().item()
        n_sh += sh.sum().item()
    return {
        "loss": loss_sum / len(split),
        "mae": err_sum / n_all,
        "mae_outside": err_out / max(n_out, 1),
        "mae_shadow": err_sh / max(n_sh, 1),
    }


@torch.no_grad()
def save_preview(path, net, split: Split, indices, amp, device):
    net.eval()
    x, y = split.batch(indices)
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        p = net(x)
    tiles = [x, y, p, ((p - y).abs() * 5).clamp(0, 1)]
    tiles = [F.pad(F.avg_pool2d(t.float(), 2), (2, 2, 2, 2), value=0.5) for t in tiles]  # half size, grey border
    rows = torch.cat(tiles, dim=3)                     # (K, 1, h, 4w)
    grid = torch.cat(list(rows), dim=1)[0].cpu().numpy()  # (K*h, 4w)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((grid * 255).round().astype(np.uint8)).save(path)


# --------------------------------------------------------------------------- training

def make_scheduler(opt, t, steps_per_epoch):
    total = t["epochs"] * steps_per_epoch
    warmup = max(1, t["warmup_epochs"] * steps_per_epoch)
    min_ratio = float(t["min_lr"]) / float(t["lr"])

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def save_checkpoint(path, model, opt, sched, scaler, epoch, best, cfg, metrics):
    torch.save({
        "model": model.state_dict(),
        "model_kwargs": cfg["model"],
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best": best,
        "metrics": metrics,
        "config": cfg,
    }, path)


def main():
    args = parse_args()
    cfg = load_config(args)
    d, t, aug, lc = cfg["data"], cfg["train"], cfg["augmentation"], cfg["loss"]
    seed_everything(int(t["seed"]))
    device = pick_device(t["device"])
    amp = bool(t["amp"]) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # ---- data: split by car
    root = Path(d["root"])
    with open(root / d["index"], newline="") as f:
        rows = list(csv.DictReader(f))
    all_cars = sorted({r["car"] for r in rows})
    val_cars = list(d["val_cars"] or [])
    unknown = set(val_cars) - set(all_cars)
    if unknown:
        raise SystemExit(f"val_cars {sorted(unknown)} not in {d['index']} (cars: {all_cars})")
    train_cars = [c for c in all_cars if c not in val_cars]
    if not train_cars:
        raise SystemExit("no cars left for training")

    floor = float(d.get("target_floor", 0.0))
    t0 = time.time()
    train = load_split(root, rows, train_cars, floor, device)
    val = load_split(root, rows, val_cars, floor, device) if val_cars else None
    print(f"data   : train {train_cars} = {len(train)} samples | "
          f"val {val_cars or 'none'} = {len(val) if val else 0} samples | "
          f"{tuple(train.x.shape[-2:])} px | loaded in {time.time() - t0:.1f}s on {device}")

    # ---- model and optimisation
    model = ShadowUNet(**cfg["model"]).to(device)
    net = torch.compile(model) if t.get("compile") else model
    print(f"model  : ShadowUNet {cfg['model']['channels']} ({cfg['model']['upsample']}), "
          f"{count_parameters(model):,} parameters")

    bs = int(t["batch_size"])
    steps_per_epoch = max(1, len(train) // bs)  # drop the last partial batch (BatchNorm)
    opt = torch.optim.AdamW(model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
    sched = make_scheduler(opt, t, steps_per_epoch)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start_epoch, best = 0, math.inf
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best = ckpt["epoch"] + 1, ckpt["best"]
        out = args.resume.resolve().parent
        print(f"resume : {args.resume} from epoch {start_epoch}")
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = (args.out.resolve() if args.out else
               Path(t["out_dir"]) / f"{stamp}_val-{'-'.join(val_cars) or 'none'}")
        out.mkdir(parents=True, exist_ok=bool(args.out))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"output : {out}")

    preview_split = val or train
    k = min(int(t["preview_count"]), len(preview_split))
    # fixed random pick, so previews cover different cars and views and stay the same every epoch
    preview_idx = sorted(random.Random(0).sample(range(len(preview_split)), k))

    metrics_path = out / "metrics.csv"
    fields = ["epoch", "lr", "train_loss", "train_l1", "train_grad",
              "val_loss", "val_mae", "val_mae_outside", "val_mae_shadow", "seconds"]
    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    monitor = t["monitor"]
    for epoch in range(start_epoch, int(t["epochs"])):
        t0 = time.time()
        net.train()
        sums = {"loss": torch.zeros((), device=device)}
        perm = torch.randperm(len(train), device=device)
        for step in range(steps_per_epoch):
            x, y = train.batch(perm[step * bs:(step + 1) * bs])
            with torch.no_grad():
                x, y = augment(x, y, aug)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                pred = net(x)
            loss, parts = compute_loss(pred, y, x, lc)  # float32: the model's head runs in float32

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if t["grad_clip"]:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            sched.step()

            sums["loss"] += loss.detach()
            for name, v in parts.items():
                sums[name] = sums.get(name, 0) + v
        tr = {name: (v / steps_per_epoch).item() for name, v in sums.items()}

        row = {"epoch": epoch + 1, "lr": opt.param_groups[0]["lr"], "train_loss": tr["loss"],
               "train_l1": tr["l1"], "train_grad": tr.get("grad", "")}
        msg = (f"epoch {epoch + 1:4d}/{t['epochs']} | lr {row['lr']:.2e} | "
               f"train loss {tr['loss']:.5f} (l1 {tr['l1']:.5f}" +
               (f", grad {tr['grad']:.5f})" if "grad" in tr else ")"))

        is_last = epoch + 1 == int(t["epochs"])
        vm = None
        if val and ((epoch + 1) % int(t["val_every"]) == 0 or is_last):
            vm = evaluate(net, val, lc, bs, amp, device)
            row.update({f"val_{k_}": v for k_, v in vm.items()})
            msg += (f" | val mae {vm['mae']:.5f} outside {vm['mae_outside']:.5f} "
                    f"shadow {vm['mae_shadow']:.5f}")
            if vm[monitor] < best:
                best = vm[monitor]
                save_checkpoint(out / "best.pt", model, opt, sched, scaler, epoch, best, cfg, vm)
                msg += " *"
        elif not val:
            save_checkpoint(out / "best.pt", model, opt, sched, scaler, epoch, best, cfg, None)

        row["seconds"] = round(time.time() - t0, 2)
        msg += f" | {row['seconds']:.1f}s"
        print(msg, flush=True)
        with open(metrics_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        save_checkpoint(out / "last.pt", model, opt, sched, scaler, epoch, best, cfg, vm)
        if (epoch + 1) % int(t["preview_every"]) == 0 or is_last:
            save_preview(out / "previews" / f"epoch_{epoch + 1:04d}.png", net, preview_split,
                         preview_idx, amp, device)

    if val:
        print(f"done   : best val {monitor} = {best:.5f} -> {out / 'best.pt'}")
    else:
        print(f"done   : no validation split, final weights -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
