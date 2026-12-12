#!/usr/bin/env python
"""Add a predicted ground shadow to car photos.

    photo --(rembg.com API, 2 calls)--> mask + cut-out
          mask --(ShadowUNet)--> shadow;  cut-out over shadow --> composite

Usage:
    python predict.py car.jpg
    python predict.py car1.jpg car2.jpg --out predictions
    python predict.py photos_folder/
    python predict.py cutout.png          # already transparent: the API is not called

For every photo, written to its own folder <out>/<name>/ (default out: predictions/):
    <name>_cutout.png     rembg cut-out (RGBA)                    } cached: later runs of the same photo
    <name>_mask.png       rembg mask=true matte, the model input  } make no API calls
    <name>_shadow.png     predicted shadow matte, 16-bit, same size as the cut-out
    <name>_composite_transparent.png  car + shadow on a transparent background
    <name>_composite_white.png        car + shadow on white
    <name>_view.jpg       photo | rembg mask | predicted shadow | composite on white

API key: environment variable REMBG_API_KEY, or rembg_api_key.txt next to this script.

Inference uses only the trained model and the input images. The model expects a 512 x 512 frame with
the car at a standard size, centred (the framing it was trained on). Each car is scaled to that size
(--car-size) and centred, the shadow is predicted there, then mapped back to the photo's resolution.
"""

import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from model import ShadowUNet

HERE = Path(__file__).resolve().parent
API_URL = "https://api.rembg.com/rmbg"
FRAME = 512               # model input size
CAR_SIZE = 180            # standard car size in the frame: sqrt(bbox width * bbox height), in px
CAR_CENTRE = (256, 268)   # where the centre of the car's bounding box goes in the frame
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
OUR_SUFFIXES = ("_cutout", "_mask", "_shadow", "_composite_transparent", "_composite_white",
                "_view", "_model_io")


# --------------------------------------------------------------------------- rembg

def api_key():
    key = os.environ.get("REMBG_API_KEY")
    key_file = HERE / "rembg_api_key.txt"
    if not key and key_file.exists():
        key = key_file.read_text().strip()
    if not key:
        sys.exit("No rembg API key: set REMBG_API_KEY or create rembg_api_key.txt next to predict.py")
    return key


def upload_payload(path: Path):
    img = Image.open(path)
    upright = ImageOps.exif_transpose(img)
    if upright is not img:  # phone photo rotated by EXIF: send the upright pixels, losslessly
        buf = io.BytesIO()
        upright.convert("RGB").save(buf, format="PNG")
        return (path.stem + ".png", buf.getvalue(), "image/png")
    return (path.name, path.read_bytes())


def call_rembg(payload, mask: bool) -> Image.Image:
    data = {"format": "png"}
    if mask:
        data["mask"] = "true"
    resp = requests.post(API_URL, headers={"x-api-key": api_key()}, files={"image": payload},
                         data=data, timeout=180)
    if resp.status_code != 200:
        try:
            detail = resp.json()
        except ValueError:
            detail = resp.text[:300]
        raise RuntimeError(f"rembg API error {resp.status_code} ({'mask' if mask else 'cut-out'}): {detail}")
    img = Image.open(io.BytesIO(resp.content))
    img.load()
    return img


def as_matte(img: Image.Image) -> Image.Image:
    """rembg mask -> 8-bit L. Grey images are used as they are; a transparent image gives its alpha."""
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        alpha = img.convert("RGBA").getchannel("A")
        if np.asarray(alpha).min() < 255:
            return alpha
    return img.convert("L")


def remove_background(path: Path, cutout_file: Path, mask_file: Path):
    """Two rembg calls, cached in the output folder: the RGBA cut-out and the mask=true matte."""
    payload = None
    if cutout_file.exists():
        cut = Image.open(cutout_file).convert("RGBA")
    else:
        payload = upload_payload(path)
        cut = call_rembg(payload, mask=False).convert("RGBA")
        cut.save(cutout_file)
    if mask_file.exists():
        mask = Image.open(mask_file).convert("L")
    else:
        payload = payload or upload_payload(path)
        mask = as_matte(call_rembg(payload, mask=True))
        mask.save(mask_file)
    if mask.size != cut.size:
        mask = mask.resize(cut.size, Image.BILINEAR)
    return cut, mask


def is_cutout(img: Image.Image) -> bool:
    if img.mode not in ("RGBA", "LA", "PA") and "transparency" not in img.info:
        return False
    return np.asarray(img.convert("RGBA"))[..., 3].min() < 250


# --------------------------------------------------------------------------- framing

def bbox(alpha, thr=0.5):
    ys, xs = np.nonzero(alpha > thr)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def place(alpha, car_size):
    """Scale and position that put the photo's car at the model's standard size, centred in the frame.

    Returns (scale, frame centre, photo centre). car_size is sqrt(width * height) of the car's
    bounding box in the 512 frame.
    """
    box = bbox(alpha)
    if box is None:
        raise ValueError("no car found in the matte")
    x0, y0, x1, y1 = box
    scale = car_size / np.sqrt((x1 - x0) * (y1 - y0))
    return scale, CAR_CENTRE, ((x0 + x1) / 2, (y0 + y1) / 2)


def frame_window(scale, frame_centre, photo_centre):
    """Square photo region (x0, y0, side) that maps onto the 512 model frame."""
    side = max(1, int(round(FRAME / scale)))
    x0 = int(round(photo_centre[0] - frame_centre[0] / scale))
    y0 = int(round(photo_centre[1] - frame_centre[1] / scale))
    return x0, y0, side


def crop_padded(a, x0, y0, side):
    out = np.zeros((side, side), np.float32)
    h, w = a.shape
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
    return out


def paste_back(frame_img, x0, y0, side, shape):
    t = torch.from_numpy(frame_img)[None, None]
    big = F.interpolate(t, size=(side, side), mode="bilinear", align_corners=False)[0, 0].numpy()
    out = np.zeros(shape, np.float32)
    h, w = shape
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0:sy1, sx0:sx1] = big[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    return out


# --------------------------------------------------------------------------- shadow

@torch.no_grad()
def predict_shadow(model, alpha, device, car_size=CAR_SIZE):
    """alpha: (H, W) car matte in [0, 1] at photo resolution -> (H, W) shadow in [0, 1], plus info."""
    scale, frame_centre, photo_centre = place(alpha, car_size)
    x0, y0, side = frame_window(scale, frame_centre, photo_centre)
    crop = torch.from_numpy(crop_padded(alpha, x0, y0, side))[None, None]
    x = F.interpolate(crop, size=(FRAME, FRAME), mode="bilinear", antialias=True, align_corners=False)
    y = model(x.to(device))[0, 0].float().cpu().numpy()
    shadow = paste_back(y, x0, y0, side, alpha.shape)
    info = {"scale": scale, "frame_in": x[0, 0].numpy(), "frame_out": y}
    return np.clip(shadow, 0, 1), info


def composite(cut_rgba, shadow, strength):
    """Car over a black shadow layer whose alpha is the shadow matte. Returns (RGBA, on-white RGB) uint8."""
    rgb = cut_rgba[..., :3].astype(np.float32) / 255
    a = cut_rgba[..., 3].astype(np.float32) / 255
    s = np.clip(shadow * strength, 0, 1)
    out_a = a + s * (1 - a)
    out_rgb = np.where(out_a[..., None] > 0, rgb * a[..., None] / np.maximum(out_a, 1e-6)[..., None], 0)
    rgba = np.dstack([out_rgb, out_a])
    on_white = rgb * a[..., None] + ((1 - a) * (1 - s))[..., None]
    to8 = lambda v: (np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)
    return to8(rgba), to8(on_white)


def make_view(images, height=480, gap=10):
    """Images side by side at the same height, separated by grey gaps."""
    def on_white(im):
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.getchannel("A"))
            return bg
        return im.convert("RGB")

    tiles = [on_white(im) for im in images]
    tiles = [im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS) for im in tiles]
    view = Image.new("RGB", (sum(t.width for t in tiles) + gap * (len(tiles) - 1), height), (128, 128, 128))
    x = 0
    for t in tiles:
        view.paste(t, (x, 0))
        x += t.width + gap
    return view


# --------------------------------------------------------------------------- main

def latest_checkpoint():
    """Newest best.pt under pretrained/<version>/<run>/ or runs/<run>/."""
    ckpts = list((HERE / "pretrained").glob("*/*/best.pt")) + list((HERE / "runs").glob("*/best.pt"))
    if not ckpts:
        sys.exit("No best.pt found in pretrained/ or runs/: train first, or pass --model")
    return max(ckpts, key=lambda p: p.stat().st_mtime)


def collect_inputs(paths):
    files = []
    for p in paths:
        if p.is_dir():  # skip this script's own outputs if the folder is scanned again
            files += sorted(f for f in p.iterdir()
                            if f.suffix.lower() in PHOTO_TYPES and not f.stem.endswith(OUR_SUFFIXES))
        else:
            files.append(p)
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help="car photos, cut-outs or folders")
    p.add_argument("--out", type=Path, default=HERE / "predictions")
    p.add_argument("--model", type=Path, help="checkpoint (default: newest best.pt in pretrained/ or runs/)")
    p.add_argument("--car-size", type=float, default=CAR_SIZE,
                   help=f"car size in the 512 model frame, sqrt(bbox w * h) in px (default {CAR_SIZE}); "
                        "larger makes the shadow relatively smaller")
    p.add_argument("--strength", type=float, default=1.0, help="multiply shadow opacity (e.g. 0.7 lighter)")
    p.add_argument("--pad", type=float, default=0.0,
                   help="extra transparent margin around the cut-out, as a fraction of its size, "
                        "so a shadow near the photo edge is not cut off")
    p.add_argument("--debug", action="store_true", help="also save the 512 model input/output")
    args = p.parse_args()

    files = collect_inputs(args.inputs)
    if not files:
        sys.exit("no input images")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.model or latest_checkpoint()
    model = ShadowUNet.from_checkpoint(ckpt, map_location=device).to(device)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"model {ckpt} | {len(files)} image(s) -> {args.out}")

    for path in files:
        try:
            photo = ImageOps.exif_transpose(Image.open(path))
            img_dir = args.out / path.stem  # one folder per input image
            img_dir.mkdir(parents=True, exist_ok=True)
            stem = img_dir / path.stem
            if is_cutout(photo):  # already transparent: its alpha is the mask, no API call
                cut = photo.convert("RGBA")
                mask, source = cut.getchannel("A"), "input is a cut-out, rembg skipped"
                cut.save(f"{stem}_cutout.png")
                mask.save(f"{stem}_mask.png")
            else:
                cached = Path(f"{stem}_cutout.png").exists() and Path(f"{stem}_mask.png").exists()
                cut, mask = remove_background(path, Path(f"{stem}_cutout.png"), Path(f"{stem}_mask.png"))
                source = "cached rembg" if cached else "rembg API"

            cut_np = np.asarray(cut)
            matte = np.asarray(mask, dtype=np.float32) / 255  # model input: the rembg mask
            if args.pad > 0:
                m = round(args.pad * max(cut_np.shape[:2]))
                cut_np = np.pad(cut_np, ((m, m), (m, m), (0, 0)))
                matte = np.pad(matte, m)
            box = bbox(matte)
            if box is None:
                print(f"{path.name}: rembg found no car, skipped")
                continue
            h, w = matte.shape
            if box[0] == 0 or box[1] == 0 or box[2] == w or box[3] == h:
                print(f"{path.name}: warning: the car touches the image border, the shadow may be wrong")

            shadow, info = predict_shadow(model, matte, device, args.car_size)
            rgba, on_white = composite(cut_np, shadow, args.strength)

            Image.fromarray((shadow * 65535 + 0.5).astype(np.uint16)).save(f"{stem}_shadow.png")
            Image.fromarray(rgba, "RGBA").save(f"{stem}_composite_transparent.png")
            Image.fromarray(on_white, "RGB").save(f"{stem}_composite_white.png")
            to8 = lambda v: Image.fromarray((np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8))
            if args.pad > 0:  # show the photo at the same framing as the padded outputs
                photo = Image.fromarray(np.pad(np.asarray(photo.convert("RGB")), ((m, m), (m, m), (0, 0)),
                                               constant_values=255))
            make_view([photo, to8(matte), to8(shadow), Image.fromarray(on_white)]).save(
                f"{stem}_view.jpg", quality=92)
            if args.debug:
                dbg = np.concatenate([info["frame_in"], info["frame_out"]], axis=1)
                Image.fromarray((dbg * 255 + 0.5).astype(np.uint8)).save(f"{stem}_model_io.png")
            print(f"{path.name}: {source} | scale {info['scale']:.3f} -> {img_dir}/")
        except Exception as e:  # one bad photo should not stop the batch
            print(f"{path.name}: FAILED: {e}")


if __name__ == "__main__":
    main()
