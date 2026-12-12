# ShadowNet: car ground shadows from a cut-out matte

ShadowNet is a small U-Net that predicts the soft studio ground shadow of a car from the car's cut-out matte. Put the cut-out car over the predicted shadow and it sits on the floor instead of floating.

```
car photo ──background removal──► car matte ──ShadowNet──► shadow matte
                                  cut-out car over the shadow ──► composite
```

There are four versions:

- **ShadowNet v1** has open weights (Apache-2.0) and is available for download below.
- **ShadowNet v2**: its weights are not distributed. It is larger, was trained on more data and is more accurate (see [Evaluation](#evaluation)).
- **ShadowNet v3** will be released soon, and it already runs in the rembg.com API (see below). It has the same architecture as v2 and was trained on 3× more views, including close-up camera views. It is about 2× more accurate than v2 on close-up shots.
- **ShadowNet v3b** will also be released soon. It is v3 retrained with two changes: every input matte comes from the rembg.com API, as on real photos, and the decoder upsamples bilinearly. It does not show the rectangular patches that v3 can draw in its faint outer shadow.

**Live in the rembg.com API:** ShadowNet v3, with the inference fix described below, runs in the [rembg.com API](https://www.rembg.com). Send a car photo and you get back the cut-out car with a soft studio floor shadow. Car photos get the shadow automatically; send `type=car` to force it, or `type=product` to keep the plain cut-out. Read more in the blog post [AI Car Shadow Generation: Realistic Ground Shadows in One API Call](https://www.rembg.com/en/blog/ai-car-shadow-generation-api).

The first image on this page shows v2 outputs, and the comparison below it shows v3 and v3b. The training data is not distributed.

<p align="center">
  <a href="https://github.com/Remove-Background-ai/CarShadowNet/raw/main/pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt"><b>Download the ShadowNet v1 weights (shadowNet_v1.pt, 23 MB)</b></a>
</p>

![Before and after: cut-out cars without and with the predicted ShadowNet shadow](assets/before_after.jpg)

*These are synthetic renders of cars that were held out from training. They are not real photos. **Before:** the cut-out car on white. **After:** the same cut-out over the shadow predicted by ShadowNet v2.*

**v3 and v3b compared on car images**

![Five car images: the cut-out car without a shadow, then v3 and v3b, with and without the inference fix](assets/v3_v3b_compare_1.jpg)

![Five more car images: the cut-out car without a shadow, then v3 and v3b, with and without the inference fix](assets/v3_v3b_compare_2.jpg)

*10 car images, each shown as no shadow | v3 | v3 + fix | v3b | v3b + fix, on white. **No shadow** is the cut-out car alone. The background was removed with the rembg.com API, as in `predict.py`. The first image of the second grid is the one-click car sample from the remove-background website's upload section. The last four images were padded by 20 %, as with `predict.py --pad 0.2`, so their shadows have room.*

What the comparison shows:

- **v3's faint outer shadow** can show rectangular patches. They are most visible on the first two cars and on the van.
- **v3b** does not show these patches. Faint streaks can remain at the edge of its shadow.
- **The fix** is an inference-time step, not yet part of `predict.py`. The rembg.com API applies it. It averages the model's output on the matte and on its mirror image, then blurs the shadow horizontally. It smooths most of the patches and streaks.
- **v3b + fix** gives the cleanest shadows. v3 and v3b cast shadows of the same size and darkness.

| | v1 (open) | v2 | v3 (coming soon) |
|---|---|---|---|
| **Availability** | [download](https://github.com/Remove-Background-ai/CarShadowNet/raw/main/pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt), Apache-2.0 | not distributed | to be released soon |
| **Parameters** | 1,942,289 | 4,367,641 | 4,367,641 |
| **Channels** | 16-32-64-128-256 | 24-48-96-192-384 | 24-48-96-192-384 |
| **Training data** | 420 pairs | 2,040 pairs | 6,120 pairs, incl. 4,080 close-up views |
| **MAE outside the car** (held-out cars, far views) | 0.0058 | 0.0033 | 0.0036 |
| **MAE outside the car** (held-out cars, far + close-up views) | 0.0095 | 0.0077 | 0.0042 |

All three versions share the same design:

| | |
|---|---|
| **Task** | car matte → ground shadow matte (image-to-image) |
| **Architecture** | U-Net, 5 levels, BatchNorm, transposed-conv upsampling, sigmoid output |
| **Input** | 1 × 512 × 512 float, car matte in [0, 1], framed as described in [Input framing](#input-framing) |
| **Output** | 1 × 512 × 512 float, shadow opacity in [0, 1] |
| **Framework** | PyTorch (ONNX export included) |

## Contents

- [Weights](#weights)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Input framing](#input-framing)
- [Compositing](#compositing)
- [Training data](#training-data)
- [Training](#training)
- [Evaluation](#evaluation)
- [Speed](#speed)
- [Intended use and limitations](#intended-use-and-limitations)
- [ONNX export](#onnx-export)
- [Repository layout](#repository-layout)
- [Version history](#version-history)
- [License](#license)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Weights

The v1 weights are in this repository:

```
pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt
```

The file is the training checkpoint, a `torch.save` dictionary. Inference only needs two of its keys:

- `model`: the state dict
- `model_kwargs`: the constructor arguments

The other keys (`optimizer`, `scheduler`, `scaler`, `epoch`, `metrics`, `config`) are only used to resume training.

```python
from model import ShadowUNet
model = ShadowUNet.from_checkpoint("pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt")  # eval mode, on CPU
```

The v2 weights are not distributed. The v3 and v3b weights will be released soon.

## Installation

Tested with Python 3.12 and PyTorch 2.10 (CUDA 12.8). A GPU is optional for inference.

```bash
pip install torch numpy pillow pyyaml requests onnx
```

| Package | Needed for |
|---|---|
| `torch`, `numpy`, `pillow` | everything |
| `pyyaml` | training |
| `requests` | `predict.py` with photos (background removal API) |
| `onnx` | `export_onnx.py` |

## Quick start

### From a transparent cut-out (Python)

Any RGBA cut-out of a car works. Its alpha channel is used as the matte.

```python
import numpy as np, torch
from PIL import Image
from model import ShadowUNet
from predict import predict_shadow, composite

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ShadowUNet.from_checkpoint("pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt").to(device)

cut = np.asarray(Image.open("car_cutout.png").convert("RGBA"))
alpha = cut[..., 3].astype(np.float32) / 255               # car matte in [0, 1]
shadow, _ = predict_shadow(model, alpha, device)           # (H, W) shadow opacity in [0, 1]
rgba, on_white = composite(cut, shadow, strength=1.0)

Image.fromarray(rgba).save("car_with_shadow.png")              # transparent background
Image.fromarray(on_white).save("car_with_shadow_white.png")    # white background
```

`predict_shadow` handles the framing for you. It works at any photo resolution and returns the shadow at the cut-out's size.

### From the command line

```bash
python predict.py car_cutout.png --model pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt
python predict.py photos_folder/ --model pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt --out predictions
```

- **Transparent cut-outs:** the alpha channel is the matte, so no API key is needed.
- **Ordinary photos:** the background is removed first with the [rembg.com](https://www.rembg.com) API, which needs a key in the `REMBG_API_KEY` environment variable or in `rembg_api_key.txt`. Never commit that file.

Each input gets its own folder, `<out>/<name>/`, containing:

| File | Content |
|---|---|
| `<name>_cutout.png` | cut-out car (RGBA) |
| `<name>_mask.png` | car matte, the model's input |
| `<name>_shadow.png` | predicted shadow, 16-bit, same size as the cut-out |
| `<name>_composite_transparent.png` | car + shadow on a transparent background |
| `<name>_composite_white.png` | car + shadow on white |
| `<name>_view.jpg` | side by side: photo, matte, shadow, composite |

Options:

| Option | Default | Effect |
|---|---|---|
| `--model PATH` | newest `best.pt` under `pretrained/` or `runs/` | checkpoint to use |
| `--strength X` | 1.0 | multiplies the shadow opacity (0.7 gives a lighter shadow) |
| `--pad X` | 0 | adds an empty border of X × the image size, so a car that touches the image edge has room for its shadow |
| `--car-size PX` | 180 | car size in the 512 frame (see [Input framing](#input-framing)) |
| `--debug` | off | also saves the model's 512 × 512 input and output |

## Input framing

The model was trained on one fixed camera framing, so calling it on raw resized images gives poor results. In the 512 × 512 input frame:

- **Car size:** √(bbox width × bbox height) of the car must be **180 px**.
- **Car position:** the centre of the car's bounding box must be at **(x, y) = (256, 268)**.

`predict.predict_shadow` does this for you:

1. Find the matte's bounding box (threshold 0.5).
2. Cut the matching square window out of the full-resolution matte.
3. Resize it to 512 with antialiasing.
4. Run the model.
5. Resize the 512 output back and paste it into the photo's coordinates.

Shadow detail is therefore limited to the 512 frame, where the car is 180 px across. On large photos the shadow is upsampled. This is fine for the soft spread, but the thin contact line under the tyres is softer than at native resolution.

Using the model directly:

```python
x = framed_matte[None, None]              # torch.float32, (1, 1, 512, 512), values in [0, 1]
with torch.no_grad():
    shadow = model(x)                     # (1, 1, 512, 512), sigmoid already applied
```

## Compositing

The shadow is a black layer whose alpha is the predicted opacity `s`, placed under the car (colour `rgb`, alpha `a`):

```
out_alpha = a + s · (1 − a)
out_rgb   = rgb · a / out_alpha
```

On a solid background, use `background · (1 − a) · (1 − s) + rgb · a`. `predict.composite` returns both the transparent and the white-background versions.

## Training data

The training data is not included in this repository. All versions were trained on synthetic studio renders, as pairs of a car matte (input) and its shadow matte (target):

| | v1 | v2 | v3 |
|---|---|---|---|
| Pairs | 420 | 2,040 | 6,120: v2's 2,040 far views + 4,080 close-up views |
| Description | [`dataset_512_v1/README.md`](dataset_512_v1/README.md) | [`dataset_512/README.md`](dataset_512/README.md) | v2's data, plus the close-up views described below |

- **Cars:** car 3D models. In v2 and v3 the body types are hatchbacks, sedans, estates, coupés and sports cars, a pickup, a van, a microbus, a minivan, and small and large SUVs.
- **Views (v1, v2):** azimuths every 30° and camera elevations of 10°, 20°, 30°, 45° and 60°, with a 50 mm lens at about 11 m. Seen from that far, the car shows almost no perspective.
- **Close-up views (added in v3):** placed like a photographer would place the camera.
  - **Distance:** 2.5, 4 or 7 m from the car, or 15 m with a telephoto lens.
  - **Height:** 0.8, 1.4 or 2.2 m.
  - **Angles:** 12 azimuths per distance and height.
  - **Lens:** about 14–26 mm close up, 24–35 mm for normal shots and 73–118 mm telephoto. Each view is framed exactly as `predict.py` frames a photo (see [Input framing](#input-framing)).
- **Studio:** every image uses the same studio. A large overhead soft box casts the only floor shadow.
- **Normalisation:** every car is scaled to 4.5 m long × 1.6 m tall. In the far views the camera distance depends only on the elevation, so every car lands in the same place in the frame.
- **Input:** the car matte. In v1 and v2 it is always produced by the rembg.com API from the rendered car on white. In v2's data these mattes average IoU 0.992 against the exact silhouette, which is the kind of matte the model meets on real photos. In v3's close-up views, 30 % of the mattes come from the rembg.com API and 70 % are the exact rendered silhouette.
- **Target:** the 16-bit shadow matte, including the part hidden under the car.

## Training

You can train on your own data laid out as described in the dataset READMEs:

```bash
python train.py --config config_v1.yaml   # v1 architecture (1.94M parameters)
python train.py --config config_v2.yaml   # v2 architecture (4.37M parameters)
python train.py --config config_v3.yaml   # v3: v2 architecture, far + close-up views
```

Training writes `<out_dir>/<timestamp>_val-<cars>/` with:
- `config.yaml` and `metrics.csv`
- `last.pt`, and `best.pt` (lowest validation MAE outside the car)
- `previews/epoch_XXXX.png` (columns: input | target | prediction | error × 5)

The whole dataset is preloaded onto the GPU, and augmentation runs there in batches. The versions differ only in the rows marked v1 / v2 / v3:

| Setting | Value |
|---|---|
| Split (by car) | whole cars are held out, never single images. v1: 360 training and 60 held-out pairs. v2: 1,740 training and 300 held-out pairs. v3: the same cars as v2, 5,220 training and 900 held-out pairs |
| Epochs | v1: the released weights are from epoch 209 of a 400-epoch schedule. v2: 250, released weights from epoch 152. v3: 250, best weights from epoch 208 |
| Batch | 8 |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4, gradient clipping 1.0 |
| Schedule | 5 warmup epochs, then cosine decay to 1e-5 |
| Precision | fp16 mixed precision |
| Loss | L1 weighted by (1 + 4 · target), against collapse to an all-zero output, + L1 on image gradients (weight 1) |
| Augmentation (train only) | horizontal flip 0.5, scale 0.85–1.15, translation ±5%, rotation ±2°, applied identically to input and target; matte noise on the input only (p = 0.15) |
| Time per epoch (one RTX 3080 Ti) | v1: ~3 s. v2: ~19 s. v3: ~57 s |

The matte noise imitates background-removal errors on real photos: a light blur, a sub-pixel to 2 px erode or dilate, edge noise, and a few small holes or specks along the edge.

Other options:

```bash
python train.py --config config_v2.yaml --val-cars car7 car10   # hold out other cars
python train.py --config config_v2.yaml --val-cars              # train on all cars
python train.py --resume <run>/last.pt --epochs 300             # continue or extend a run
```

## Evaluation

All versions are scored on the same held-out cars, which none of them saw during training: a pickup, a sedan, an estate, a small 4×4 and a big SUV. There is no augmentation. Errors are in opacity units (0 = no shadow, 1 = full shadow), averaged over all pixels of the region.

**Far views** (300 images, the v2 camera setup):

| Metric | Region | v1 (open) | v2 | v3 (coming soon) |
|---|---|---|---|---|
| MAE | whole image | 0.0119 | 0.0061 | 0.0064 |
| **MAE outside the car** | where the input matte < 0.5, i.e. the shadow you see after compositing | **0.0058** | **0.0033** | **0.0036** |
| MAE on shadow pixels | where the target > 0.05 | 0.0671 | 0.0321 | 0.0330 |

**Close-up views** (600 images, the v3 camera setup, closer to how real photos are taken):

| Metric | Region | v1 (open) | v2 | v3 (coming soon) |
|---|---|---|---|---|
| MAE | whole image | 0.0216 | 0.0182 | 0.0056 |
| **MAE outside the car** | where the input matte < 0.5 | **0.0114** | **0.0098** | **0.0045** |
| MAE on shadow pixels | where the target > 0.05 | 0.1265 | 0.1074 | 0.0413 |

v3 is 2.2–3.3× more accurate than v2 on close-up views and slightly behind it on far views (0.0036 vs 0.0033 outside the car).

## Speed

One 512 × 512 frame with batch size 1, model only:

| Device | v1 | v2 |
|---|---|---|
| RTX 3080 Ti, fp32 | 4.5 ms | 5.8 ms |
| RTX 3080 Ti, fp16 autocast | 5.1 ms | 4.1 ms |
| CPU (12 threads), fp32 | 102 ms | 200 ms |

v3 has the same architecture as v2, so it runs at v2's speed.

In a full `predict.py` run, framing, resizing and compositing on the CPU add tens of milliseconds, depending on the photo's size.

## Intended use and limitations

**Intended use:** adding a soft, neutral studio floor shadow under cut-out cars, for example for vehicle listings and product images.

**Limitations:**

- **One lighting style:** the model reproduces a single soft overhead studio light. It cannot match the lighting of a particular scene or cast directional shadows.
- **Cars only, alone in the matte:** the input should contain only the car. Other objects in the matte are treated as part of the car.
- **Synthetic training set:** a limited number of car shapes, all normalised to the same length and height. Vehicles far from those shapes are outside the training distribution.
- **Camera:** v1 and v2 were trained on far views only, so close-up photos with strong perspective are less accurate. v3 adds close-up views (see [Evaluation](#evaluation)).
- **Resolution:** shadow detail is limited to the 512 frame (see [Input framing](#input-framing)).

## ONNX export

```bash
python export_onnx.py pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt shadownet_v1.onnx
```

The ONNX graph has input `matte` and output `shadow`, both float32 `[batch, 1, 512, 512]`, with a dynamic batch dimension and opset 17. The sigmoid is already applied. The framing described in [Input framing](#input-framing) still has to be done by the caller.

## Repository layout

```
model.py                ShadowUNet and checkpoint loading
train.py                training (config-driven, GPU-side augmentation)
config_v1.yaml          v1 configuration (1.94M parameters)
config_v2.yaml          v2 configuration (4.37M parameters)
config_v3.yaml          v3 configuration (v2 architecture, far + close-up views)
predict.py              photo or cut-out → shadow and composites
export_onnx.py          ONNX export
dataset_512_v1/README.md, dataset_512/README.md
                        training data descriptions (data not included)
assets/                 README images
pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt
                        v1 weights (open)
```

## Version history

| Version | Availability | Data | Parameters | MAE outside the car, far views (held-out cars) | MAE outside the car, close-up views (held-out cars) |
|---|---|---|---|---|---|
| v3 | coming soon | 6,120 pairs (far + close-up views) | 4.37M | 0.0036 | 0.0045 |
| v2 | not distributed | 2,040 pairs | 4.37M | 0.0033 | 0.0098 |
| v1 | open weights, Apache-2.0 | 420 pairs | 1.94M | 0.0058 | 0.0114 |

## License

- **Code and ShadowNet v1 weights:** Apache License 2.0, see [LICENSE](LICENSE).
- **ShadowNet v2 weights and the training data:** not distributed in this repository.
- **ShadowNet v3 and v3b weights:** to be released soon.

## Citation

```bibtex
@misc{shadownet2026,
  title  = {ShadowNet: car ground shadows from a cut-out matte},
  author = {Marwen Trabelsi: marwen.projob@gmail.com},
  year   = {2026},
  note   = {Open weights: ShadowNet v1}
}
```

## Acknowledgements

- [rembg.com](https://www.rembg.com) produced the input mattes.
