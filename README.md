# ShadowNet v2: car ground shadows from a cut-out matte

ShadowNet is a small U-Net (4.37M parameters) that predicts the soft studio ground shadow of a car from the car's cut-out matte. Put the cut-out car over the predicted shadow and it sits on the floor instead of floating.

```
car photo ──background removal──► car matte ──ShadowNet──► shadow matte
                                  cut-out car over the shadow ──► composite
```

![Before and after: cut-out cars without and with the predicted ShadowNet shadow](assets/before_after.jpg)

*These are synthetic renders of the 5 validation cars, which were held out from training. They are not real photos. **Before:** the cut-out car on white. **After:** the same cut-out over the predicted shadow.*

**Inference examples on real photos**

![Inference examples on real photos: the original photo, then the cut-out car with its predicted shadow on white](assets/inference_examples.jpg)

*These real images were run through `predict.py`: the rembg.com API removes the background, then ShadowNet v2 predicts the shadow. The blue VW was already a cut-out touching the image edges, so it was run with `--pad 0.2` to give its shadow room. **Before:** the original image. **After:** the output on white.*

| | |
|---|---|
| **Task** | car matte → ground shadow matte (image-to-image) |
| **Architecture** | U-Net, 5 levels, channels 24-48-96-192-384, BatchNorm, transposed-conv upsampling, sigmoid output |
| **Parameters** | 4,367,641 (17.5 MB of fp32 weights) |
| **Input** | 1 × 512 × 512 float, car matte in [0, 1], framed as described in [Input framing](#input-framing) |
| **Output** | 1 × 512 × 512 float, shadow opacity in [0, 1] |
| **Training data** | 2,040 synthetic studio renders of 34 cars |
| **Framework** | PyTorch (ONNX export included) |
| **Weights** | `pretrained/shadownet_v2.pt` |
| **License** | [Apache-2.0](LICENSE) |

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

The weights file is not tracked in git. Place it at:

```
pretrained/shadownet_v2.pt
```

<!-- TODO: add the download link for shadownet_v2.pt -->

The checkpoint is a `torch.save` dictionary. Inference only needs two of its keys:

- `model`: the state dict
- `model_kwargs`: the constructor arguments

The other keys (`optimizer`, `scheduler`, `scaler`, `epoch`, `metrics`, `config`) are only used to resume training.

```python
from model import ShadowUNet
model = ShadowUNet.from_checkpoint("pretrained/shadownet_v2.pt")  # eval mode, on CPU
```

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
model = ShadowUNet.from_checkpoint("pretrained/shadownet_v2.pt").to(device)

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
python predict.py car_cutout.png --model pretrained/shadownet_v2.pt
python predict.py photos_folder/ --model pretrained/shadownet_v2.pt --out predictions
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

The model was trained on 2,040 synthetic samples, described in full in [`dataset_512/README.md`](dataset_512/README.md). The images themselves are not included in this repository.

- **Cars:** 34 car 3D models. Body types are hatchbacks, sedans, estates, coupés and sports cars, a pickup, a van, a microbus, a minivan, and small and large SUVs.
- **Views:** 12 azimuths (every 30°) × 5 camera elevations (10°, 20°, 30°, 45°, 60°) per car.
- **Rendering:** Blender Cycles, in one studio. A large overhead soft box casts the only floor shadow.
- **Normalisation:** every car is scaled to 4.5 m long × 1.6 m tall, and the camera distance depends only on the elevation. Every car therefore lands in the same place in the frame.
- **Input:** the car matte produced by the rembg.com API from the rendered car on white. These mattes average IoU 0.992 against the exact silhouette, which is the kind of matte the model meets on real photos.
- **Target:** the 16-bit shadow matte, including the part hidden under the car.

## Training

```bash
python train.py --config config_v2.yaml
```

Training writes `pretrained/v2/<timestamp>_val-<cars>/` with:
- `config.yaml` and `metrics.csv`
- `last.pt`, and `best.pt` (lowest validation MAE outside the car)
- `previews/epoch_XXXX.png` (columns: input | target | prediction | error × 5)

The whole dataset is preloaded onto the GPU, and augmentation runs there in batches.

| Setting | Value |
|---|---|
| Split | by car: 29 cars (1,740 samples) for training, 5 held-out cars (300 samples) for validation |
| Epochs / batch | 250 / 8 |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4, gradient clipping 1.0 |
| Schedule | 5 warmup epochs, then cosine decay to 1e-5 |
| Precision | fp16 mixed precision |
| Loss | L1 weighted by (1 + 4 · target), against collapse to an all-zero output, + L1 on image gradients (weight 1) |
| Augmentation (train only) | horizontal flip 0.5, scale 0.85–1.15, translation ±5%, rotation ±2°, applied identically to input and target; matte noise on the input only (p = 0.15) |
| Time | ~19 s per epoch, ~80 min in total on one RTX 3080 Ti |

The matte noise imitates background-removal errors on real photos: a light blur, a sub-pixel to 2 px erode or dilate, edge noise, and a few small holes or specks along the edge.

Other options:

```bash
python train.py --config config_v2.yaml --val-cars car7 car10   # hold out other cars
python train.py --config config_v2.yaml --val-cars              # train on all 34 cars
python train.py --resume <run>/last.pt --epochs 300             # continue or extend a run
```

## Evaluation

The validation set is 5 held-out cars, one per body type: a pickup, a sedan, an estate, a small 4×4 and a big SUV. That is 300 images with no augmentation. Errors are in opacity units (0 = no shadow, 1 = full shadow), averaged over all pixels of the region. The released checkpoint is epoch 152, selected by MAE outside the car.

| Metric | Region | v2 |
|---|---|---|
| MAE | whole image | 0.0061 |
| **MAE outside the car** | where the input matte < 0.5, i.e. the shadow you see after compositing | **0.0033** |
| MAE on shadow pixels | where the target > 0.05 | 0.0321 |

## Speed

One 512 × 512 frame with batch size 1, model only:

| Device | Time |
|---|---|
| RTX 3080 Ti, fp32 | 5.8 ms |
| RTX 3080 Ti, fp16 autocast | 4.1 ms |
| CPU (12 threads), fp32 | 200 ms |

In a full `predict.py` run, framing, resizing and compositing on the CPU add tens of milliseconds, depending on the photo's size.

## Intended use and limitations

**Intended use:** adding a soft, neutral studio floor shadow under cut-out cars, for example for vehicle listings and product images.

**Limitations:**

- **One lighting style:** the model reproduces a single soft overhead studio light. It cannot match the lighting of a particular scene or cast directional shadows.
- **Cars only, alone in the matte:** the input should contain only the car. Other objects in the matte are treated as part of the car.
- **Synthetic training set:** 34 car shapes, all normalised to the same length and height. Vehicles far from those shapes are outside the training distribution.
- **Resolution:** shadow detail is limited to the 512 frame (see [Input framing](#input-framing)).

## ONNX export

```bash
python export_onnx.py pretrained/shadownet_v2.pt shadownet.onnx
```

The ONNX graph has input `matte` and output `shadow`, both float32 `[batch, 1, 512, 512]`, with a dynamic batch dimension and opset 17. The sigmoid is already applied. The framing described in [Input framing](#input-framing) still has to be done by the caller.

## Repository layout

```
model.py                ShadowUNet and checkpoint loading
train.py                training (config-driven, GPU-side augmentation)
config_v2.yaml          v2 configuration (this release)
config_v1.yaml          v1 configuration (7 cars, 1.94M parameters)
predict.py              photo or cut-out → shadow and composites
export_onnx.py          ONNX export
dataset_512/README.md   training data description (images not included)
assets/                 README images
pretrained/             weights (not in git)
```

## Version history

| Version | Data | Parameters | Validation |
|---|---|---|---|
| v2 | 34 cars, 2,040 samples | 4.37M | 5 held-out cars, MAE outside the car 0.0033 |
| v1 | 7 cars, 420 samples (`config_v1.yaml`) | 1.94M | 1 held-out car (car7), MAE outside the car 0.0038 |

v1 and v2 were validated on different held-out sets, so their numbers are not directly comparable.

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Citation

```bibtex
@misc{shadownet2026,
  title  = {ShadowNet: car ground shadows from a cut-out matte},
  author = {Marwen Trabelsi: marwen.projob@gmail.com},
  year   = {2026},
  note   = {Model weights v2}
}
```

## Acknowledgements

- [Blender](https://www.blender.org) (Cycles) rendered the training data.
- [rembg.com](https://www.rembg.com) produced the input mattes.
