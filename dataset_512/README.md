# Car shadow dataset (512 × 512), handoff for U-Net training

This folder is the training set for a **1.96M-parameter U-Net** that predicts a car's ground shadow from the car's cut-out matte.

## The task in one line

**Input:** the car matte from rembg (`*_rembg.png`) → **Output:** the shadow matte (`*_mask.png`)

**Train only on these two files per sample.** The other files in each folder (`_rgb`, `_shadow`, `_comp`) are by-products of rendering. They are here for inspection and debugging, **not as training inputs or targets**.

Why the input is the rembg matte and not the rendered alpha: at inference time the model will get a matte that rembg produced from a real photo. Training on rembg mattes means the model sees the same kind of edges and errors it will meet in production.

---

## Size

- **2,040 samples** = 34 cars × 12 azimuths × 5 elevations
- Every image is **512 × 512**, square, rendered natively at that size (nothing was resized or stretched).
- All 2,040 samples are listed in `pairs.csv`.

### The 34 cars

The 3D models are in `../car1.glb` … `../car34.glb`. Names and prompts are in `../cars_manifest.json`.

| Files | Type | Cars |
|---|---|---|
| car1–car7 | mixed (first batch, mostly untextured grey) | Jaguar I-PACE, Fiat 500, Ferrari LaFerrari, VW hatchback, Mercedes Sprinter van, Mercedes G-Class, Ford F-150 SuperCrew pickup |
| car8–car20 | mixed body styles (textured) | Porsche 911, Toyota Land Cruiser, Tesla Model 3, Mini Cooper, Ford Mustang GT, Audi RS6 Avant, Mazda MX-5 (roof open), VW Type 2 microbus, Corvette C8, Citroën 2CV, BMW 3 Series sedan, Smart Fortwo, Honda Odyssey minivan |
| car21–car28 | estates / station wagons | BMW 3 Series Touring, BMW 5 Series Touring, Mercedes C-Class Estate, Mercedes E-Class Estate, Audi A4 Avant, Audi A6 Avant, Opel Astra Sports Tourer, Opel Insignia Sports Tourer |
| car29–car31 | small 4×4 SUVs | Suzuki Jimny, Dacia Duster, Jeep Renegade |
| car32–car34 | big SUVs | BMW X7, Mercedes GLS, Chevrolet Tahoe |

car1–7 come from an earlier source; car8–34 have colour textures, which makes the rembg inputs more varied.

## Folder layout

```
dataset_512/
├── README.md          ← this file
├── pairs.csv          ← one row per training sample (use this as the index)
├── render_log.txt     ← Blender render log
├── car1/
│   ├── car1_meta.json
│   ├── car1_az000_el10_rembg.png    ← INPUT
│   ├── car1_az000_el10_mask.png     ← TARGET
│   ├── car1_az000_el10_rgb.png      (not for training)
│   ├── car1_az000_el10_shadow.png   (not for training)
│   ├── car1_az000_el10_comp.png     (not for training)
│   └── ... 60 views × 5 files
├── car2/ … car34/     ← same structure
```

## File naming

```
<car>_az<AAA>_el<EE>_<type>.png
```

| Part | Meaning | Values |
|---|---|---|
| `<car>` | source 3D model (`car1.glb` … `car34.glb`) | `car1` … `car34` |
| `az<AAA>` | camera azimuth in degrees, 3 digits | `000, 030, 060, … 330` (12 values) |
| `el<EE>` | camera elevation above the ground in degrees, 2 digits | `10, 20, 30, 45, 60` (5 values) |
| `<type>` | what the image contains | see the next table |

**Azimuth convention:** `az000` = camera directly in front of the car. Azimuth increases counter-clockwise seen from above, so `az090` shows the car's left side with the front pointing left in the image, `az180` is straight behind the car, and `az270` shows the right side.

### Image types

| Suffix | Use | Format | Content |
|---|---|---|---|
| `_rembg.png` | **INPUT** | 8-bit grayscale (`L`), 0–255 | Car matte returned by the rembg.com API (`mask=true`) for the `_comp` image placed on white. 255 = car, 0 = background. The shadow is **not** included. |
| `_mask.png` | **TARGET** | **16-bit grayscale** (`I;16`), 0–65535 | Shadow matte. 0 = no shadow, 65535 = full shadow. It covers the **whole** shadow, including the part under the car that the car hides in a photo. |
| `_rgb.png` | not for training | 8-bit RGBA | Rendered car only, transparent background, no shadow. Its alpha is the exact ground-truth car silhouette. |
| `_shadow.png` | not for training | 16-bit RGBA | Shadow only: black RGB, with alpha = shadow strength. `_mask.png` is this alpha saved as grayscale. |
| `_comp.png` | not for training | 8-bit RGBA | `_rgb` composited over `_shadow`: what the final cut-out with shadow looks like. This is the image that was sent to rembg (placed on white first). |

### Loading the two training files correctly

`_mask.png` is **16-bit**. Many loaders silently convert it to 8-bit or clip it, so load it explicitly:

```python
import numpy as np
from PIL import Image
import cv2

x = np.asarray(Image.open("car1/car1_az000_el10_rembg.png"), dtype=np.float32) / 255.0     # (512,512) in [0,1]
y = cv2.imread("car1/car1_az000_el10_mask.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0  # (512,512) in [0,1]
# or with PIL: y = np.asarray(Image.open(path), dtype=np.uint16).astype(np.float32) / 65535.0
assert x.shape == y.shape == (512, 512)
```

Both tensors are single-channel, 1 × 512 × 512, with values in [0, 1].

## `pairs.csv`

Paths are relative to this folder.

| Column | Meaning |
|---|---|
| `car` | `car1` … `car34` |
| `azimuth` | degrees, 0–330 |
| `elevation` | degrees, 10/20/30/45/60 |
| `input_car_matte` | path to `_rembg.png`: **model input** |
| `target_shadow_matte` | path to `_mask.png`: **model target** |
| `rgb`, `comp` | reference images, do not train on them |

## `carN_meta.json`

Per-car render metadata:
- `car_dims` in metres
- camera distance for each elevation
- camera target, lens (50 mm), sensor (36 mm) and resolution
- for every view: the exact camera location and rotation and the files written

---

## How the data was made (so you know what is constant)

- **Renderer:** Blender 5.3, Cycles, 256 samples (adaptive) with denoising, on the GPU.
- **Same studio for every image:**
  - one large overhead soft box (≈ 12 × 20 m area light, 9 m up), which is the only light that casts the floor shadow
  - four large fill lights that cast no shadows
  - a uniform white ambient light from the whole sky
  - the floor is a Cycles shadow catcher
- **Every car is normalised to exactly 4.5 m long × 1.6 m tall,** centred on the origin with its wheels on the floor. Height was matched by scaling the Z axis separately, so tall vehicles such as car6 are squashed and low ones are stretched up. Width keeps each car's own proportion, from 1.87 to 2.56 m. Consequence: the silhouette differences between body types are reduced. Big SUVs (car32–34) end up close to estates, and short cars (Smart car19, Jimny car29, Fiat car2) are stretched to 4.5 m.
- **Camera:** looks at (0, 0, 0.8 m) with a 50 mm lens. The camera distance depends only on the elevation and is identical for every car: 10° → 11.353 m, 20° → 11.418, 30° → 11.43, 45° → 11.48, 60° → 11.587. So a given `az/el` puts every car in exactly the same place in the frame.
- **How the shadow was isolated:** in the shadow pass the car is invisible to the camera but still blocks light, so only the shadow is recorded. In the car pass the floor is invisible to the camera, so no shadow appears on the car image.
- **Quality of the rembg mattes:** compared with the exact rendered silhouette (`_rgb` alpha), the overlap (IoU) averages **0.992** and is never below **0.966** (worst: `car19_az150_el60`). No matte is below 0.95, and none include the shadow.

## Things to know before training

1. **Split by car, not by image.** The 60 views of one car are highly correlated. Hold out whole cars, ideally one from each body type. A suggested split: **validation = car7 (pickup), car10 (sedan), car24 (estate), car30 (small 4×4), car33 (big SUV)**, which is 300 samples; **train = the other 29 cars**, which is 1,740 samples. A random per-image split would give an inflated validation score.
2. **The dataset is still modest (2,040 pairs, 34 shapes), so use this augmentation config:**

   ```yaml
   augmentation:
     horizontal_flip_probability: 0.5
     vertical_flip_probability: 0.0
     scale_range: [0.85, 1.15]
     translation_range: [-0.05, 0.05]
     rotation_range: [-2, 2]
     matte_noise_probability: 0.15
   ```

   How to apply each setting:
   - **Geometric transforms (flip, scale, translation, rotation): one random transform per sample, applied identically to the input and the target.** Otherwise the shadow no longer lines up with the car.
   - `horizontal_flip_probability: 0.5`: the studio is mirror-symmetric across the car's centre line (x = 0), so a flipped `azθ` image is **exactly** the mirrored car seen from `az(360−θ)`. That makes the flip physically correct at every azimuth. The gain is modest, though: cars are nearly symmetric and the opposite azimuth is already in the dataset, so flipped samples are close to existing ones. It is kept because it is free, never wrong, and adds a little variety (asymmetric details, combined with the other transforms).
   - `vertical_flip_probability: 0.0`: never flip vertically. The ground is always at the bottom of the image.
   - `scale_range: [0.85, 1.15]`: uniform zoom about the image centre, keeping the aspect ratio. Never scale x and y independently.
   - `translation_range: [-0.05, 0.05]`: shift as a fraction of the image size (±25 px at 512), independently in x and y.
   - `rotation_range: [-2, 2]`: degrees, about the image centre. Keep it this small, because the ground plane must stay horizontal.
   - **Resampling:** use bilinear interpolation for both images. Fill areas uncovered by the transform with 0 (no car, no shadow). Do the target's maths in float, so its 16-bit precision is kept.
   - `matte_noise_probability: 0.15`: **input only, never the target.** With 15% probability, perturb the rembg matte to imitate rembg errors on real photos. For example, apply a light blur or a small erode/dilate (1–3 px) to the edge, add a little noise along the edges, or remove a few small pixel blobs. Keep it subtle: the clean mattes already overlap the true silhouette at IoU ≥ 0.966.
   - Apply augmentation to the **training split only**. Validation and test stay untouched.
3. **Faint shadow tail at the border:** with this very soft light, up to about 4.7% shadow (≈ 0.047) reaches the image edge in some low-elevation views, so the outermost tail is cropped by the frame. Optionally treat target values below about 0.05 as 0.
4. **The shadow under the car is part of the target.** At compositing time the car covers that region, so you may want to weight the loss lower inside the input matte, or compute it only outside the car. The default (plain loss over the whole image) is still fine.
5. **Suggested setup for the 1.96M-param U-Net:** 1 input channel → 1 output channel with a sigmoid, loss = L1 (optionally + SSIM or gradient loss for the soft edges), input at 512 × 512 or random 512 crops of padded images. Most pixels are 0, so watch for the model collapsing to an all-zero output early on. An L1 loss weighted toward shadow pixels helps.
6. **Only one lighting setup:** the model learns this studio's shadow style (soft, overhead, remove.bg-like), which is the intended look.

## Regenerating or extending

- Render script: `../studio/render_dataset.py`. Run it with `blender -b --factory-startup -P render_dataset.py -- <car.glb> <out_root>`.
- rembg script: `../studio/rembg_mattes.py`. Run it with `python rembg_mattes.py <dataset_dir>`. It needs an API key in `REMBG_API_KEY` or in `rembg_api_key.txt`. **Never commit or share that key file.**
- New cars: add a new `.glb` model. Each new `.glb` adds 60 samples. All scripts skip files that already exist.
- A 1024 × 1024 version of the same views is in `../dataset/`. Those cars are 4.5 m long but keep their **real heights**, so that set is not interchangeable with this one. It only contains car1–car7.
