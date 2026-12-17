# Data preparation

Each scene is a directory whose path contains `endonerf` (or `stir`):

```
pulling_soft_tissues/
├── images/              input frames (RGB, 640x512, 000000.png ...)
├── images_mae/          frames with the instruments inpainted
├── masks_refined/       instrument masks (white = instrument)
├── depth_any_matched/   depth maps (8-bit PNG)
└── poses_bounds.npy     camera poses (EndoNeRF format; static camera)
```

`images/`, `poses_bounds.npy` and the stereo depth `depth/` come with
[EndoNeRF](https://github.com/med-air/EndoNeRF). The other folders are produced as follows.

Which folder is used where:

| folder | used by |
|---|---|
| `images_mae/` | reconstruction (RGB supervision) |
| `masks_refined/` | reconstruction, parameter estimation (L_v is computed outside the masks), evaluation |
| `depth_any_matched/` | reconstruction (depth supervision), surface thickening (first frame), evaluation |
| `images/` | parameter estimation (L_v), evaluation |

## 1. Instrument masks: `masks_refined/`

Segment the instruments with SAM in a semi-automatic manner: give bounding-box prompts on the first
frame and propagate the masks through the sequence (e.g. with the video predictor of SAM 2 / SAM 3).
Save one binary PNG per frame with the same file names as `images/`.

## 2. Instrument inpainting: `images_mae/`

Inpaint the masked instrument regions with [E2FGVI](https://github.com/MCG-NKU/E2FGVI) using
`images/` and `masks_refined/`. Save one PNG per frame with the same file names.

## 3. Depth: `depth_any_matched/`

1. Estimate relative depth on `images_mae/` with the surgical Depth-Anything model of
   [Budd et al.](https://github.com/charliebudd/transferring-relative-monocular-depth-to-surgical-vision)
   (`load_model("depthanything", "depthanything-sup-temp.pt")`), and save it as 8-bit PNG
   (`depth_estm/`, bright = far).
2. For EndoNeRF, align each frame to the stereo depth `depth/` of the dataset: with
   `d = 255 - depth_estm`, solve `alpha, beta = argmin || alpha * d + beta - depth ||^2` over the
   pixels with valid stereo depth (least squares), and save `alpha * d + beta` as 8-bit PNG to
   `depth_any_matched/`.

The reconstruction, the thickening and the evaluation all read `depth_any_matched/`.

## Camera

The EndoNeRF intrinsics (fx = fy = 569.47, cx = 320, cy = 256, 640x512) are used by
`preprocess/preprocess_gs.py`, `preprocess/surface_filling.py` (arguments `--fx --fy --cx --cy`),
`gs_simulation.py` (`FOVX`, `FOVY`) and `eval_sim.py`. Change them for other data.
