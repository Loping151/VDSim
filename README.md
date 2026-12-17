<div align="center">

# VDSim: Visually Realistic Tissue Deformation Simulation from Monocular Surgical Videos

**IEEE Transactions on Medical Imaging, 2026**

[Kailing Wang](https://wangkailing151.com), [Chen Yang](https://chensjtu.github.io/), Keyang Zhao, [Xiaokang Yang](https://english.seiee.sjtu.edu.cn/english/detail/842_802.htm), [Wei Shen](https://shenwei1231.github.io/)

Shanghai Jiao Tong University · Zhongshan Hospital, Fudan University

[![Paper](https://img.shields.io/badge/Paper-IEEE%20TMI-0b5cad?style=for-the-badge)](https://doi.org/10.1109/TMI.2026.3760776)
[![Project Page](https://img.shields.io/badge/Project-Page-2f8f5b?style=for-the-badge)](https://loping151.github.io/vdsim/)
[![Interactive Demo](https://img.shields.io/badge/Demo-in%20your%20browser-c4622d?style=for-the-badge)](https://loping151.github.io/vdsim/#try)
[![License](https://img.shields.io/badge/License-non--commercial-6e6e6e?style=for-the-badge)](LICENSE)

<img src="assets/demo.webp" width="768" alt="Input videos, simulations along the input instrument trajectories, and new interactions">

<sub>From a monocular surgical video (left), VDSim builds a simulation that replays the observed instrument motion (middle) and answers new interactions with the estimated tissue parameters (right). The blue dot marks the instrument contact.</sub>

</div>

## Overview

<p align="center"><img src="assets/overview.webp" width="520" alt="VDSim overview"></p>

VDSim builds a physics-based simulation of the tissue directly from a monocular surgical video and one bounding-box prompt on the first frame.

- **Simulation environment.** A canonical scene of 3D Gaussians with a deformation field is reconstructed in several stages, with trajectory and geometry regularization. Depth-guided surface thickening then turns the reconstructed surface into a volume for MPM.
- **Video-guided parameter estimation.** A visco-elastic model is simulated with differentiable MPM along the tracked instrument trajectory. Young's modulus, Poisson's ratio, the viscosity coefficient and the relaxation parameter of every particle are fitted to the video.

<p align="center"><img src="assets/estimation.webp" width="820" alt="Video-guided physical parameter estimation"></p>

## Installation

Two conda environments (Python 3.11) are used, since the two stages build different Gaussian rasterizers.

```bash
# reconstruction
pip install torch torchvision -r reconstruction/requirements.txt
pip install reconstruction/submodules/depth-diff-gaussian-rasterization reconstruction/submodules/simple-knn

# simulation (also install pytorch3d for your torch / CUDA version)
pip install torch torchvision -r simulation/requirements.txt
pip install simulation/gaussian-splatting/submodules/diff-gaussian-rasterization simulation/gaussian-splatting/submodules/simple-knn
```

## Data

The example is the `pulling_soft_tissues` clip of [EndoNeRF](https://github.com/med-air/EndoNeRF):

```
<data>/endonerf/pulling_soft_tissues/
├── images/              frames
├── images_mae/          frames with the instruments inpainted
├── masks_refined/       instrument masks
├── depth_any_matched/   depth maps
└── poses_bounds.npy
```

See [docs/data.md](docs/data.md) for how these are produced and [docs/trajectory.md](docs/trajectory.md) for the instrument trajectory.

## Usage

```bash
D=<data>/endonerf/pulling_soft_tissues

# 1. reconstruct the canonical 3D Gaussians
cd reconstruction
python train.py -s $D --expname endonerf/pulling --configs arguments/endonerf/pulling.py \
    --enable_geo_loss --enable_traj_loss

# 2. thicken the surface and bring the trajectory into the simulation domain
cd ../simulation
M=../reconstruction/output/endonerf/pulling
python -m preprocess.preprocess_gs -i $M
python -m preprocess.surface_filling -i $M/point_cloud/iteration_5001/point_cloud.ply \
    -d $D/depth_any_matched/000000.png
python -m preprocess.transform_traj --model $M --traj assets/pulling_traj.npy \
    --output assets/pulling_traj_transformed.npy

# 3. estimate the physical parameters from the video and render the simulation
python gs_simulation.py --model_path $M --config configs/pulling.py --output_path output/pulling \
    --exp_name vdsim --white_bg --video_path $D --video_start 25

# 4. evaluate against the video
python eval_sim.py --gt $D --render output/pulling/vdsim
```

The estimated parameters are saved to `output/pulling/vdsim/params/`. Pass them to `gs_simulation.py` with `--load_param` to simulate new interactions without estimating again.

## Citation

```bibtex
@article{wang2024vdsim,
  title   = {Visually Realistic Tissue Deformation Simulation from Monocular Surgical Videos},
  author  = {Wang, Kailing and Yang, Chen and Zhao, Keyang and Yang, Xiaokang and Shen, Wei},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026},
  doi     = {10.1109/TMI.2026.3760776}
}
```

## Acknowledgements and license

This code builds on [EndoGaussian](https://github.com/yifliu3/EndoGaussian), [PhysGaussian](https://github.com/XPandora/PhysGaussian), [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [warp-mpm](https://github.com/zeshunzong/warp-mpm). It is released for non-commercial research use only; see [LICENSE](LICENSE).
