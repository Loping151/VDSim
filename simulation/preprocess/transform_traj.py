"""Convert a tracked trajectory from scene coordinates to the normalized simulation domain.

    python -m preprocess.transform_traj --model <model_dir> --traj assets/pulling_traj.npy \
        --output assets/pulling_traj_transformed.npy

The normalization is computed from the thickened point cloud (largest iteration in
<model_dir>/point_cloud): the scene bounding box is centred at (1, 1, 1) and scaled so
that its longest side has length 1.
"""
import argparse
import os

import numpy as np
import open3d as o3d
import torch


def find_max_iteration(model_dir):
    its = [int(d.split("_")[-1]) for d in os.listdir(os.path.join(model_dir, "point_cloud"))
           if d.startswith("iteration_")]
    return max(its)


def normalization(ply_path):
    points = np.asarray(o3d.io.read_point_cloud(ply_path).points)
    pos = torch.tensor(points, dtype=torch.float32)
    min_pos = torch.min(pos, 0)[0]
    max_pos = torch.max(pos, 0)[0]
    scale = 1.0 / torch.max(max_pos - min_pos)
    mean = (min_pos + max_pos) / 2.0
    return scale.numpy(), mean.numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model directory (thickened, e.g. iteration_5002).")
    parser.add_argument("--traj", required=True, help="(T, 3) trajectory in scene coordinates, one point per frame.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    it = find_max_iteration(args.model)
    ply = os.path.join(args.model, "point_cloud", f"iteration_{it}", "point_cloud.ply")
    scale, mean = normalization(ply)
    traj = np.load(args.traj)
    out = (traj - mean) * scale + np.array([1.0, 1.0, 1.0])
    np.save(args.output, out)
    print(f"Normalized with {ply}: scale={scale:.6g}, mean={mean}. Saved {out.shape} to {args.output}")
