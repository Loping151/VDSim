import argparse
import os, sys

sys.path.append("gaussian-splatting")

import torch

from scene.gaussian_model import GaussianModel
from utils.system_utils import searchForMaxIteration


def parse_args(description="Point Cloud Transformation"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--input', '-i', type=str, required=True, help='Path to the input point cloud file (e.g., .ply, .pcd, .xyz)')
    parser.add_argument('--sh', type=int, default=3)    
    parser.add_argument('--traj', default=None)
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args()

def load_checkpoint(model_path, sh_degree=3, iteration=-1):
    # Find checkpoint
    checkpt_dir = os.path.join(model_path, "point_cloud")
    if iteration == -1:
        iteration = searchForMaxIteration(checkpt_dir)
    checkpt_path = os.path.join(
        checkpt_dir, f"iteration_{iteration}", "point_cloud.ply"
    )

    # Load guassians
    gaussians = GaussianModel(sh_degree)
    gaussians.load_ply(checkpt_path)
    return gaussians, iteration