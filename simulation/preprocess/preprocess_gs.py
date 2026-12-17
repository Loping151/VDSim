import torch
import os
from .utils import parse_args, load_checkpoint
from .filter_frustum import point_in_camera_frustum, filter_gaussian

if __name__ == "__main__":
    args = parse_args(description="Preprocess point cloud - Filter only")

    gaussians, iteration = load_checkpoint(args.input, args.sh, 5000)

    print('Original: ', gaussians._xyz.shape[0])

    fx, fy = (569.46820041, 569.46820041)
    width, height = (640, 512)
    in_mask = point_in_camera_frustum(gaussians._xyz, fx, fy, width, height)
    gaussians = filter_gaussian(gaussians, in_mask)

    scale_mask = (torch.sum(gaussians._scaling, 1) < 1) & (torch.max(gaussians._scaling, 1).values / torch.min(gaussians._scaling, 1).values < 3)
    gaussians = filter_gaussian(gaussians, scale_mask)

    print('After filtering: ', gaussians._xyz.shape[0])

    # Save filtered result to iteration_5001
    gaussians.save_ply(os.path.join(args.input, f'point_cloud/iteration_{iteration+1}/point_cloud.ply'))
    print('Saved filtered point cloud to: ', os.path.join(args.input, f'point_cloud/iteration_{iteration+1}/point_cloud.ply'))