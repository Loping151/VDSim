import sys

sys.path.append("gaussian-splatting")

import torch
import os

# Gaussian splatting dependencies
from scene.gaussian_model import GaussianModel
from utils.system_utils import searchForMaxIteration
from .utils import parse_args, load_checkpoint

def point_in_camera_frustum(points_xyz, fx, fy, pixel_width, pixel_height):
    cx = pixel_width / 2.0  # Optical center x
    cy = pixel_height / 2.0  # Optical center y
    
    near = 0.1
    far = 1000.0
    
    
        
        
            
    x = points_xyz[:, 0]
    y = points_xyz[:, 1]
    z = points_xyz[:, 2]
    
    u = fx * x / z + cx
    v = fy * y / z + cy
    
    mask_u = torch.logical_and(u >= 0, u < pixel_width)
    mask_v = torch.logical_and(v >= 0, v < pixel_height)
    mask_z = torch.logical_and(z >= near, z <= far)
    mask = torch.logical_and(mask_u, mask_v)
    mask = torch.logical_and(mask, mask_z)
    
    return mask


def filter_gaussian(gaussian, mask):
    gaussian._xyz = gaussian._xyz[mask]
    gaussian._features_dc = gaussian._features_dc[mask]
    gaussian._features_rest = gaussian._features_rest[mask]
    gaussian._opacity = gaussian._opacity[mask]
    gaussian._scaling = gaussian._scaling[mask]
    gaussian._rotation = gaussian._rotation[mask]
    return gaussian

    
if __name__ == '__main__':    
    args = parse_args(description="Filter point cloud based on camera frustum")
    gaussians, iteration = load_checkpoint(args.input, args.sh)
    
    print('Original: ', gaussians._xyz.shape[0])
    
    fx, fy = (569.46820041, 569.46820041)
    width, height = (640, 512)
    in_mask = point_in_camera_frustum(gaussians._xyz, fx, fy, width, height)
    gaussians = filter_gaussian(gaussians, in_mask)
    
    
    scale_mask = (torch.sum(gaussians._scaling, 1) < 1)
    gaussians = filter_gaussian(gaussians, scale_mask)
    
    print('Left: ', gaussians._xyz.shape[0])

    if not args.debug:
        gaussians.save_ply(os.path.join(args.input, f'point_cloud/iteration_{iteration+1}', 'point_cloud.ply'))

