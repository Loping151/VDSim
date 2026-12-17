import sys
import copy

sys.path.append("gaussian-splatting")

import argparse
import torch
import os
from tqdm import tqdm
import cv2
import numpy as np

# Gaussian splatting dependencies
from scene.gaussian_model import GaussianModel
from utils.system_utils import searchForMaxIteration
from .utils import parse_args, load_checkpoint


def point_in_camera_frustum(points_xyz, fx, fy, pixel_width, pixel_height):
    cx = pixel_width / 2.0  # Optical center x
    cy = pixel_height / 2.0  # Optical center y
    
    near = 0.1
    far = 1000.0
    
    mask = torch.zeros(points_xyz.shape[0], dtype=torch.bool)
    
    for i in range(points_xyz.shape[0]):
        x, y, z = points_xyz[i]
        
        u = fx * x / z + cx
        v = fy * y / z + cy
        
        if u >= 0 and u < pixel_width and v >= 0 and v < pixel_height and z >= near and z <= far:
            mask[i] = True
    
    return mask


def repeat_along_axis(tensor, repeats, axis=0):
    num_dims = tensor.ndim
    repeat_sizes = [1] * num_dims
    repeat_sizes[axis] = repeats
    return tensor.repeat(*repeat_sizes)


def vanilla_clone(gaussian, times=10):
    max_x, max_y, max_z = gaussian._xyz.max(axis=0)[0]
    min_x, min_y, _ = gaussian._xyz.min(axis=0)[0]
    print(gaussian._xyz)
    gaussian._xyz = torch.concatenate([gaussian._xyz*(1+i/times) for i in range(times)], dim=0)
    gaussian._features_dc = repeat_along_axis(gaussian._features_dc, times)
    gaussian._features_rest = repeat_along_axis(gaussian._features_rest, times)
    gaussian._opacity = repeat_along_axis(gaussian._opacity, times)
    gaussian._scaling = repeat_along_axis(gaussian._scaling, times)
    gaussian._rotation = repeat_along_axis(gaussian._rotation, times)
    
    mm_mask = torch.logical_and(
        torch.logical_and(gaussian._xyz[:, 0] < max_x, gaussian._xyz[:, 0] > min_x),
        torch.logical_and(gaussian._xyz[:, 1] < max_y, gaussian._xyz[:, 1] > min_y)
    )
    mm_mask = torch.logical_and(mm_mask, gaussian._xyz[:, 2] < max_z * 1.2)
    gaussian._xyz = gaussian._xyz[mm_mask]
    gaussian._features_dc = gaussian._features_dc[mm_mask]
    gaussian._features_rest = gaussian._features_rest[mm_mask]
    gaussian._opacity = gaussian._opacity[mm_mask]
    gaussian._scaling = gaussian._scaling[mm_mask]
    gaussian._rotation = gaussian._rotation[mm_mask]
    return gaussian


def load_depth_image(depth_path):
    """Load depth image from PNG file (16-bit or normalized float)
    Returns: (depth_tensor, height, width)
    """
    depth_img = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
    if depth_img is None:
        raise ValueError(f"Failed to load depth image: {depth_path}")

    # Convert to float and normalize
    depth = depth_img.astype(np.float32)
    if depth.max() > 1.0:  # If in original scale (e.g., 16-bit)
        depth = depth / depth.max()

    h, w = depth.shape
    print(f"  Loaded depth map: {w}x{h}")

    return torch.from_numpy(depth).cuda(), h, w


def compute_depth_gradient(depth_map, kernel_size=5):
    """Compute gradient magnitude of depth map using Sobel filter"""
    depth_np = depth_map.cpu().numpy()

    # Compute gradients
    grad_x = cv2.Sobel(depth_np, cv2.CV_32F, 1, 0, ksize=kernel_size)
    grad_y = cv2.Sobel(depth_np, cv2.CV_32F, 0, 1, ksize=kernel_size)

    # Magnitude of gradient
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    # Normalize to [0, 1]
    grad_mag = (grad_mag - grad_mag.min()) / (grad_mag.max() - grad_mag.min() + 1e-6)

    return torch.from_numpy(grad_mag).cuda()


def project_to_image(points_xyz, intrinsics, img_h, img_w):
    """Project 3D points to image plane given camera intrinsics
    Returns: (u, v, valid_mask) where u, v are image coordinates
    """
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]

    x = points_xyz[:, 0]
    y = points_xyz[:, 1]
    z = points_xyz[:, 2]

    # Project to image
    u = (fx * x / z + cx).long()
    v = (fy * y / z + cy).long()

    # Check if within image bounds
    valid = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h) & (z > 0.1)

    return u, v, valid


def compute_depth_confidence(points_xyz, depth_map, intrinsics, img_h, img_w, z_tolerance=0.1):
    """Compute confidence score based on depth agreement
    Returns confidence in [0, 1] where 1 means point agrees with depth map
    """
    u, v, valid_mask = project_to_image(points_xyz, intrinsics, img_h, img_w)

    confidence = torch.zeros(points_xyz.shape[0], dtype=torch.float32, device='cuda')

    if valid_mask.any():
        u_valid = u[valid_mask]
        v_valid = v[valid_mask]
        z_valid = points_xyz[valid_mask, 2]

        # Get depth values from map
        depth_values = depth_map[v_valid, u_valid]

        # Compute agreement (higher if z matches depth_map)
        z_diff = torch.abs(z_valid - depth_values)
        agreement = torch.exp(-z_diff / z_tolerance)

        confidence[valid_mask] = agreement

    return confidence


@torch.no_grad()
def depth_guided_sample_clone(gaussian, depth_path, intrinsics, img_h=512, img_w=640,
                              gradient_threshold=0.3, num_iterations=None, surface_depth_ratio=0.1):
    """
    Hybrid depth-guided surface filling algorithm.
    Uses depth gradient for the top 10% (surface layer) and simple expansion for the rest (interior).

    Args:
        gaussian: Gaussian model to fill
        depth_path: Path to first frame depth map
        intrinsics: Camera intrinsic matrix (3x3)
        img_h, img_w: Image height and width (will be auto-detected from depth map)
        gradient_threshold: Threshold for depth gradient (0-1), lower = more filling
        num_iterations: Number of iterations (auto-calculated if None)
        surface_depth_ratio: Fraction of depth range to use depth guidance (default: 0.1 = top 10%)

    Implementation details of Algorithm 2 (Depth-Guided Surface Thickening) in the paper:
      - N_layer = floor(1000 * 1.25 * z_max / z_min) + 10 when num_iterations is None.
      - Fill score s_i = (1 - G_i) * (0.5 + 0.5 * c_i), where c_i is the agreement of the
        Gaussian center with the depth map; with c_i = 1 this is the 1 - G_i of the paper.
        Each Gaussian is sampled with probability 0.01 * (1 + 2 * s_i).
      - Depth guidance is used for the first 10% of the layers (surface layer); deeper
        layers sample 1% of the Gaussians uniformly.
      - Layer l places the clones at q_i^0 * (1 + (1 + l + u) / 1000), u ~ U[0, 1) per
        coordinate, i.e. the q_i^0 * (1 + l / 1000) of the paper plus a sub-layer jitter.
      - Clones outside the x/y bounding box of the input or beyond 1.25 * z_max are removed,
        and the loop stops early when a layer adds no Gaussians.
    """
    # Load and process depth map
    print(f"Loading depth from: {depth_path}")
    depth_map, actual_h, actual_w = load_depth_image(depth_path)

    # Override img_h, img_w with actual depth map dimensions
    if img_h != actual_h or img_w != actual_w:
        print(f"  Warning: Provided size ({img_w}x{img_h}) differs from depth map ({actual_w}x{actual_h})")
        print(f"  Using actual depth map dimensions")
        img_h, img_w = actual_h, actual_w

    depth_gradient = compute_depth_gradient(depth_map, kernel_size=5)

    # Get point cloud statistics
    max_x, max_y, max_z = gaussian._xyz.max(axis=0)[0]
    min_x, min_y, min_z = gaussian._xyz.min(axis=0)[0]
    init_gs = copy.deepcopy(gaussian)
    num_points = init_gs._xyz.shape[0]
    z_range = max_z - min_z

    # Auto-calculate iterations if not provided
    if num_iterations is None:
        num_iterations = int(1000 * (1.25 * max_z / min_z)) + 10

    # Calculate when to switch from depth-guided to simple filling
    surface_z_depth = z_range * surface_depth_ratio
    switch_iteration = int(num_iterations * surface_depth_ratio)

    print(f"Starting hybrid depth-guided filling with {num_iterations} iterations")
    print(f"Point cloud bounds: x=[{min_x:.2f}, {max_x:.2f}], y=[{min_y:.2f}, {max_y:.2f}], z=[{min_z:.2f}, {max_z:.2f}]")
    print(f"Surface layer depth range: {surface_z_depth:.2f} (top {surface_depth_ratio*100:.0f}%)")
    print(f"  - Iterations 1-{switch_iteration}: Depth-guided (smart sampling)")
    print(f"  - Iterations {switch_iteration+1}-{num_iterations}: Simple expansion (fast)")

    for i in tqdm(range(1, num_iterations)):
        last_pts = gaussian._xyz.shape[0]
        use_depth_guidance = i <= switch_iteration

        if use_depth_guidance:
            # ============ DEPTH-GUIDED SAMPLING (Surface Layer) ============
            # Project current points to image
            u, v, valid_mask = project_to_image(init_gs._xyz, intrinsics, img_h, img_w)

            # Get depth gradient values at projected locations
            layer_gradient = torch.zeros(num_points, dtype=torch.float32, device='cuda')
            if valid_mask.any():
                u_valid = u[valid_mask]
                v_valid = v[valid_mask]

                # Clamp to valid bounds to prevent indexing errors
                u_valid = torch.clamp(u_valid, 0, img_w - 1)
                v_valid = torch.clamp(v_valid, 0, img_h - 1)

                layer_gradient[valid_mask] = depth_gradient[v_valid, u_valid]

            # Compute depth confidence
            depth_confidence = compute_depth_confidence(init_gs._xyz, depth_map, intrinsics, img_h, img_w)

            # Combine gradient and confidence: prioritize low-gradient, high-confidence regions
            fill_score = (1.0 - layer_gradient) * (0.5 + 0.5 * depth_confidence)

            # Select points for this layer based on score
            layer_mask = torch.zeros(num_points, dtype=torch.bool, device='cuda')
            sample_rate = 0.01 * (1.0 + 2.0 * fill_score.clamp(0, 1))

            for j in range(num_points):
                if torch.rand(1).item() < sample_rate[j].item():
                    layer_mask[j] = True

            if layer_mask.sum() == 0:
                # Fallback: sample by gradient threshold
                layer_mask = layer_gradient < gradient_threshold
                layer_mask = layer_mask & (torch.randperm(num_points) < int(num_points * 0.02))

        else:
            # ============ SIMPLE SAMPLING (Interior Layer) ============
            # Just sample 1% of points uniformly - much faster
            layer_mask = torch.zeros(num_points, dtype=torch.bool, device='cuda')
            layer_mask[torch.randperm(num_points)[:max(1, int(num_points * 0.01))]] = True

        if layer_mask.sum() == 0:
            break

        # Create new layer by scaling
        layer_xyz = init_gs._xyz * (1 + (1 + i + torch.rand_like(init_gs._xyz)) / 1000)

        # Add new points
        gaussian._xyz = torch.cat([gaussian._xyz, layer_xyz[layer_mask, :]], dim=0)
        gaussian._features_dc = torch.cat([gaussian._features_dc, init_gs._features_dc[layer_mask]], dim=0)
        gaussian._features_rest = torch.cat([gaussian._features_rest, init_gs._features_rest[layer_mask]], dim=0)
        gaussian._opacity = torch.cat([gaussian._opacity, init_gs._opacity[layer_mask]], dim=0)
        gaussian._scaling = torch.cat([gaussian._scaling, init_gs._scaling[layer_mask]], dim=0)
        gaussian._rotation = torch.cat([gaussian._rotation, init_gs._rotation[layer_mask]], dim=0)

        # Apply bounding box constraint
        mm_mask = torch.logical_and(
            torch.logical_and(gaussian._xyz[:, 0] < max_x, gaussian._xyz[:, 0] > min_x),
            torch.logical_and(gaussian._xyz[:, 1] < max_y, gaussian._xyz[:, 1] > min_y)
        )
        mm_mask = torch.logical_and(mm_mask, gaussian._xyz[:, 2] < max_z * 1.25)

        gaussian._xyz = gaussian._xyz[mm_mask]
        gaussian._features_dc = gaussian._features_dc[mm_mask]
        gaussian._features_rest = gaussian._features_rest[mm_mask]
        gaussian._opacity = gaussian._opacity[mm_mask]
        gaussian._scaling = gaussian._scaling[mm_mask]
        gaussian._rotation = gaussian._rotation[mm_mask]

        if gaussian._xyz.shape[0] == last_pts:
            print(f"Converged at iteration {i}")
            break

        torch.cuda.empty_cache()

    return gaussian


@torch.no_grad()
def sample_clone(gaussian):
    max_x, max_y, max_z = gaussian._xyz.max(axis=0)[0]
    min_x, min_y, min_z = gaussian._xyz.min(axis=0)[0]
    init_gs = copy.deepcopy(gaussian)
    num_points = init_gs._xyz.shape[0]
    
    for i in tqdm(range(1, int(1000*(1.25*max_z/min_z))+10)):
        last_pts = gaussian._xyz.shape[0]
        layer_mask = torch.zeros(num_points, dtype=torch.bool)
        layer_mask[torch.randperm(num_points)[:int(num_points*0.01)]] = True
        layer_xyz = init_gs._xyz * (1 + (1+i+torch.rand_like(init_gs._xyz)) / 1000)
        
        gaussian._xyz = torch.cat([gaussian._xyz, layer_xyz[layer_mask, :]], dim=0)
        gaussian._features_dc = torch.cat([gaussian._features_dc, init_gs._features_dc[layer_mask]], dim=0)
        gaussian._features_rest = torch.cat([gaussian._features_rest, init_gs._features_rest[layer_mask]], dim=0)
        gaussian._opacity = torch.cat([gaussian._opacity, init_gs._opacity[layer_mask]], dim=0)
        gaussian._scaling = torch.cat([gaussian._scaling, init_gs._scaling[layer_mask]], dim=0)
        gaussian._rotation = torch.cat([gaussian._rotation, init_gs._rotation[layer_mask]], dim=0)
        
        mm_mask = torch.logical_and(
            torch.logical_and(gaussian._xyz[:, 0] < max_x, gaussian._xyz[:, 0] > min_x),
            torch.logical_and(gaussian._xyz[:, 1] < max_y, gaussian._xyz[:, 1] > min_y)
        )
        mm_mask = torch.logical_and(mm_mask, gaussian._xyz[:, 2] < max_z * 1.25)
        
        gaussian._xyz = gaussian._xyz[mm_mask]
        gaussian._features_dc = gaussian._features_dc[mm_mask]
        gaussian._features_rest = gaussian._features_rest[mm_mask]
        gaussian._opacity = gaussian._opacity[mm_mask]
        gaussian._scaling = gaussian._scaling[mm_mask]
        gaussian._rotation = gaussian._rotation[mm_mask]
        
        if gaussian._xyz.shape[0] == last_pts:
            break
        
        torch.cuda.empty_cache()
        
    return gaussian


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Surface Filling with optional depth guidance")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to point cloud PLY file")
    parser.add_argument("-d", "--depth", type=str, default=None, help="Path to depth map (enables depth-guided filling)")
    parser.add_argument("--img_h", type=int, default=512, help="Image height")
    parser.add_argument("--img_w", type=int, default=640, help="Image width")
    parser.add_argument("--fx", type=float, default=569.47, help="Camera focal length x")
    parser.add_argument("--fy", type=float, default=569.47, help="Camera focal length y")
    parser.add_argument("--cx", type=float, default=320.0, help="Camera principal point x")
    parser.add_argument("--cy", type=float, default=256.0, help="Camera principal point y")
    parser.add_argument("--gradient_threshold", type=float, default=0.3, help="Depth gradient threshold (0-1)")
    parser.add_argument("--num_iterations", type=int, default=None, help="Number of iterations (auto-calculated if None)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for layer sampling")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load Gaussian model
    ply_path = args.input
    if not ply_path.endswith('.ply'):
        raise ValueError(f"Input file must be a .ply file, got: {ply_path}")

    if not os.path.exists(ply_path):
        raise FileNotFoundError(f"PLY file not found: {ply_path}")

    # Parse iteration number from path
    # Expected format: .../point_cloud/iteration_XXXX/point_cloud.ply
    path_parts = ply_path.split(os.sep)
    try:
        iter_dir = path_parts[-2]  # Get 'iteration_XXXX' directory
        iteration = int(iter_dir.split('_')[-1])
    except (ValueError, IndexError):
        raise ValueError(f"Cannot parse iteration number from path: {ply_path}")

    print(f"Loading PLY file: {ply_path}")
    print(f"Current iteration: {iteration}")

    # Load Gaussian model
    gaussians = GaussianModel(sh_degree=3)
    gaussians.load_ply(ply_path)

    # Apply filling
    if args.depth:
        # Depth-guided filling
        print("Using depth-guided filling")
        intrinsics = torch.tensor([
            [args.fx, 0, args.cx],
            [0, args.fy, args.cy],
            [0, 0, 1]
        ], dtype=torch.float32, device='cuda')

        gaussians = depth_guided_sample_clone(
            gaussians,
            depth_path=args.depth,
            intrinsics=intrinsics,
            img_h=args.img_h,
            img_w=args.img_w,
            gradient_threshold=args.gradient_threshold,
            num_iterations=args.num_iterations
        )
    else:
        # Standard filling
        print("Using standard filling")
        gaussians = sample_clone(gaussians)

    # Save result - replace 'iteration_XXXX' with 'iteration_YYYY' where YYYY = XXXX + 1
    output_dir = os.path.join(os.path.dirname(ply_path), '..', f'iteration_{iteration+1}')
    output_dir = os.path.normpath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'point_cloud.ply')
    gaussians.save_ply(output_path)
    print(f"Saved filled point cloud to: {output_path}")