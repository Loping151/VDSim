import os
import sys
import argparse
import csv
import numpy as np
import cv2
import torch
import lpips
from PIL import Image
from pytorch_msssim import ms_ssim
import open3d as o3d
from tqdm import tqdm

# Initialize LPIPS model
lpips_model = lpips.LPIPS(net='alex')


def lsFile(folder_path, ext=['png', 'jpg', 'jpeg', 'tiff', 'tif']):
    """List files in a folder with specific extensions."""
    import glob
    for e in ext:
        search_pattern = os.path.join(folder_path, '*.'+e)
        files = glob.glob(search_pattern)
        if len(files) > 0:
            break
    sorted_files = sorted(files)
    return sorted_files


def calculate_psnr(img1, img2):
    """Calculate PSNR between two images."""
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 10 * np.log10(255 ** 2 / mse)
    return psnr


def calculate_ssim(img1, img2):
    """Calculate MS-SSIM between two images using PyTorch."""
    if np.max(img1) > 1:
        img1 = img1/255.0
        img2 = img2/255.0
    img1_tensor = torch.from_numpy(img1.transpose(2, 0, 1)).unsqueeze(0).float()
    img2_tensor = torch.from_numpy(img2.transpose(2, 0, 1)).unsqueeze(0).float()
    ms_ssim_value = ms_ssim(img1_tensor, img2_tensor, data_range=1.0)
    return ms_ssim_value.item()


def calculate_lpips(img1, img2):
    """Calculate LPIPS between two images."""
    if np.max(img1) > 1:
        img1 = img1/255.0
        img2 = img2/255.0
    img1_tensor = torch.from_numpy(img1.transpose(2, 0, 1)).unsqueeze(0).float()
    img2_tensor = torch.from_numpy(img2.transpose(2, 0, 1)).unsqueeze(0).float()
    with torch.no_grad():
        lpips_distance = lpips_model(img1_tensor, img2_tensor)
    return lpips_distance.item()


def calculate_depth_rmse(depth1, depth2):
    """Calculate RMSE between two depth maps."""
    mse = np.mean((depth1 - depth2) ** 2)
    rmse = np.sqrt(mse)
    return rmse


def depth_to_pointcloud(rgb, depth, mask, fx, fy, cx, cy):
    """
    Convert RGB-D image to point cloud.

    Args:
        rgb: RGB image (H, W, 3), range [0, 255]
        depth: Depth map (H, W), normalized to [0, 1]
        mask: Mask (H, W), 1 for valid regions, 0 for invalid
        fx, fy, cx, cy: Camera intrinsics

    Returns:
        Open3D point cloud
    """
    H, W = depth.shape

    # Create pixel coordinates
    u, v = np.meshgrid(np.arange(W), np.arange(H))

    # Apply mask
    valid = mask > 0.5
    u = u[valid]
    v = v[valid]
    depth_valid = depth[valid]
    rgb_valid = rgb[valid]

    # Back-project to 3D
    # Assume depth is normalized [0, 1], scale to reasonable range (e.g., [0, 2] meters)
    depth_valid = depth_valid * 2.0  # Scale factor for depth

    z = depth_valid
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    # Stack into point cloud
    points = np.stack([x, y, z], axis=-1)
    colors = rgb_valid / 255.0  # Normalize to [0, 1]

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def calculate_chamfer_distance(pcd1, pcd2):
    """
    Calculate bidirectional Chamfer distance between two point clouds.

    Args:
        pcd1: First point cloud (Open3D PointCloud)
        pcd2: Second point cloud (Open3D PointCloud)

    Returns:
        Mean Chamfer distance
    """
    # Convert to numpy arrays
    pts1 = np.asarray(pcd1.points)
    pts2 = np.asarray(pcd2.points)

    if len(pts1) == 0 or len(pts2) == 0:
        return float('inf')

    # Build KDTree for pcd2
    pcd2_tree = o3d.geometry.KDTreeFlann(pcd2)

    # For each point in pcd1, find nearest neighbor in pcd2
    dists_1to2 = []
    for i in range(len(pts1)):
        [k, idx, dist_sq] = pcd2_tree.search_knn_vector_3d(pts1[i], 1)
        dists_1to2.append(np.sqrt(dist_sq[0]))

    # Build KDTree for pcd1
    pcd1_tree = o3d.geometry.KDTreeFlann(pcd1)

    # For each point in pcd2, find nearest neighbor in pcd1
    dists_2to1 = []
    for i in range(len(pts2)):
        [k, idx, dist_sq] = pcd1_tree.search_knn_vector_3d(pts2[i], 1)
        dists_2to1.append(np.sqrt(dist_sq[0]))

    # Bidirectional Chamfer distance
    chamfer_dist = (np.mean(dists_1to2) + np.mean(dists_2to1)) / 2.0

    return chamfer_dist


def rgb_metrics(gt_dir, render_dir, mask_dir):
    """
    Calculate RGB metrics (PSNR, SSIM, LPIPS) between GT and rendered images.

    Args:
        gt_dir: Directory containing GT images
        render_dir: Directory containing rendered images
        mask_dir: Directory containing masks

    Returns:
        Dictionary with metrics
    """
    # Load all files (no first_n limit)
    color_files_gt = lsFile(gt_dir)
    color_files_render = lsFile(render_dir)
    mask_files = lsFile(mask_dir)

    if len(color_files_gt) == 0:
        raise FileNotFoundError(f"No GT images found in: {gt_dir}")
    if len(color_files_render) == 0:
        raise FileNotFoundError(f"No rendered images found in: {render_dir}")
    if len(mask_files) == 0:
        raise FileNotFoundError(f"No masks found in: {mask_dir}")

    # Use GT count as reference
    num_frames = len(color_files_gt)
    print(f"GT has {len(color_files_gt)} images, render has {len(color_files_render)} images")
    print(f"Using {num_frames} frames based on GT count")

    # Handle case where render has fewer frames
    if len(color_files_render) < num_frames:
        print(f"Warning: Render has fewer frames ({len(color_files_render)}) than GT ({num_frames})")
        num_frames = len(color_files_render)

    # Truncate to match
    color_files_gt = color_files_gt[:num_frames]
    color_files_render = color_files_render[:num_frames]
    mask_files = mask_files[:num_frames]

    # Load images
    color_gt = []
    color_render = []
    masks = []

    print(f"Loading {num_frames} RGB images...")
    for i in tqdm(range(num_frames)):
        img_gt = cv2.imread(color_files_gt[i], cv2.IMREAD_COLOR).astype(np.float32)
        img_render = cv2.imread(color_files_render[i], cv2.IMREAD_COLOR).astype(np.float32)
        mask = cv2.imread(mask_files[i], cv2.IMREAD_GRAYSCALE).astype(np.float32)

        # Convert BGR to RGB and crop to 500px height
        img_gt = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB)[:500, ...]
        img_render = cv2.cvtColor(img_render, cv2.COLOR_BGR2RGB)[:500, ...]

        # Mask: invert so 0=invalid, 1=valid
        mask = (1 - mask[:500, ...] / 255.0)[..., None]

        color_gt.append(img_gt)
        color_render.append(img_render)
        masks.append(mask)

    # Calculate metrics
    print("Calculating RGB metrics...")
    psnr_list = []
    ssim_list = []
    lpips_list = []

    for i in tqdm(range(len(color_gt))):
        masked_gt = color_gt[i] * masks[i]
        masked_render = color_render[i] * masks[i]

        psnr_list.append(calculate_psnr(masked_gt, masked_render))
        ssim_list.append(calculate_ssim(masked_gt, masked_render))
        lpips_list.append(calculate_lpips(masked_gt, masked_render))

    mean_psnr = np.mean(psnr_list)
    mean_ssim = np.mean(ssim_list)
    mean_lpips = np.mean(lpips_list)

    return {
        'psnr': mean_psnr,
        'ssim': mean_ssim,
        'lpips': mean_lpips,
        'psnr_list': psnr_list,
        'ssim_list': ssim_list,
        'lpips_list': lpips_list
    }


def depth_metrics(gt_dir, render_dir, mask_dir):
    """
    Calculate depth RMSE between GT and rendered depth maps.

    Args:
        gt_dir: Directory containing GT depth maps
        render_dir: Directory containing rendered depth maps
        mask_dir: Directory containing masks

    Returns:
        Dictionary with metrics
    """
    # Load all files (no first_n limit)
    depth_files_gt = lsFile(gt_dir, ['tiff', 'tif', 'png'])
    depth_files_render = lsFile(render_dir, ['tiff', 'tif', 'png'])
    mask_files = lsFile(mask_dir)

    if len(depth_files_gt) == 0:
        raise FileNotFoundError(f"No GT depth maps found in: {gt_dir}")
    if len(depth_files_render) == 0:
        raise FileNotFoundError(f"No rendered depth maps found in: {render_dir}")
    if len(mask_files) == 0:
        raise FileNotFoundError(f"No masks found in: {mask_dir}")

    # Use GT count as reference
    num_frames = len(depth_files_gt)
    print(f"GT has {len(depth_files_gt)} depth maps, render has {len(depth_files_render)} depth maps")
    print(f"Using {num_frames} frames based on GT count")

    # Handle case where render has fewer frames
    if len(depth_files_render) < num_frames:
        print(f"Warning: Render has fewer frames ({len(depth_files_render)}) than GT ({num_frames})")
        num_frames = len(depth_files_render)

    # Truncate to match
    depth_files_gt = depth_files_gt[:num_frames]
    depth_files_render = depth_files_render[:num_frames]
    mask_files = mask_files[:num_frames]

    # Load depth maps
    depth_gt = []
    depth_render = []
    masks = []

    print(f"Loading {num_frames} depth maps...")
    for i in tqdm(range(num_frames)):
        # Load GT depth
        img_gt = np.array(Image.open(depth_files_gt[i]))
        if img_gt.dtype == np.uint16:
            img_gt = img_gt.astype(np.float32) / 65535.0
        elif img_gt.dtype == np.uint8:
            img_gt = img_gt.astype(np.float32) / 255.0
        else:
            img_gt = img_gt.astype(np.float32)

        # Load rendered depth
        img_render = np.array(Image.open(depth_files_render[i]))
        if img_render.dtype == np.uint16:
            img_render = img_render.astype(np.float32) / 65535.0
        elif img_render.dtype == np.uint8:
            img_render = img_render.astype(np.float32) / 255.0
        else:
            img_render = img_render.astype(np.float32)

        # Load mask
        mask = cv2.imread(mask_files[i], cv2.IMREAD_GRAYSCALE).astype(np.float32)
        mask = 1 - mask[:500, ...] / 255.0  # Invert: 1=valid, 0=invalid

        # Crop and clip
        img_gt = np.clip(np.squeeze(img_gt[:500, ...]), 0, 1)
        img_render = np.clip(np.squeeze(img_render[:500, ...]), 0, 1)

        depth_gt.append(img_gt)
        depth_render.append(img_render)
        masks.append(mask)

    # Calculate RMSE
    print("Calculating depth RMSE...")
    rmse_list = []
    for i in tqdm(range(len(depth_gt))):
        masked_gt = depth_gt[i] * masks[i]
        masked_render = depth_render[i] * masks[i]
        rmse_list.append(calculate_depth_rmse(masked_gt, masked_render))

    mean_rmse = np.mean(rmse_list)

    return {
        'rmse': mean_rmse,
        'rmse_list': rmse_list,
        'depth_gt': depth_gt,
        'depth_render': depth_render,
        'masks': masks
    }


def pointcloud_metrics(rgb_gt, rgb_render, depth_gt, depth_render, masks, fx, fy, cx, cy):
    """
    Calculate point cloud metrics (Chamfer distance).

    Args:
        rgb_gt: List of GT RGB images
        rgb_render: List of rendered RGB images
        depth_gt: List of GT depth maps
        depth_render: List of rendered depth maps
        masks: List of masks
        fx, fy, cx, cy: Camera intrinsics

    Returns:
        Dictionary with metrics
    """
    num_frames = len(rgb_gt)

    print(f"Converting {num_frames} frames to point clouds and calculating Chamfer distance...")
    chamfer_list = []

    for i in tqdm(range(num_frames)):
        # Convert to point clouds
        pcd_gt = depth_to_pointcloud(rgb_gt[i], depth_gt[i], masks[i], fx, fy, cx, cy)
        pcd_render = depth_to_pointcloud(rgb_render[i], depth_render[i], masks[i], fx, fy, cx, cy)

        # Calculate Chamfer distance
        chamfer_dist = calculate_chamfer_distance(pcd_gt, pcd_render)
        chamfer_list.append(chamfer_dist)

    mean_chamfer = np.mean(chamfer_list)

    return {
        'chamfer': mean_chamfer,
        'chamfer_list': chamfer_list
    }


def eval_simulation(gt_base, render_base, fx=569.47, fy=569.47, cx=320.0, cy=256.0):
    """
    Evaluate simulation results.

    Args:
        gt_base: Base directory containing GT data (images, depth_any_matched, masks_refined)
        render_base: Base directory containing rendered data
        fx, fy, cx, cy: Camera intrinsics

    Returns:
        Dictionary with all metrics
    """
    # Define paths
    gt_images = os.path.join(gt_base, 'images')
    gt_depth = os.path.join(gt_base, 'depth_any_matched')
    gt_mask = os.path.join(gt_base, 'masks_refined')

    # Try different render path structures
    if os.path.exists(os.path.join(render_base, 'front_view')):
        # Simulation output structure
        render_images = os.path.join(render_base, 'front_view')
        render_depth = os.path.join(render_base, 'front_view_depth')
    elif os.path.exists(os.path.join(render_base, 'point_cloud/iteration_5000/image_rendered')):
        # Training output structure
        render_images = os.path.join(render_base, 'point_cloud/iteration_5000/image_rendered')
        render_depth = os.path.join(render_base, 'point_cloud/iteration_5000/depth_rendered')
    else:
        render_images = render_base
        render_depth = render_base

    # Check paths
    for path, name in [(gt_images, "GT images"), (gt_depth, "GT depth"),
                       (gt_mask, "GT masks"), (render_images, "Rendered images")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} not found: {path}")

    print("=" * 70)
    print("Evaluating Simulation Results")
    print("=" * 70)
    print(f"GT base: {gt_base}")
    print(f"Render base: {render_base}")
    print(f"Camera intrinsics: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
    print("=" * 70)
    print()

    # Calculate RGB metrics
    print("Step 1/3: Calculating RGB metrics...")
    rgb_results = rgb_metrics(gt_images, render_images, gt_mask)

    # Calculate depth metrics (also returns loaded data for PCD calculation)
    print("\nStep 2/3: Calculating depth metrics...")
    depth_results = depth_metrics(gt_depth, render_depth, gt_mask)

    # Load RGB images for PCD calculation
    print("\nStep 3/3: Calculating point cloud metrics...")
    color_files_gt = lsFile(gt_images)[:len(depth_results['depth_gt'])]
    color_files_render = lsFile(render_images)[:len(depth_results['depth_render'])]

    rgb_gt = []
    rgb_render = []
    for i in range(len(color_files_gt)):
        img_gt = cv2.imread(color_files_gt[i], cv2.IMREAD_COLOR).astype(np.float32)
        img_render = cv2.imread(color_files_render[i], cv2.IMREAD_COLOR).astype(np.float32)
        rgb_gt.append(cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB)[:500, ...])
        rgb_render.append(cv2.cvtColor(img_render, cv2.COLOR_BGR2RGB)[:500, ...])

    pcd_results = pointcloud_metrics(
        rgb_gt, rgb_render,
        depth_results['depth_gt'], depth_results['depth_render'],
        depth_results['masks'],
        fx, fy, cx, cy
    )

    # Combine results
    results = {
        'psnr': rgb_results['psnr'],
        'ssim': rgb_results['ssim'],
        'lpips': rgb_results['lpips'],
        'rmse': depth_results['rmse'],
        'chamfer': pcd_results['chamfer'],
        'render_path': render_base
    }

    return results


def save_metrics_to_csv(metrics, render_path):
    """Save metrics to CSV file."""
    csv_path = os.path.join(render_path, 'metrics_sim.csv')

    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Metric', 'Value'])
        writer.writerow(['PSNR', f'{metrics["psnr"]:.6f}'])
        writer.writerow(['SSIM', f'{metrics["ssim"]:.6f}'])
        writer.writerow(['LPIPS', f'{metrics["lpips"]:.6f}'])
        writer.writerow(['RMSE (Depth)', f'{metrics["rmse"]:.6f}'])
        writer.writerow(['Chamfer Distance', f'{metrics["chamfer"]:.6f}'])

    print(f"\nMetrics saved to: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate simulation results")
    parser.add_argument("--gt", required=True, help="GT data directory")
    parser.add_argument("--render", required=True, help="Rendered data directory")
    parser.add_argument("--fx", type=float, default=569.47, help="Focal length x")
    parser.add_argument("--fy", type=float, default=569.47, help="Focal length y")
    parser.add_argument("--cx", type=float, default=320.0, help="Principal point x")
    parser.add_argument("--cy", type=float, default=256.0, help="Principal point y")
    args = parser.parse_args()

    # Run evaluation
    metrics = eval_simulation(args.gt, args.render, args.fx, args.fy, args.cx, args.cy)

    # Print results
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    print(f"PSNR:              {metrics['psnr']:.6f}")
    print(f"SSIM:              {metrics['ssim']:.6f}")
    print(f"LPIPS:             {metrics['lpips']:.6f}")
    print(f"RMSE (Depth):      {metrics['rmse']:.6f}")
    print(f"Chamfer Distance:  {metrics['chamfer']:.6f}")
    print("=" * 70)

    # Save to CSV
    save_metrics_to_csv(metrics, metrics['render_path'])
