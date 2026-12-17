import torch
import lpips
import os
import glob
import cv2
import numpy as np
from pytorch_msssim import ms_ssim
from PIL import Image

lpips_model = lpips.LPIPS(net='alex')
    
def lsFile(folder_path, ext=['png', 'jpg', 'jpeg', 'tiff']):
    """
    bash like ls command to list files in a folder with a specific extension.
    """
    for e in ext:
        search_pattern = os.path.join(folder_path, '*.'+e)
        files = glob.glob(search_pattern)
        if len(files) > 0:
            break
    sorted_files = sorted(files)
    return sorted_files


def read_pose_file(pose_file):
    """
    Reads a pose file and extracts camera poses. Each pose is expected to be in a comma-separated format, representing a 4x4 transformation matrix.

    Args:
        pose_file: The file path to the pose file. The file should contain lines, each line representing a camera pose as 16 comma-separated floats that can be reshaped into a 4x4 matrix.

    Returns:
        poses: A list of 4x4 numpy arrays, each array representing a camera pose as extracted from the file.
    """
    
    with open(pose_file, 'r') as f:
        lines = f.readlines()
        poses = [np.array([float(x) for x in line.split(',')]).reshape(4, 4) for line in lines]
        if poses[-1][:3, 3].sum() == 0:
            poses = [pose.T for pose in poses]
    return poses


def calculate_psnr(img1, img2):
    """Calculates the PSNR between two images.

    Args:
        img1: The first image: ndarray.
        img2: The second image: ndarray.

    Returns:
        The PSNR between the two images.
    """

    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')  # Avoid division by zero
    psnr = 10 * np.log10(255 ** 2 / mse)
    return psnr

def calculate_ssim(img1, img2):
    """
    Calculates the MS-SSIM between two images using PyTorch.

    Args:
        img1: The first image: ndarray.
        img2: The second image: ndarray.

    Returns:
        The MS-SSIM between the two images.
    """
    
    if np.max(img1) > 1:
        img1 = img1/255.0
        img2 = img2/255.0
    img1_tensor = torch.from_numpy(img1.transpose(2, 0, 1)).unsqueeze(0).float()
    img2_tensor = torch.from_numpy(img2.transpose(2, 0, 1)).unsqueeze(0).float()
    ms_ssim_value = ms_ssim(img1_tensor, img2_tensor, data_range=1.0)
    return ms_ssim_value


def calculate_lpips(img1, img2):
    """Calculates the LPIPS between two images.

    Args:
        img1: The first image: ndarray.
        img2: The second image: ndarray.

    Returns:
        The LPIPS between the two images.
    """
    
    if np.max(img1) > 1:
        img1 = img1/255.0
        img2 = img2/255.0
        
    img1_tensor = torch.from_numpy(img1.transpose(2, 0, 1)).unsqueeze(0).float()
    img2_tensor = torch.from_numpy(img2.transpose(2, 0, 1)).unsqueeze(0).float()
    with torch.no_grad():
        lpips_distance = lpips_model(img1_tensor, img2_tensor)
    return lpips_distance.item()


def calculate_depth_rmse(depth1, depth2):
    """
    Calculates the RMSE (Root Mean Square Error) between two depth maps.

    Args:
        depth1: The first depth map as a NumPy array.
        depth2: The second depth map as a NumPy array.

    Returns:
        The RMSE value between the two depth maps.
    """
    
    mse = np.mean((depth1 - depth2) ** 2)
    rmse = np.sqrt(mse)
    return rmse
        
        
def rgb_metrics(gt, render):
    """
    Calculates the Peak Signal-to-Noise Ratio (PSNR), Multi-Scale Structural Similarity Index (MS-SSIM), and Learned Perceptual Image Patch Similarity (LPIPS) metrics for RGB images between the ground truth and rendered images.

    Args:
        gt: The base directory containing 'images' subfolder for ground truth RGB images.
        render: The comparison directory containing rendered RGB images.

    Returns:
        mean_psnr: The mean PSNR value across all compared RGB image pairs.
        mean_ssim: The mean MS-SSIM value across all compared RGB image pairs.
        mean_lpips: The mean LPIPS value across all compared RGB image pairs.
        psnr_list: A list of PSNR values for each pair of compared RGB images.
        ssim_list: A list of MS-SSIM values for each pair of compared RGB images.
        lpips_list: A list of LPIPS values for each pair of compared RGB images.
    """

    color_gt = os.path.join(gt, 'images')
    mask = os.path.join(gt, 'masks_refined')
    first_n = None # 25

    color_files1 = lsFile(color_gt)[:first_n]
    color_files2 = lsFile(render)[:first_n]
    mask_files = lsFile(mask)[:first_n]

    if len(color_files1) == 0:
        raise FileNotFoundError(f"No GT images found in: {color_gt}")
    if len(color_files2) == 0:
        raise FileNotFoundError(f"No rendered images found in: {render}")
    if len(mask_files) == 0:
        raise FileNotFoundError(f"No masks found in: {mask}")

    if len(color_files1) != len(color_files2):
        print(f"Warning: GT has {len(color_files1)} images, render has {len(color_files2)} images")
        min_len = min(len(color_files1), len(color_files2))
        color_files1 = color_files1[:min_len]
        color_files2 = color_files2[:min_len]
        mask_files = mask_files[:min_len]

    color1 = [cv2.imread(image_path, cv2.IMREAD_COLOR).astype(np.float32) for image_path in color_files1]
    color2 = [cv2.imread(image_path, cv2.IMREAD_COLOR).astype(np.float32) for image_path in color_files2]
    color1 = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB)[:500, ...] for image in color1]
    color2 = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB)[:500, ...] for image in color2]

    masks = [(1-cv2.imread(image_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)[:500, ..., None]/255.0) for image_path in mask_files]
    
    print(f'Loaded {len(color1)} gt images, {len(color2)} rendered images, and {len(masks)} masks.')
    


    psnr_list = [calculate_psnr(color1[i]*masks[i], color2[i]*masks[i]) for i in range(len(color1))]
    ssim_list = [calculate_ssim(color1[i]*masks[i], color2[i]*masks[i]) for i in range(len(color1))]
    lpips_list = [calculate_lpips(color1[i]*masks[i], color2[i]*masks[i]) for i in range(len(color1))]
    mean_psnr = np.mean(psnr_list)
    mean_ssim = np.mean(ssim_list)
    mean_lpips = np.mean(lpips_list)  

    return mean_psnr, mean_ssim, mean_lpips, psnr_list, ssim_list, lpips_list
    
def depth_metrics(gt, render, mask_dir=None):
    """
    Calculates the Root Mean Square Error (RMSE) for depth maps between the ground truth and rendered images.

    Args:
        gt: The base directory containing depth maps (can be 'depth', 'depth_merged', etc.).
        render: The comparison directory containing depth maps (can be 'depth_rendered', etc.).
        mask_dir: Optional directory containing masks to apply.

    Returns:
        mean_rmse: The mean RMSE value across all compared depth maps.
        rmse_list: A list of RMSE values for each pair of compared depth maps.
    """

    first_n = None  # Load all frames

    # Check if gt and render are direct directories or need subfolder appending
    if os.path.isdir(gt):
        depth_gt = gt
    else:
        depth_gt = os.path.join(os.path.dirname(gt), 'depth_any_matched')

    if os.path.isdir(render):
        depth_render = render
    else:
        depth_render = os.path.join(os.path.dirname(render), 'depth_rendered')

    # Try to load depth files with different extensions
    depth_files1 = lsFile(depth_gt, ['tiff', 'tif', 'png'])[:first_n]
    depth_files2 = lsFile(depth_render, ['tiff', 'tif', 'png'])[:first_n]

    # Handle potential frame selection logic
    if len(depth_files1) > 0 and '0000' in depth_files1[0]:
        # Select every 8th frame starting from frame 7
        depth_files1 = depth_files1[7::8]

    if len(depth_files2) > 0 and '0000' in depth_files2[0]:
        depth_files2 = depth_files2[7::8]

    # Load masks if directory provided
    # Note: mask = 255 is tool/occlusion (to be excluded), mask = 0 is foreground (to be included)
    masks = None
    if mask_dir is not None and os.path.exists(mask_dir):
        mask_files = lsFile(mask_dir)[:first_n]
        if len(mask_files) > 0:
            # Handle frame selection for masks
            if '0000' in mask_files[0]:
                mask_files = mask_files[7::8]
            # Load masks: convert to (1 - mask/255) so that:
            # - foreground (mask=0) -> 1 (keep)
            # - tool/occlusion (mask=255) -> 0 (exclude)
            # Then crop to 500px height and squeeze to 2D
            masks = [np.squeeze((1 - cv2.imread(image_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)[:500, ...] / 255.0)) for image_path in mask_files]
            print(f'Loaded {len(masks)} masks for exclusion of tool regions.')

    # Load depth maps with proper scaling
    # Normalize both to 0-1 range for consistent RMSE calculation
    depth1 = []
    for image_path in depth_files1:
        img = np.array(Image.open(image_path))
        if img.dtype == np.uint16:
            # uint16: assume 16-bit depth, scale to 0-1
            depth1.append(img.astype(np.float32) / 65535.0)
        elif img.dtype == np.uint8:
            # uint8: scale to 0-1
            depth1.append(img.astype(np.float32) / 255.0)
        else:
            # Already float, assume 0-1 range
            depth1.append(img.astype(np.float32))

    depth2 = []
    for image_path in depth_files2:
        img = np.array(Image.open(image_path))
        if img.dtype == np.uint16:
            # uint16: assume 16-bit depth, scale to 0-1
            depth2.append(img.astype(np.float32) / 65535.0)
        elif img.dtype == np.uint8:
            # uint8: scale to 0-1
            depth2.append(img.astype(np.float32) / 255.0)
        else:
            # Already float, assume 0-1 range
            depth2.append(img.astype(np.float32))

    # Crop to 500px height (same as RGB metrics)
    depth1 = [np.squeeze(img[:500, ...]) for img in depth1]
    depth2 = [np.squeeze(img[:500, ...]) for img in depth2]

    # Ensure depths are same length and clip values
    min_len = min(len(depth1), len(depth2))
    depth1 = depth1[:min_len]
    depth2 = depth2[:min_len]

    # Use masks if available
    if masks is not None and len(masks) >= min_len:
        depth1 = depth1[:len(masks)]
        depth2 = depth2[:len(masks)]
        min_len = len(masks)

    # Clip to valid range (0-1)
    depth1 = [np.clip(image, 0, 1) for image in depth1]
    depth2 = [np.clip(image, 0, 1) for image in depth2]

    if len(depth1) == 0 or len(depth2) == 0:
        raise ValueError(f"No depth files found. GT: {len(depth1)}, Render: {len(depth2)}")

    print(f'Loaded {len(depth1)} gt depth maps and {len(depth2)} rendered depth maps.')

    # Calculate RMSE with masks if available
    if masks is not None:
        rmse_list = [calculate_depth_rmse(depth1[i] * masks[i], depth2[i] * masks[i]) for i in range(len(depth1))]
    else:
        rmse_list = [calculate_depth_rmse(depth1[i], depth2[i]) for i in range(len(depth1))]

    mean_rmse = np.mean(rmse_list)

    return mean_rmse, rmse_list