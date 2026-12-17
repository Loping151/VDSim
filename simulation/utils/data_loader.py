from PIL import Image
import os, glob
import torch
from torchvision import transforms


def load_endonerf(path, device):
    img_path = sorted(glob.glob(os.path.join(path, 'images', '*.png')))
    depth_path = sorted(glob.glob(os.path.join(path, 'depth_any_matched', '*.png')))
    mask_path = sorted(glob.glob(os.path.join(path, 'masks_refined', '*.png')))
    
    transform = transforms.ToTensor()
    
    imgs = [transform(Image.open(p))[:, :500, :] for p in img_path]
    depths = [transform(Image.open(p))[:, :500, :] for p in depth_path]
    masks = [transform(Image.open(p))[:, :500, :] for p in mask_path]
    
    imgs_tensor = torch.stack(imgs).to(device)
    depths_tensor = torch.stack(depths).to(device)
    masks_tensor = 1 - torch.stack(masks).to(device)
    
    return {
        'images': imgs_tensor,
        'depths': depths_tensor,
        'masks': masks_tensor
    }

def load_video(path, device):
    if 'endonerf' or 'stir' in path:
        return load_endonerf(path, device)
    else:
        raise ValueError("Invalid data format.")