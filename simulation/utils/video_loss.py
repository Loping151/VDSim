from utils.data_loader import load_video
import torch
import torch.nn as nn


class EndoVideoLoss(nn.Module):
    def __init__(self, path, device='cuda', loss_type='l1', loss_weight=1.0):
        super(EndoVideoLoss, self).__init__()
        self.device = device
        self.loss_type = loss_type
        self.loss_weight = loss_weight
        assert 'endonerf' in path or 'stir' in path, 'Load endonerf or stir data only. Make sure \'endonerf\' or \'stir\' is in the path.'
        data = load_video(path, device)
        self.images = data['images']
        self.depths = data['depths']
        self.masks = data['masks']
        
    def forward(self, model_output, idx):
        if self.loss_type == 'l1': # idx + 1 because the first simulation frame 0 is real frame 1
            loss = torch.mean(torch.abs(model_output['images'] - self.images[idx+1]) * self.masks[idx+1])
        elif self.loss_type == 'l2':
            loss = torch.mean((model_output['images'] - self.images[idx+1]) ** 2 * self.masks[idx+1])
        else:
            raise ValueError('Invalid loss type.')
        
        
        return loss * self.loss_weight
    
    def __len__(self):
        return len(self.images)
    
    
class EmptyLoss(nn.Module):
    def __init__(self):
        super(EmptyLoss, self).__init__()
        
    def forward(self, model_output, idx):
        return torch.tensor(0.0).to(model_output['images'].device)
    
    def __len__(self):
        return 0