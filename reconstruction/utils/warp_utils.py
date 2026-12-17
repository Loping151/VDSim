# import warp as wp
# import numpy as np
# import torch


# def get_img_from_pts(pts, depth, focal):
#     H, W = depth.shape
    
#     X, Y, Z = pts[..., 0], pts[..., 1], pts[..., 2]
    
#     X_Z = X / Z
#     Y_Z = Y / Z
    
#     i = (X_Z * focal + W / 2).type(torch.int32)
#     j = (Y_Z * focal + H / 2).type(torch.int32)
        
#     return i, j


# @wp.kernel(enable_backward=False)
# def depth_clamp_warp(points: wp.array2d(dtype=wp.float32),
#                      i: wp.array(dtype=wp.int32),
#                      j: wp.array(dtype=wp.int32),
#                      depth: wp.array2d(dtype=wp.float32),
#                      out_mask: wp.array(dtype=wp.float32)):

#     # thread index
#     tid = wp.tid()
    
#     # compute distance of each point from origin
#     if tid < points.shape[0]:
#         gt_depth = depth[i[tid], j[tid]]
#         if wp.abs(points[tid, 2] - gt_depth) < gt_depth * 0.2 and gt_depth > 0:
#             out_mask[tid] = 1.0 


# @torch.no_grad()
# def depth_clamp_mask(pts, depth, focal):
#     final_mask = torch.ones((pts.shape[0]), dtype=torch.bool)
#     H, W = depth.shape
#     j, i = get_img_from_pts(pts, depth, focal)
#     valid_mask = torch.logical_and(
#     torch.logical_and(i >= 0, i < H),
#     torch.logical_and(j >= 0, j < W)
#     )
#     i = wp.array(i[valid_mask], dtype=wp.int32, device='cuda')
#     j = wp.array(j[valid_mask], dtype=wp.int32, device='cuda')
#     pts = wp.array2d(pts[valid_mask].detach().type(torch.float32), dtype=wp.float32, device='cuda')
#     num_pts = pts.shape[0]
#     depth = wp.array2d(depth.type(torch.float32), dtype=wp.float32, device='cuda')
#     out_mask = wp.zeros((num_pts,), dtype=wp.float32, device='cuda')
#     wp.launch(depth_clamp_warp, num_pts, [pts, i, j, depth, out_mask])
#     wp.synchronize()
#     final_mask[valid_mask] = torch.tensor(out_mask.numpy()).type(torch.bool)
#     return final_mask


