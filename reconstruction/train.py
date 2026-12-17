#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import numpy as np
import random
import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim, lpips_loss, TV_loss
from gaussian_renderer import render
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from utils.timer import Timer
from utils.graphics_utils import fov2focal
from torchmetrics.functional.regression import pearson_corrcoef
import cv2, torchvision


import lpips
from utils.scene_utils import render_training_image
to8b = lambda x : (255*np.clip(x.cpu().numpy(),0,1)).astype(np.uint8)

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

def scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations, 
                         checkpoint_iterations, checkpoint, debug_from,
                         gaussians, scene, stage, tb_writer, train_iter, timer):
    first_iter = 0
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0
    
    final_iter = train_iter
    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1
    
    lpips_model = lpips.LPIPS(net="vgg").cuda()
    video_cams = scene.getVideoCameras()
    
    if not viewpoint_stack:
        viewpoint_stack = scene.getTrainCameras()
    
    for iteration in range(first_iter, final_iter+1):        

        iter_start.record()
        gaussians.update_learning_rate(iteration)
        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 500 == 0:
            gaussians.oneupSHdegree()
        # Multi-stage optimization (Sec. IV-A). The percentages refer to the 5000 fine-stage
        # iterations: L_traj is active from 50% to 70% (see below), and from 90% on the
        # deformation field is frozen and only the canonical model is refined.
        # Implementation details: the fine stage is preceded by a coarse stage
        # (coarse_iterations = 2000) that fits the canonical model on the first frame, the
        # fine stage samples a random frame per iteration, and the last 1% of the fine
        # iterations use the first frame only.
        if stage == 'coarse':
            idx = 0
        else:
            idx = randint(0, len(viewpoint_stack)-1)
        
        if stage == "fine" and iteration >= int(0.99*final_iter):
            idx = 0
        
        viewpoint_cam = viewpoint_stack[idx]
        viewpoint_cam_last = viewpoint_stack[idx-1] if idx > 0 else None
        num_points = gaussians._xyz.shape[0]
    
        if stage == "fine" and iteration == int(0.9*final_iter):
            for param in gaussians._deformation.parameters():
                param.requires_grad = False
    
        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
            
        images = []
        depths = []
        gt_images = []
        gt_depths = []
        masks = []
        
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        
        render_pkg = render(viewpoint_cam, gaussians, pipe, background, stage=stage)
        image, depth, viewspace_point_tensor, visibility_filter, radii = \
            render_pkg["render"], render_pkg["depth"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        gt_image = viewpoint_cam.original_image.cuda().float()
        gt_depth = viewpoint_cam.original_depth.cuda().float()
        mask = viewpoint_cam.mask.cuda()
        
        images.append(image.unsqueeze(0))
        depths.append(depth.unsqueeze(0))
        gt_images.append(gt_image.unsqueeze(0))
        gt_depths.append(gt_depth.unsqueeze(0))
        masks.append(mask.unsqueeze(0))
        radii_list.append(radii.unsqueeze(0))
        visibility_filter_list.append(visibility_filter.unsqueeze(0))
        viewspace_point_tensor_list.append(viewspace_point_tensor)
            
        radii = torch.cat(radii_list,0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)
        rendered_images = torch.cat(images,0)
        rendered_depths = torch.cat(depths, 0)
        gt_images = torch.cat(gt_images,0)
        gt_depths = torch.cat(gt_depths, 0)
        masks = torch.cat(masks, 0)
        
        Ll1 = l1_loss(rendered_images, gt_images, masks)
        
        if (gt_depths!=0).sum() < 10:
            depth_loss = torch.tensor(0.).cuda()
        elif scene.mode == 'binocular':
            rendered_depths[rendered_depths!=0] = 1 / rendered_depths[rendered_depths!=0]
            gt_depths[gt_depths!=0] = 1 / gt_depths[gt_depths!=0]
            depth_loss = l1_loss(rendered_depths, gt_depths, masks)
        elif scene.mode == 'monocular':
            rendered_depths_reshape = rendered_depths.reshape(-1, 1)
            gt_depths_reshape = gt_depths.reshape(-1, 1)
            mask_tmp = mask.reshape(-1)
            rendered_depths_reshape, gt_depths_reshape = rendered_depths_reshape[mask_tmp!=0, :], gt_depths_reshape[mask_tmp!=0, :]
            depth_loss =  0.001 * (1 - pearson_corrcoef(gt_depths_reshape, rendered_depths_reshape))
        else:
            raise ValueError(f"{scene.mode} is not implemented.")
        depth_tvloss = TV_loss(rendered_depths)
        img_tvloss = TV_loss(rendered_images)
        tv_loss = 0.03 * img_tvloss + 0.1 * depth_tvloss
        

        # Geometric regularization L_geo (Sec. III-B), with r_ani = ani_loss_r = 3 and
        # r_m = scaling_loss_max = 1. Implementation details: both terms are averaged over
        # the Gaussians, the anisotropy ratio and the maximum scale are clamped to 10, and
        # the maximum-scale term is weighted by scaling_loss_weight = 1e-4.
        ani_loss = 0
        scaling_loss = 0
        if opt.enable_geo_loss:
            # Anisotropy Regularizer, from PhysGaussian
            gs_scaling = gaussians.get_scaling
            gs_scaling_mm = torch.clamp(gs_scaling.max(1)[0] / gs_scaling.min(1)[0], 0, 10)
            ani_loss = torch.sum(gs_scaling_mm[gs_scaling_mm > opt.ani_loss_r] - opt.ani_loss_r) / gs_scaling_mm.shape[0]

            # Max scaling regulation
            scaling_loss = torch.relu(torch.clamp(gs_scaling.max(dim=1)[0], 0, 10) - opt.scaling_loss_max).mean() * opt.scaling_loss_weight


    
        
        loss = Ll1 + depth_loss + tv_loss + ani_loss + scaling_loss

        # Trajectory regularization L_traj (Sec. III-B), active from 50% to 70% of the
        # iterations. Implementation details: |dq_j x dq_k| is computed between consecutive
        # training frames for k = traj_loss_k = 30 nearest neighbours of a random 1% of the
        # Gaussians, averaged, and weighted by traj_loss_weight = 1e-5.
        traj_loss_start_iter = opt.traj_loss_start_iter_ratio * final_iter
        traj_loss_end_iter = opt.traj_loss_end_iter_ratio * final_iter
        if opt.enable_traj_loss and stage == "fine" and viewpoint_cam_last is not None and traj_loss_start_iter < iteration < traj_loss_end_iter:
            traj_loss = 0

            # Native PyTorch KNN implementation
            p1 = gaussians._xyz[torch.randperm(num_points)[:int(0.01*num_points)]].unsqueeze(0)
            p2 = gaussians._xyz.unsqueeze(0)
            dists = torch.cdist(p1, p2)
            knn_idx = torch.topk(dists, opt.traj_loss_k, dim=-1, largest=False).indices.squeeze(0)
            xyz_current  = gaussians.get_xyz_at_t(viewpoint_cam.time)
            xyz_last = gaussians.get_xyz_at_t(viewpoint_cam_last.time)
            xyz_current_regions = xyz_current[knn_idx.view(-1)].reshape(-1, opt.traj_loss_k, 3)
            xyz_last_regions = xyz_last[knn_idx.view(-1)].reshape(-1, opt.traj_loss_k, 3)
            movement_vec = xyz_current_regions - xyz_last_regions  # (batch_size, k, 3)

            # Compute trajectory loss according to paper:
            # L_traj = sum_pair( sin(angle) * ||delta_q_j|| * ||delta_q_k|| )
            #        = sum_pair( sqrt(||delta_q_j||^2 * ||delta_q_k||^2 - (delta_q_j . delta_q_k)^2) )

            # Compute vector magnitudes: (batch_size, k)
            mag = torch.norm(movement_vec, dim=-1)

            # Compute dot products for all pairs: (batch_size, k, k)
            dot_products = torch.bmm(movement_vec, movement_vec.transpose(1, 2))

            # Compute magnitude products for all pairs: (batch_size, k, k)
            mag_products = torch.bmm(mag.unsqueeze(-1), mag.unsqueeze(-1).transpose(1, 2)).squeeze(-1)

            # Compute sin(angle) * ||delta_q_j|| * ||delta_q_k||
            # = sqrt(||delta_q_j||^2 * ||delta_q_k||^2 - (delta_q_j . delta_q_k)^2)
            sin_weighted = torch.sqrt(torch.clamp(mag_products ** 2 - dot_products ** 2, min=1e-8))

            traj_loss = torch.mean(sin_weighted) * opt.traj_loss_weight

            loss += traj_loss
                        
        if loss.isnan():
            print("Loss is NaN")
            exit()
        
        
            
            

        psnr_ = psnr(rendered_images, gt_images, masks).mean().double()        
        
        if stage == "fine" and hyper.time_smoothness_weight != 0:
            tv_loss = gaussians.compute_regulation(2e-2, 2e-2, 2e-2)
            loss += tv_loss
        if opt.lambda_dssim != 0:
            ssim_loss = ssim(rendered_images,gt_images)
            loss += opt.lambda_dssim * (1.0-ssim_loss)
        if opt.lambda_lpips !=0:
            lpipsloss = lpips_loss(rendered_images,gt_images,lpips_model)
            loss += opt.lambda_lpips * lpipsloss
        
        loss.backward()
        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "point":f"{num_points}"})
                progress_bar.update(10)
            if iteration == train_iter:
                progress_bar.close()

            # Log and save
            timer.pause()
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, [pipe, background], stage)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration, stage)
            if dataset.render_process:
                if (iteration < 1000 and iteration % 10 == 1) \
                    or (iteration < 3000 and iteration % 50 == 1) \
                        or (iteration < 10000 and iteration %  100 == 1) \
                            or (iteration < 60000 and iteration % 100 ==1):
                    render_training_image(scene, gaussians, video_cams, render, pipe, background, stage, iteration-1,timer.get_elapsed_time())
            timer.start()
            
            # Densification
            if iteration < opt.densify_until_iter :
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)

                if stage == "coarse":
                    opacity_threshold = opt.opacity_threshold_coarse
                    densify_threshold = opt.densify_grad_threshold_coarse
                else:    
                    opacity_threshold = opt.opacity_threshold_fine_init - iteration*(opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after)/(opt.densify_until_iter)  
                    densify_threshold = opt.densify_grad_threshold_fine_init - iteration*(opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after)/(opt.densify_until_iter )  

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 :
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                    
                if iteration > opt.pruning_from_iter and iteration % opt.pruning_interval == 0:
                    size_threshold = 40 if iteration > opt.opacity_reset_interval else None
                    gaussians.prune(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                    
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    print("reset opacity")
                    gaussians.reset_opacity()
                
            if iteration < opt.depth_clamp_until_iter and (iteration+1) % opt.depth_clamp_interval == 0:
                gaussians.depth_clamp(viewpoint_stack[0].original_depth, fov2focal(viewpoint_stack[0].FoVx, viewpoint_stack[0].image_width))
                
            # Optimizer step
            if iteration < train_iter:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
                image_path = scene.model_path + "/point_cloud/iteration_" + str(iteration) + "/image_rendered"
                os.makedirs(image_path, exist_ok=True)
                depth_path = scene.model_path + "/point_cloud/iteration_" + str(iteration) + "/depth_rendered"
                os.makedirs(depth_path, exist_ok=True)
                for idx, cam in enumerate(video_cams):
                    render_pkg = render(cam, gaussians, pipe, background, stage=stage)
                    image, depth, viewspace_point_tensor, visibility_filter, radii = \
                        render_pkg["render"], render_pkg["depth"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
                    torchvision.utils.save_image(image, os.path.join(image_path, '{0:06d}'.format(idx) + ".png"))
                    cv2.imwrite(os.path.join(depth_path, '{0:06d}'.format(idx) + ".png"), depth.squeeze().cpu().numpy().astype(np.uint8))                

            
def training(dataset, hyper, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, expname):
    tb_writer = prepare_output_and_logger(expname)
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    timer = Timer()
    scene = Scene(dataset, gaussians, load_coarse=args.no_fine)
    timer.start()
    scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
                             checkpoint_iterations, checkpoint, debug_from,
                             gaussians, scene, "coarse", tb_writer, opt.coarse_iterations,timer)
    if not args.no_fine:
        scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
                            checkpoint_iterations, checkpoint, debug_from,
                            gaussians, scene, "fine", tb_writer, opt.iterations,timer)

def prepare_output_and_logger(expname):    
    if not args.model_path:
        unique_str = expname
        args.model_path = os.path.join("./output/", unique_str)
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, stage):
    if tb_writer:
        tb_writer.add_scalar(f'{stage}/train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar(f'{stage}/train_loss_patchestotal_loss', loss.item(), iteration)
        tb_writer.add_scalar(f'{stage}/iter_time', elapsed, iteration)
    

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

if __name__ == "__main__":
    # Set up command line argument parser
    torch.cuda.empty_cache()
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[i*500 for i in range(0,120)])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[5000, 6000, 9000, 10000, 14000, 20000, 30000, 45000, 60000])
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[5000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--expname", type=str, default = "")
    parser.add_argument("--seed", type=int, default = 0)
    parser.add_argument("--configs", type=str, default = "")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    if args.configs:
        from utils.params_utils import merge_hparams, load_config
        config = load_config(args.configs)
        args = merge_hparams(args, config)
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    setup_seed(args.seed)
    safe_state(args.quiet)
    torch.cuda.set_device(0)

    # Start GUI server, configure and run training
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, \
        args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args.expname)

    # All done
    print("\nTraining complete.")
