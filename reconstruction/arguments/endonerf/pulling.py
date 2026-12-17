# EndoNeRF "pulling_soft_tissues". Setting of the reconstruction experiments in the paper.
ModelParams = dict(
    extra_mark = 'endonerf',
    camera_extent = 10,
    sh_degree = 3
)

OptimizationParams = dict(
    coarse_iterations = 2000,
    deformation_lr_init = 0.00016,
    deformation_lr_final = 0.0000016,
    deformation_lr_delay_mult = 0.01,
    grid_lr_init = 0.0016,
    grid_lr_final = 0.000016,
    iterations = 5000,
    percent_dense = 0.01,
    opacity_reset_interval = 10000,
    position_lr_max_steps = 5000,
    prune_interval = 3000,
    dist_norm_from_iter = 3000,
    lambda_dist = 100,
    lambda_norm = 0.05, 
    depth_clamp_interval = 2000,
    depth_clamp_until_iter = 4500,
    scaling_loss_weight = 1e-4,
    traj_loss_k = 30,
)

ModelHiddenParams = dict(
    kplanes_config = {
     'grid_dimensions': 2,
     'input_coordinate_dim': 4,
     'output_coordinate_dim': 64,
     'resolution': [64, 64, 64, 100]
    },
    multires = [1, 2, 4, 8],
    defor_depth = 0,
    net_width = 32,
    plane_tv_weight = 0,
    time_smoothness_weight = 0,
    l1_time_planes =  0,
    weight_decay_iteration=0,
)