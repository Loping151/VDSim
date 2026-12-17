"""Physics-based simulation and video-guided physical parameter estimation.

Loads a thickened canonical Gaussian scene, runs differentiable MPM with the
visco-elastic model, optionally estimates the per-particle parameters
{E, nu, eta_v, gamma_v} from the input video, and renders the final simulation.

Example (EndoNeRF pulling):
    python gs_simulation.py --model_path <model> --config configs/pulling.py \
        --output_path output/pulling --exp_name vdsim --white_bg \
        --video_path <data>/endonerf/pulling_soft_tissues --video_start 25
"""
import sys

sys.path.append("gaussian-splatting")

import argparse
import math
import cv2
import torch
import gc
torch.autograd.set_detect_anomaly(False)

import os, shutil
import numpy as np
from tqdm import tqdm

# Gaussian splatting dependencies
from scene.cameras import Camera as GSCamera
from gaussian_renderer import GaussianModel
from utils.system_utils import searchForMaxIteration

# MPM dependencies
from mpm_solver_warp.engine_utils import *
from mpm_solver_warp.mpm_utils import sum_array, sum_vec3, update_log_param, smooth_loss, set_value
from mpm_solver_warp.mpm_solver_warp import MPM_Simulator_WARP
from mpm_solver_warp.particle_volume import get_particle_volume, ti
import warp as wp

# Utils
from utils.decode_param import *
from utils.transformation_utils import *
from utils.camera_view_utils import *
from utils.render_utils import *
from utils.video_loss import EndoVideoLoss, EmptyLoss
from utils.logging import Logger
from pytorch3d.ops import knn_points


wp.init()
wp.config.verify_cuda = False
tape = wp.Tape()

device = "cuda:0"
torch.cuda.set_device(0)

# Bounds of the estimated parameters.
E_MIN, E_MAX = 1e3, 1e9
ETA_MIN, ETA_MAX = 1e-5, 1e5
GAMMA_MIN, GAMMA_MAX = 1e-10, 1e-1
# Poisson's ratio is kept strictly below 0.5 because
# the Lame modulus lam = E*nu/((1+nu)(1-2nu)) diverges as nu -> 0.5.
NU_MIN, NU_MAX = 0.05, 0.49

# Parameter estimation settings.
# The paper writes the update as a generic gradient step xi <- xi - alpha * grad L. Because
# the parameters span several orders of magnitude, the implementation updates E and eta with
# Adam in log10 space and gamma_v and nu with multiplicative steps on max-|g| normalized
# gradients (bounded by the trust regions below); all four are updated jointly.
TV_K = 50                 # K nearest neighbours of the total variation term
GUIDE_PREFIX_STRIDE = 10  # rolling training: the guide sequence grows by k = 10 frames per round
LOSS_BATCH = 8            # video frames accumulated per parameter update
TAPE_SUBSTEPS = 32        # trailing MPM substeps per frame recorded for the adjoint
ADAM_LR = 0.05            # Adam on log10(E) and log10(eta)
ADAM_STEPS = 80           # cosine decay horizon (number of parameter updates)
TRUST_GAMMA = 1.2         # per-update multiplicative trust region of gamma_v
TRUST_NU = 1.05           # per-update multiplicative trust region of nu
TV_LR, TV_MULT = 0.05, 1.1

# EndoNeRF camera (640x512).
FOVX, FOVY = 1.0239093368021417, 0.827347716677874

ti.init(arch=ti.cuda, device_memory_GB=7.0)


class PipelineParamsNoparse:
    """Same as PipelineParams but without argument parser."""

    def __init__(self):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False


def load_checkpoint(model_path, sh_degree=3, iteration=-1):
    # Find checkpoint
    checkpt_dir = os.path.join(model_path, "point_cloud")
    if iteration == -1:
        iteration = searchForMaxIteration(checkpt_dir)
    checkpt_path = os.path.join(
        checkpt_dir, f"iteration_{iteration}", "point_cloud.ply"
    )

    # Load guassians
    gaussians = GaussianModel(sh_degree)
    gaussians.load_ply(checkpt_path)
    return gaussians


class _LogAdam:
    """Adam on log10(param). g_raw is dL/d param; converted to dL/d log10(param)."""

    def __init__(self, n, lr, n_steps, device):
        self.m = torch.zeros(n, device=device)
        self.v = torch.zeros(n, device=device)
        self.lr0 = float(lr)
        self.n_steps = max(int(n_steps), 1)
        self.t = 0
        self.b1, self.b2, self.eps = 0.9, 0.999, 1e-8

    def step(self, param_wp, grad_t, lo, hi):
        p = wp.to_torch(param_wp).detach()
        g = grad_t.detach().reshape(-1).to(p.device)
        logp = torch.log10(p.clamp(min=max(lo, 1e-30)))
        glog = g * p * math.log(10.0)
        self.t += 1
        self.m.mul_(self.b1).add_(glog, alpha=1.0 - self.b1)
        self.v.mul_(self.b2).addcmul_(glog, glog, value=1.0 - self.b2)
        mhat = self.m / (1.0 - self.b1 ** self.t)
        vhat = self.v / (1.0 - self.b2 ** self.t)
        frac = min(self.t / self.n_steps, 1.0)
        lr = self.lr0 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        logp = logp - lr * mhat / (vhat.sqrt() + self.eps)
        p_new = torch.clamp(torch.pow(10.0, logp), min=lo, max=hi)
        wp.launch(kernel=set_value, dim=param_wp.shape[0],
                  inputs=[param_wp, wp.from_torch(p_new.contiguous())],
                  device=param_wp.device)


def _norm_grad(g):
    """Scale per-particle gradients to [-0.5, 0.5] by max |g|, keeping zero and sign."""
    s = torch.max(torch.abs(g))
    return (g / s) * 0.5 if s > 0 else torch.zeros_like(g)


def _clone_wp_grad(arr, n, device):
    """Snapshot a Warp array's .grad to a detached torch vector of length n."""
    z = torch.zeros(n, device=device, dtype=torch.float32)
    if arr is None or getattr(arr, "grad", None) is None:
        return z
    try:
        t = wp.to_torch(arr.grad).detach().float().reshape(-1)
    except Exception:
        return z
    m = min(int(n), int(t.numel()))
    if m <= 0:
        return z
    z[:m] = t[:m].to(device)
    return z


def _seed_video_adjoint(st, npart, device):
    """Bridge renderer grads into Warp. Polar R stays off-tape (wp.svd3 reverse is unstable)."""
    loss_wp = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    if st.particle_x.grad is not None:
        wp.launch(sum_vec3, npart, [st.particle_x, st.particle_x.grad], [loss_wp], device=device)
    if st.particle_cov.grad is not None:
        wp.launch(sum_array, npart * 6, [st.particle_cov, st.particle_cov.grad], [loss_wp], device=device)
    return loss_wp


def _release_tape(tape):
    """Drop recorded launches AND the tape's refs to per-substep dst arrays.

    Tape.reset() zeros grads but keeps tape.gradients pointing at every dst
    from the last K substeps. Those refs pin CUDA memory across frames.
    """
    tape.reset()
    tape.gradients.clear()
    if hasattr(tape, "const_gradients"):
        tape.const_gradients.clear()
    gc.collect()
    torch.cuda.empty_cache()


def _make_camera(R, T):
    return GSCamera(
        colmap_id=0,
        R=R,
        T=T,
        FoVx=FOVX,
        FoVy=FOVY,
        image=torch.zeros((3, 500, 640)),  # placeholder, only the size is used
        gt_alpha_mask=None,
        image_name="fake",
        uid=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True,
                        help="Thickened Gaussian model; the largest iteration is loaded.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--video_path", type=str, default=None,
                        help="Input video directory. If given, physical parameters are estimated from it.")
    parser.add_argument("--video_start", type=int, default=None,
                        help="First video frame used for parameter estimation.")
    parser.add_argument("--guide_epoch", type=int, default=1)
    parser.add_argument("--load_param", type=str, default=None,
                        help="Directory with estimated parameters (E/eta/gamma/nu.pth) to initialize from.")
    parser.add_argument("--white_bg", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--skip_final_render", action="store_true")
    args = parser.parse_args()
    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model path does not exist: {args.model_path}")
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Scene config does not exist: {args.config}")
    if args.output_path is None:
        args.output_path = "output/debug"
    if args.exp_name is None:
        exp_idx = 0
        while os.path.exists(os.path.join(args.output_path, f"exp_{exp_idx}")):
            exp_idx += 1
        args.output_path = os.path.join(args.output_path, f"exp_{exp_idx}")
    else:
        args.output_path = os.path.join(args.output_path, args.exp_name)
    for sub in ("imgs", "params", "debug"):
        os.makedirs(os.path.join(args.output_path, sub), exist_ok=True)

    logger = Logger(args.output_path, level='DEBUG')
    logger.write(f"Model path: {args.model_path}")
    logger.write(f"Output path: {args.output_path}")
    if args.video_path is not None:
        logger.write(f"Video path: {args.video_path}")
    else:
        logger.write("No video path provided to guide the simulation.")

    # make a copy of current config
    shutil.copy(args.config, os.path.join(args.output_path, 'config.'+args.config.split(".")[-1]))

    # load video data
    if args.video_path is not None:
        assert os.path.isdir(args.video_path)
        VideoLoss = EndoVideoLoss(args.video_path, device=device, loss_type='l1', loss_weight=1.0)
        logger.write(f"Video frames: {len(VideoLoss)}")
    else:
        VideoLoss = EmptyLoss()

    # load scene config
    print("Loading scene config...")
    (
        material_params,
        bc_params,
        time_params,
        preprocessing_params,
        camera_params,
    ) = decode_param_from_config(args.config)

    # load gaussians
    print("Loading gaussians...")
    gaussians = load_checkpoint(args.model_path)
    pipeline = PipelineParamsNoparse()
    pipeline.compute_cov3D_python = True
    background = (
        torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
        if args.white_bg
        else torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    )

    # init the scene
    print("Initializing scene and pre-processing...")
    params = load_params_from_gs(gaussians, pipeline)

    init_pos = params["pos"]
    init_cov = params["cov3D_precomp"]
    init_screen_points = params["screen_points"]
    init_opacity = params["opacity"]
    init_shs = params["shs"]

    # throw away low opacity kernels
    mask = init_opacity[:, 0] > preprocessing_params["opacity_threshold"]
    init_pos = init_pos[mask, :]
    init_cov = init_cov[mask, :]
    init_opacity = init_opacity[mask, :]
    init_screen_points = init_screen_points[mask, :]
    init_shs = init_shs[mask, :]

    # rotate and translate object
    rotation_matrices = generate_rotation_matrices(
        torch.tensor(preprocessing_params["rotation_degree"]),
        preprocessing_params["rotation_axis"],
    )
    rotated_pos = apply_rotations(init_pos, rotation_matrices)

    # normalize the scene into the simulation domain
    transformed_pos, scale_origin, original_mean_pos = transform2origin(rotated_pos)
    # Scene normalization is a constant of the canonical GS, not an MPM parameter.
    # Detach so each frame's tape is independent.
    scale_origin = scale_origin.detach()
    original_mean_pos = original_mean_pos.detach()
    transformed_pos = shift2center111(transformed_pos)

    # modify covariance matrix accordingly
    init_cov = apply_cov_rotations(init_cov, rotation_matrices)
    init_cov = scale_origin * scale_origin * init_cov

    gs_num = transformed_pos.shape[0]
    mpm_init_pos = transformed_pos.to(device=device)

    # init the mpm solver
    print("Initializing MPM solver and setting up boundary conditions...")
    mpm_init_vol = get_particle_volume(
        mpm_init_pos,
        material_params["n_grid"],
        material_params["grid_lim"] / material_params["n_grid"],
        unifrom=material_params["material"] == "sand",
    ).to(device=device)

    mpm_init_cov = torch.zeros((mpm_init_pos.shape[0], 6), device=device)
    mpm_init_cov[:gs_num] = init_cov
    shs = init_shs
    opacity = init_opacity

    # set up the mpm solver
    mpm_solver = MPM_Simulator_WARP(10)
    mpm_solver.load_initial_data_from_torch(
        mpm_init_pos,
        mpm_init_vol,
        mpm_init_cov,
        n_grid=material_params["n_grid"],
        grid_lim=material_params["grid_lim"],
    )
    mpm_solver.set_parameters_dict(material_params)

    # Note: boundary conditions may depend on mass, so the order cannot be changed!
    set_boundary_conditions(mpm_solver, bc_params, time_params)
    _n = int(mpm_solver.n_particles)
    _adam_E = _LogAdam(_n, ADAM_LR, ADAM_STEPS, device)
    _adam_eta = _LogAdam(_n, ADAM_LR, ADAM_STEPS, device)

    if args.load_param is not None:
        E_loaded = torch.load(os.path.join(args.load_param, 'E.pth'), weights_only=True).to(device).clamp(E_MIN, E_MAX)
        eta_loaded = torch.load(os.path.join(args.load_param, 'eta.pth'), weights_only=True).to(device)
        gamma_loaded = torch.load(os.path.join(args.load_param, 'gamma.pth'), weights_only=True).to(device)
        nu_path = os.path.join(args.load_param, 'nu.pth')
        if os.path.exists(nu_path):
            nu_loaded = torch.load(nu_path, weights_only=True).to(device).clamp(NU_MIN, NU_MAX)
            mpm_solver.mpm_model.nu = wp.from_torch(nu_loaded, requires_grad=True)
        mpm_solver.import_phys_params_from_torch(E_loaded, eta_loaded, gamma_loaded, device=device)
        logger.write(f"Loaded parameters from {args.load_param}")

    knn_idx = knn_points(
        transformed_pos.unsqueeze(0), transformed_pos.unsqueeze(0), K=TV_K
    ).idx.squeeze(0) # shape is (N, K)

    substep_dt = time_params["substep_dt"]
    frame_dt = time_params["frame_dt"]
    frame_num = time_params["frame_num"]
    step_per_frame = int(frame_dt / substep_dt)
    # Render-side GS constants must not sit on the autograd graph. Per-frame
    # tape.backward would otherwise try to reverse them a second time.
    def _detach_const(t):
        return t.detach() if torch.is_tensor(t) and t.requires_grad else t
    opacity_render = _detach_const(opacity)
    shs_render = _detach_const(shs)
    init_screen_points = _detach_const(init_screen_points)
    rotation_matrices = [_detach_const(R) for R in rotation_matrices]
    height = None
    width = None

    fps = int(1.0 / time_params["frame_dt"])

    # Camera views for rendering: the input (front) view and a tilted view.
    front_view_R = np.eye(3)
    front_view_T = np.array([0, 0, 0])
    tilted_view_R = np.array([[0.9659, 0.0000, 0.2588],
                              [0.0000, 1.0000, 0.0000],
                              [-0.2588, 0.0000, 0.9659]])
    tilted_view_T = np.array([22.5, 0, 17.5])

    # video-guided physical parameter estimation
    if args.video_path is not None:
        for epoch in range(args.guide_epoch):
            logger.write(f"Epoch {epoch}")
            guide_start_frame = args.video_start if args.video_start is not None else 0
            # Rolling training: guide sequences 0..9, 0..19, 0..29, ... (relative to
            # video_start). Every sequence is simulated again from the rest state.
            train_seq = np.array([j for i in range(GUIDE_PREFIX_STRIDE, 1000 + GUIDE_PREFIX_STRIDE, GUIDE_PREFIX_STRIDE)
                                  for j in range(i)]) + guide_start_frame
            frame_pointer = 0
            _k_tape = max(1, min(TAPE_SUBSTEPS, step_per_frame))
            npart = int(mpm_solver.n_particles)
            B = LOSS_BATCH
            e_acc = torch.zeros(npart, device=device)
            eta_acc = torch.zeros(npart, device=device)
            gamma_acc = torch.zeros(npart, device=device)
            nu_acc = torch.zeros(npart, device=device)
            batch_n = 0
            batch_loss_sum = 0.0
            _release_tape(tape)

            for idx, seq in tqdm(enumerate(train_seq)):
                if seq == len(VideoLoss) - 1: # the guide sequence has reached the end of the video
                    break

                while frame_pointer < seq:
                    print(f"\rTo reach frame {seq}, simulating. Current frame is {frame_pointer}", end="")
                    for step in range(step_per_frame):
                        mpm_solver.p2g2p(step, substep_dt, device=device)
                    frame_pointer += 1

                current_camera = _make_camera(np.eye(3), np.array([0, 0, 0]))
                rasterize = initialize_resterize(
                    current_camera, gaussians, pipeline, background
                )

                for step in range(step_per_frame - _k_tape):
                    mpm_solver.p2g2p(None, substep_dt, device=device)
                tape.reset()
                with tape:
                    mpm_solver.finalize_mu_lam()
                    for _i_t in range(_k_tape):
                        mpm_solver.p2g2p_taped(substep_dt, device=device)
                    # F C F^T on tape. Polar R stays off-tape (wp.svd3 reverse is unstable).
                    mpm_solver.compute_cov(device=device)
                frame_pointer += 1
                logger.write(f"Simulation time {mpm_solver.time}")

                # render from the taped state
                st = mpm_solver.mpm_state
                pos = wp.to_torch(st.particle_x)[:gs_num].to(device)
                cov3D = wp.to_torch(st.particle_cov).view(-1, 6)[:gs_num].to(device)
                rot = mpm_solver.export_particle_R_to_torch().view(-1, 3, 3)[:gs_num].to(device)

                pos = apply_inverse_rotations(
                    undotransform2origin(
                        undoshift2center111(pos), scale_origin, original_mean_pos
                    ),
                    rotation_matrices,
                )
                cov3D = cov3D / (scale_origin * scale_origin)
                cov3D = apply_inverse_cov_rotations(cov3D, rotation_matrices)
                opacity = opacity_render
                shs = shs_render
                with torch.no_grad():
                    colors_precomp = convert_SH(shs, current_camera, gaussians, pos, rot)

                rendering, _, _ = rasterize(
                    means3D=pos,
                    means2D=init_screen_points,
                    shs=None,
                    colors_precomp=colors_precomp,
                    opacities=opacity,
                    scales=None,
                    rotations=None,
                    cov3D_precomp=cov3D,
                )
                cv2_img = rendering.permute(1, 2, 0).detach().cpu().numpy()
                cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
                if height is None or width is None:
                    height = cv2_img.shape[0] // 2 * 2
                    width = cv2_img.shape[1] // 2 * 2
                cv2.imwrite(
                    f"{args.output_path}/debug/{idx:08d}.png",
                    255 * cv2_img,
                )
                # Video loss L_v (masked L1), back-propagated through the rasterizer
                # and the MPM substeps on the tape. (1/B) sum_i L_i over a batch of B frames.
                loss_f = VideoLoss({"images": rendering.unsqueeze(0)}, np.array([seq])) / float(B)
                loss_f.backward()
                loss_wp = _seed_video_adjoint(st, npart, device)
                tape.backward(loss=loss_wp)

                e_acc = e_acc + _clone_wp_grad(mpm_solver.mpm_model.E, npart, device)
                eta_acc = eta_acc + _clone_wp_grad(mpm_solver.mpm_model.eta, npart, device)
                gamma_acc = gamma_acc + _clone_wp_grad(mpm_solver.mpm_model.gamma, npart, device)
                nu_acc = nu_acc + _clone_wp_grad(mpm_solver.mpm_model.nu, npart, device)
                batch_n += 1
                batch_loss_sum += float(loss_f.detach().cpu()) * B
                logger.write(f"frame {seq} loss={float(loss_f.detach().cpu()) * B:.6g}")
                del loss_f, loss_wp, rendering, pos, cov3D, rot
                _release_tape(tape)

                if batch_n == B:
                    loss = torch.tensor(batch_loss_sum / B)

                    # Update the four per-particle parameters {E, nu, eta_v, gamma_v}.
                    _adam_E.step(mpm_solver.mpm_model.E, e_acc, E_MIN, E_MAX)
                    _adam_eta.step(mpm_solver.mpm_model.eta, eta_acc, ETA_MIN, ETA_MAX)

                    grad_gamma = _norm_grad(gamma_acc)
                    wp.launch(update_log_param, mpm_solver.n_particles, [mpm_solver.mpm_model.gamma, wp.from_torch(torch.log(1+grad_gamma)), 1.0, TRUST_GAMMA, GAMMA_MAX, GAMMA_MIN])

                    grad_nu = _norm_grad(nu_acc)
                    # smaller trust region than gamma_v: nu spans a narrow interval
                    wp.launch(update_log_param, mpm_solver.n_particles, [mpm_solver.mpm_model.nu, wp.from_torch(torch.log(1+grad_nu)), 1.0, TRUST_NU, NU_MAX, NU_MIN])

                    logger.write(f"loss: {loss}", level='DEBUG')
                    logger.write(f"Frame {seq}: E: {torch.mean(wp.to_torch(mpm_solver.mpm_model.E))}, eta: {torch.mean(wp.to_torch(mpm_solver.mpm_model.eta))}, gamma: {torch.mean(wp.to_torch(mpm_solver.mpm_model.gamma))}, nu: {torch.mean(wp.to_torch(mpm_solver.mpm_model.nu))}")

                    # Total variation smoothing over the K = 50 nearest neighbours (Eq. loss_tv).
                    # Implementation notes, relative to the description in the paper:
                    # (1) The squared differences are taken on E and nu directly rather than on
                    #     the Lame parameters mu_E and lambda_E. Within a neighbourhood of
                    #     (nearly) constant nu, mu_E and lambda_E are E times a constant, so the
                    #     smoothing gradient on E differs only by a constant factor, which the
                    #     max-|g| normalisation below removes.
                    # (2) The smoothing step is applied after every parameter update (every
                    #     LOSS_BATCH frames), i.e. also while the guide sequence is being
                    #     extended. All reported results were obtained with this schedule.
                    tape.zero()
                    loss_tv = wp.zeros(1, dtype=float, device=device, requires_grad=True)
                    with tape:
                        for k in range(TV_K):
                            knn_ids = wp.from_torch(knn_idx[:, k].type(torch.int32), dtype=wp.int32)
                            wp.launch(smooth_loss, mpm_solver.n_particles, [loss_tv, mpm_solver.mpm_model.E, knn_ids])
                            wp.launch(smooth_loss, mpm_solver.n_particles, [loss_tv, mpm_solver.mpm_model.eta, knn_ids])
                            wp.launch(smooth_loss, mpm_solver.n_particles, [loss_tv, mpm_solver.mpm_model.gamma, knn_ids])
                            wp.launch(smooth_loss, mpm_solver.n_particles, [loss_tv, mpm_solver.mpm_model.nu, knn_ids])
                    tape.backward(loss=loss_tv)

                    grad = _norm_grad(wp.to_torch(mpm_solver.mpm_model.E.grad))
                    wp.launch(update_log_param, mpm_solver.n_particles, [mpm_solver.mpm_model.E, wp.from_torch(grad), TV_LR, TV_MULT, E_MAX, E_MIN])

                    grad_eta = _norm_grad(wp.to_torch(mpm_solver.mpm_model.eta.grad))
                    wp.launch(update_log_param, mpm_solver.n_particles, [mpm_solver.mpm_model.eta, wp.from_torch(grad_eta), TV_LR, TV_MULT, ETA_MAX, ETA_MIN])

                    grad_gamma = _norm_grad(wp.to_torch(mpm_solver.mpm_model.gamma.grad))
                    wp.launch(update_log_param, mpm_solver.n_particles, [mpm_solver.mpm_model.gamma, wp.from_torch(grad_gamma), TV_LR, TV_MULT, GAMMA_MAX, GAMMA_MIN])

                    grad_nu = _norm_grad(wp.to_torch(mpm_solver.mpm_model.nu.grad))
                    wp.launch(update_log_param, mpm_solver.n_particles, [mpm_solver.mpm_model.nu, wp.from_torch(grad_nu), TV_LR, TV_MULT, NU_MAX, NU_MIN])

                    logger.write(f"loss_tv: {torch.mean(wp.to_torch(loss_tv))}", level='DEBUG')

                    e_acc = torch.zeros(npart, device=device)
                    eta_acc = torch.zeros(npart, device=device)
                    gamma_acc = torch.zeros(npart, device=device)
                    nu_acc = torch.zeros(npart, device=device)
                    batch_n = 0
                    batch_loss_sum = 0.0
                    _release_tape(tape)
                    del loss, grad, grad_eta, grad_gamma, grad_nu

                torch.cuda.empty_cache()
                if idx + 1 < len(train_seq) and train_seq[idx+1] == guide_start_frame:
                    # a new (longer) guide sequence starts: reset to the rest state and
                    # drop an incomplete batch, so one update never mixes two sequences
                    mpm_solver.reset_pos_from_torch(mpm_init_pos, mpm_init_vol, mpm_init_cov)
                    frame_pointer = 0
                    e_acc = torch.zeros(npart, device=device)
                    eta_acc = torch.zeros(npart, device=device)
                    gamma_acc = torch.zeros(npart, device=device)
                    nu_acc = torch.zeros(npart, device=device)
                    batch_n = 0
                    batch_loss_sum = 0.0
                    _release_tape(tape)

    # save learned parameters
    mpm_solver.reset_pos_from_torch(mpm_init_pos, mpm_init_vol, mpm_init_cov)
    mpm_solver.finalize_mu_lam()

    if args.video_path:
        param_dir = os.path.join(args.output_path, 'params')
        torch.save(wp.to_torch(mpm_solver.mpm_model.E).cpu(), os.path.join(param_dir, 'E.pth'))
        torch.save(wp.to_torch(mpm_solver.mpm_model.eta).cpu(), os.path.join(param_dir, 'eta.pth'))
        torch.save(wp.to_torch(mpm_solver.mpm_model.gamma).cpu(), os.path.join(param_dir, 'gamma.pth'))
        torch.save(wp.to_torch(mpm_solver.mpm_model.nu).cpu(), os.path.join(param_dir, 'nu.pth'))
        logger.write(f"Parameters saved to {param_dir}")

    if args.skip_final_render:
        logger.write("skip final render")
        raise SystemExit(0)

    # Create output directories for different views
    front_view_dir = os.path.join(args.output_path, 'front_view')
    tilted_view_dir = os.path.join(args.output_path, 'tilted_view')
    front_depth_dir = os.path.join(args.output_path, 'front_view_depth')
    tilted_depth_dir = os.path.join(args.output_path, 'tilted_view_depth')
    for view_dir in [front_view_dir, tilted_view_dir, front_depth_dir, tilted_depth_dir]:
        os.makedirs(view_dir, exist_ok=True)

    front_view_images = []
    tilted_view_images = []

    # render final simulation
    for frame in tqdm(range(frame_num)):
        for step in range(step_per_frame):
            mpm_solver.p2g2p(frame, substep_dt, device=device)

        pos = mpm_solver.export_particle_x_to_torch()[:gs_num].to(device)
        cov3D = mpm_solver.export_particle_cov_to_torch()
        rot = mpm_solver.export_particle_R_to_torch()
        cov3D = cov3D.view(-1, 6)[:gs_num].to(device)
        rot = rot.view(-1, 3, 3)[:gs_num].to(device)

        pos = apply_inverse_rotations(
            undotransform2origin(
                undoshift2center111(pos), scale_origin, original_mean_pos
            ),
            rotation_matrices,
        )
        cov3D = cov3D / (scale_origin * scale_origin)
        cov3D = apply_inverse_cov_rotations(cov3D, rotation_matrices)

        for view_name, view_R, view_T in [("front_view", front_view_R, front_view_T),
                                           ("tilted_view", tilted_view_R, tilted_view_T)]:
            current_camera = _make_camera(view_R, view_T)
            rasterize = initialize_resterize(
                current_camera, gaussians, pipeline, background
            )
            colors_precomp = convert_SH(shs_render, current_camera, gaussians, pos, rot)
            # the rasterizer returns (rendering, radii, depth)
            rendering, radii, depth = rasterize(
                means3D=pos,
                means2D=init_screen_points,
                shs=None,
                colors_precomp=colors_precomp,
                opacities=opacity_render,
                scales=None,
                rotations=None,
                cov3D_precomp=cov3D,
            )

            cv2_img = rendering.permute(1, 2, 0).detach().cpu().numpy()
            cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
            if height is None or width is None:
                height = cv2_img.shape[0] // 2 * 2
                width = cv2_img.shape[1] // 2 * 2
            rgb_img = np.clip((255 * cv2_img), 0, 255).astype(np.uint8)
            if view_name == "front_view":
                front_view_images.append(rgb_img)
            else:
                tilted_view_images.append(rgb_img)

            if depth is not None:
                depth_img = np.clip(depth.detach().cpu().squeeze().numpy().astype(np.uint8), 0, 255)
                depth_dir = front_depth_dir if view_name == "front_view" else tilted_depth_dir
                cv2.imwrite(os.path.join(depth_dir, f'{frame:04d}.png'), depth_img)

    for idx, img in enumerate(front_view_images):
        cv2.imwrite(os.path.join(front_view_dir, f'{idx:04d}.png'), img)
    for idx, img in enumerate(tilted_view_images):
        cv2.imwrite(os.path.join(tilted_view_dir, f'{idx:04d}.png'), img)

    for view, view_dir in (("front_view", front_view_dir), ("tilted_view", tilted_view_dir)):
        os.system(
            f"ffmpeg -framerate {fps} -i {view_dir}/%04d.png -c:v libx264 -s {width}x{height} -y -pix_fmt yuv420p {os.path.join(args.output_path, f'output_{view}.mp4')}"
        )

    print(f"All outputs saved to {args.output_path}")
    with open(os.path.join(args.output_path, "finish"), "w") as f:
        f.write("Simulation completed successfully\n")
