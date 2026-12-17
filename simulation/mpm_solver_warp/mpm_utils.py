import os, sys
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import warp as wp
from warp_utils import *
import numpy as np
import math


# compute stress from F
@wp.func
def kirchoff_stress_FCR(
    F: wp.mat33, U: wp.mat33, V: wp.mat33, J: float, mu: float, lam: float
):
    # compute kirchoff stress for FCR model (remember tau = P F^T)
    R = U * wp.transpose(V)
    id = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    return 2.0 * mu * (F - R) * wp.transpose(F) + id * lam * J * (J - 1.0)


@wp.func
def kirchoff_stress_V(
    F_partial: wp.mat33, J: float, eta: float
):
    # compute kirchoff stress for Viscous model
    # Kirchhoff stress tau = J * sigma as in the rest of the solver. The factor 2 of
    # sigma_v = 2 eta_v d (paper) is folded into eta, i.e. eta here equals 2 * eta_v.
    return J * eta * F_partial


@wp.func
def kirchoff_stress_neoHookean(
    F: wp.mat33, U: wp.mat33, V: wp.mat33, J: float, sig: wp.vec3, mu: float, lam: float
):
    # compute kirchoff stress for FCR model (remember tau = P F^T)
    b = wp.vec3(sig[0] * sig[0], sig[1] * sig[1], sig[2] * sig[2])
    b_hat = b - wp.vec3(
        (b[0] + b[1] + b[2]) / 3.0,
        (b[0] + b[1] + b[2]) / 3.0,
        (b[0] + b[1] + b[2]) / 3.0,
    )
    tau = mu * J ** (-2.0 / 3.0) * b_hat + lam / 2.0 * (J * J - 1.0) * wp.vec3(
        1.0, 1.0, 1.0
    )
    return (
        U
        * wp.mat33(tau[0], 0.0, 0.0, 0.0, tau[1], 0.0, 0.0, 0.0, tau[2])
        * wp.transpose(V)
        * wp.transpose(F)
    )


@wp.func
def kirchoff_stress_StVK(
    F: wp.mat33, U: wp.mat33, V: wp.mat33, sig: wp.vec3, mu: float, lam: float
):
    sig = wp.vec3(
        wp.max(sig[0], 0.01), wp.max(sig[1], 0.01), wp.max(sig[2], 0.01)
    )  # add this to prevent NaN in extrem cases
    epsilon = wp.vec3(wp.log(sig[0]), wp.log(sig[1]), wp.log(sig[2]))
    log_sig_sum = wp.log(sig[0]) + wp.log(sig[1]) + wp.log(sig[2])
    ONE = wp.vec3(1.0, 1.0, 1.0)
    tau = 2.0 * mu * epsilon + lam * log_sig_sum * ONE
    return (
        U
        * wp.mat33(tau[0], 0.0, 0.0, 0.0, tau[1], 0.0, 0.0, 0.0, tau[2])
        * wp.transpose(V)
        * wp.transpose(F)
    )


@wp.func
def kirchoff_stress_drucker_prager(
    F: wp.mat33, U: wp.mat33, V: wp.mat33, sig: wp.vec3, mu: float, lam: float
):
    log_sig_sum = wp.log(sig[0]) + wp.log(sig[1]) + wp.log(sig[2])
    center00 = 2.0 * mu * wp.log(sig[0]) * (1.0 / sig[0]) + lam * log_sig_sum * (
        1.0 / sig[0]
    )
    center11 = 2.0 * mu * wp.log(sig[1]) * (1.0 / sig[1]) + lam * log_sig_sum * (
        1.0 / sig[1]
    )
    center22 = 2.0 * mu * wp.log(sig[2]) * (1.0 / sig[2]) + lam * log_sig_sum * (
        1.0 / sig[2]
    )
    center = wp.mat33(center00, 0.0, 0.0, 0.0, center11, 0.0, 0.0, 0.0, center22)
    return U * center * wp.transpose(V) * wp.transpose(F)


@wp.func
def von_mises_return_mapping(F_trial: wp.mat33, model: MPMModelStruct, p: int):
    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig_old = wp.vec3(0.0)
    wp.svd3(F_trial, U, sig_old, V)

    sig = wp.vec3(
        wp.max(sig_old[0], 0.01), wp.max(sig_old[1], 0.01), wp.max(sig_old[2], 0.01)
    )  # add this to prevent NaN in extrem cases
    epsilon = wp.vec3(wp.log(sig[0]), wp.log(sig[1]), wp.log(sig[2]))
    temp = (epsilon[0] + epsilon[1] + epsilon[2]) / 3.0

    tau = 2.0 * model.mu[p] * epsilon + model.lam[p] * (
        epsilon[0] + epsilon[1] + epsilon[2]
    ) * wp.vec3(1.0, 1.0, 1.0)
    sum_tau = tau[0] + tau[1] + tau[2]
    cond = wp.vec3(
        tau[0] - sum_tau / 3.0, tau[1] - sum_tau / 3.0, tau[2] - sum_tau / 3.0
    )
    if wp.length(cond) > model.yield_stress[p]:
        epsilon_hat = epsilon - wp.vec3(temp, temp, temp)
        epsilon_hat_norm = wp.length(epsilon_hat) + 1e-6
        delta_gamma = epsilon_hat_norm - model.yield_stress[p] / (2.0 * model.mu[p])
        epsilon = epsilon - (delta_gamma / epsilon_hat_norm) * epsilon_hat
        sig_elastic = wp.mat33(
            wp.exp(epsilon[0]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon[1]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon[2]),
        )
        F_elastic = U * sig_elastic * wp.transpose(V)
        if model.hardening == 1:
            model.yield_stress[p] = (
                model.yield_stress[p] + 2.0 * model.mu[p] * model.xi * delta_gamma
            )
        return F_elastic
    else:
        return F_trial


@wp.func
def von_mises_return_mapping_with_damage(
    F_trial: wp.mat33, model: MPMModelStruct, p: int
):
    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig_old = wp.vec3(0.0)
    wp.svd3(F_trial, U, sig_old, V)

    sig = wp.vec3(
        wp.max(sig_old[0], 0.01), wp.max(sig_old[1], 0.01), wp.max(sig_old[2], 0.01)
    )  # add this to prevent NaN in extrem cases
    epsilon = wp.vec3(wp.log(sig[0]), wp.log(sig[1]), wp.log(sig[2]))
    temp = (epsilon[0] + epsilon[1] + epsilon[2]) / 3.0

    tau = 2.0 * model.mu[p] * epsilon + model.lam[p] * (
        epsilon[0] + epsilon[1] + epsilon[2]
    ) * wp.vec3(1.0, 1.0, 1.0)
    sum_tau = tau[0] + tau[1] + tau[2]
    cond = wp.vec3(
        tau[0] - sum_tau / 3.0, tau[1] - sum_tau / 3.0, tau[2] - sum_tau / 3.0
    )
    if wp.length(cond) > model.yield_stress[p]:
        if model.yield_stress[p] <= 0:
            return F_trial
        epsilon_hat = epsilon - wp.vec3(temp, temp, temp)
        epsilon_hat_norm = wp.length(epsilon_hat) + 1e-6
        delta_gamma = epsilon_hat_norm - model.yield_stress[p] / (2.0 * model.mu[p])
        epsilon = epsilon - (delta_gamma / epsilon_hat_norm) * epsilon_hat
        model.yield_stress[p] = model.yield_stress[p] - model.softening * wp.length(
            (delta_gamma / epsilon_hat_norm) * epsilon_hat
        )
        if model.yield_stress[p] <= 0:
            model.mu[p] = 0.0
            model.lam[p] = 0.0
        sig_elastic = wp.mat33(
            wp.exp(epsilon[0]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon[1]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon[2]),
        )
        F_elastic = U * sig_elastic * wp.transpose(V)
        if model.hardening == 1:
            model.yield_stress[p] = (
                model.yield_stress[p] + 2.0 * model.mu[p] * model.xi * delta_gamma
            )
        return F_elastic
    else:
        return F_trial


# for toothpaste
@wp.func
def viscoplasticity_return_mapping_with_StVK(
    F_trial: wp.mat33, model: MPMModelStruct, p: int, dt: float
):
    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig_old = wp.vec3(0.0)
    wp.svd3(F_trial, U, sig_old, V)

    sig = wp.vec3(
        wp.max(sig_old[0], 0.01), wp.max(sig_old[1], 0.01), wp.max(sig_old[2], 0.01)
    )  # add this to prevent NaN in extrem cases
    b_trial = wp.vec3(sig[0] * sig[0], sig[1] * sig[1], sig[2] * sig[2])
    epsilon = wp.vec3(wp.log(sig[0]), wp.log(sig[1]), wp.log(sig[2]))
    trace_epsilon = epsilon[0] + epsilon[1] + epsilon[2]
    epsilon_hat = epsilon - wp.vec3(
        trace_epsilon / 3.0, trace_epsilon / 3.0, trace_epsilon / 3.0
    )
    s_trial = 2.0 * model.mu[p] * epsilon_hat
    s_trial_norm = wp.length(s_trial)
    y = s_trial_norm - wp.sqrt(2.0 / 3.0) * model.yield_stress[p]
    if y > 0:
        mu_hat = model.mu[p] * (b_trial[0] + b_trial[1] + b_trial[2]) / 3.0
        s_new_norm = s_trial_norm - y / (
            1.0 + model.plastic_viscosity / (2.0 * mu_hat * dt)
        )
        s_new = (s_new_norm / s_trial_norm) * s_trial
        epsilon_new = 1.0 / (2.0 * model.mu[p]) * s_new + wp.vec3(
            trace_epsilon / 3.0, trace_epsilon / 3.0, trace_epsilon / 3.0
        )
        sig_elastic = wp.mat33(
            wp.exp(epsilon_new[0]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon_new[1]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon_new[2]),
        )
        F_elastic = U * sig_elastic * wp.transpose(V)
        return F_elastic
    else:
        return F_trial


@wp.func
def sand_return_mapping(
    F_trial: wp.mat33, state: MPMStateStruct, model: MPMModelStruct, p: int
):
    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig = wp.vec3(0.0)
    wp.svd3(F_trial, U, sig, V)

    epsilon = wp.vec3(
        wp.log(wp.max(wp.abs(sig[0]), 1e-14)),
        wp.log(wp.max(wp.abs(sig[1]), 1e-14)),
        wp.log(wp.max(wp.abs(sig[2]), 1e-14)),
    )
    sigma_out = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    tr = epsilon[0] + epsilon[1] + epsilon[2]  # + state.particle_Jp[p]
    epsilon_hat = epsilon - wp.vec3(tr / 3.0, tr / 3.0, tr / 3.0)
    epsilon_hat_norm = wp.length(epsilon_hat)
    delta_gamma = (
        epsilon_hat_norm
        + (3.0 * model.lam[p] + 2.0 * model.mu[p])
        / (2.0 * model.mu[p])
        * tr
        * model.alpha
    )

    if delta_gamma <= 0:
        F_elastic = F_trial

    if delta_gamma > 0 and tr > 0:
        F_elastic = U * wp.transpose(V)

    if delta_gamma > 0 and tr <= 0:
        H = epsilon - epsilon_hat * (delta_gamma / epsilon_hat_norm)
        s_new = wp.vec3(wp.exp(H[0]), wp.exp(H[1]), wp.exp(H[2]))

        F_elastic = U * wp.diag(s_new) * wp.transpose(V)
    return F_elastic


@wp.kernel
def compute_mu_lam_from_E_nu(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()
    model.mu[p] = model.E[p] / (2.0 * (1.0 + model.nu[p]))
    model.lam[p] = (
        model.E[p] * model.nu[p] / ((1.0 + model.nu[p]) * (1.0 - 2.0 * model.nu[p]))
    )


@wp.kernel
def zero_grid(state: MPMStateStruct, model: MPMModelStruct):
    grid_x, grid_y, grid_z = wp.tid()
    state.grid_m[grid_x, grid_y, grid_z] = 0.0
    state.grid_v_in[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)
    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)


@wp.func
def compute_dweight(
    model: MPMModelStruct, w: wp.mat33, dw: wp.mat33, i: int, j: int, k: int
):
    dweight = wp.vec3(
        dw[0, i] * w[1, j] * w[2, k],
        w[0, i] * dw[1, j] * w[2, k],
        w[0, i] * w[1, j] * dw[2, k],
    )
    return dweight * model.inv_dx


@wp.func
def update_cov(state: MPMStateStruct, p: int, grad_v: wp.mat33, dt: float):
    cov_n = wp.mat33(0.0)
    cov_n[0, 0] = state.particle_cov[p * 6]
    cov_n[0, 1] = state.particle_cov[p * 6 + 1]
    cov_n[0, 2] = state.particle_cov[p * 6 + 2]
    cov_n[1, 0] = state.particle_cov[p * 6 + 1]
    cov_n[1, 1] = state.particle_cov[p * 6 + 3]
    cov_n[1, 2] = state.particle_cov[p * 6 + 4]
    cov_n[2, 0] = state.particle_cov[p * 6 + 2]
    cov_n[2, 1] = state.particle_cov[p * 6 + 4]
    cov_n[2, 2] = state.particle_cov[p * 6 + 5]

    cov_np1 = cov_n + dt * (grad_v * cov_n + cov_n * wp.transpose(grad_v))
    
    # Clamp the values to prevent NaN
    
    state.particle_cov[p * 6] = cov_np1[0, 0]
    state.particle_cov[p * 6 + 1] = cov_np1[0, 1]
    state.particle_cov[p * 6 + 2] = cov_np1[0, 2]
    state.particle_cov[p * 6 + 3] = cov_np1[1, 1]
    state.particle_cov[p * 6 + 4] = cov_np1[1, 2]
    state.particle_cov[p * 6 + 5] = cov_np1[2, 2]


@wp.kernel
def p2g_apic_with_stress(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    # input given to p2g:   particle_stress
    #                       particle_x
    #                       particle_v
    #                       particle_C
    p = wp.tid()
    if state.particle_selection[p] == 0:
        stress = state.particle_stress[p]
        grid_pos = state.particle_x[p] * model.inv_dx
        base_pos_x = wp.int(grid_pos[0] - 0.5)
        base_pos_y = wp.int(grid_pos[1] - 0.5)
        base_pos_z = wp.int(grid_pos[2] - 0.5)
        fx = grid_pos - wp.vec3(
            wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z)
        )
        wa = wp.vec3(1.5) - fx
        wb = fx - wp.vec3(1.0)
        wc = fx - wp.vec3(0.5)
        w = wp.mat33(
            wp.cw_mul(wa, wa) * 0.5,
            wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
            wp.cw_mul(wc, wc) * 0.5,
        )
        dw = wp.mat33(fx - wp.vec3(1.5), -2.0 * (fx - wp.vec3(1.0)), fx - wp.vec3(0.5))

        grid_size_x = state.grid_v_in.shape[0]
        grid_size_y = state.grid_v_in.shape[1]
        grid_size_z = state.grid_v_in.shape[2]
        if  base_pos_x < 0 or base_pos_x >= grid_size_x - 2 or \
            base_pos_y < 0 or base_pos_y >= grid_size_y - 2 or \
            base_pos_z < 0 or base_pos_z >= grid_size_z - 2:
            return
        
        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    dpos = (
                        wp.vec3(wp.float(i), wp.float(j), wp.float(k)) - fx
                    ) * model.dx
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                
                    if  ix < 0 or ix >= grid_size_x or \
                        iy < 0 or iy >= grid_size_y or \
                        iz < 0 or iz >= grid_size_z:
                        continue

                    weight = w[0, i] * w[1, j] * w[2, k]  # tricubic interpolation
                    dweight = compute_dweight(model, w, dw, i, j, k)
                    C = state.particle_C[p]
                    # if model.rpic = 0, standard apic
                    C = (1.0 - model.rpic_damping) * C + model.rpic_damping / 2.0 * (
                        C - wp.transpose(C)
                    )
                    if model.rpic_damping < -0.001:
                        # standard pic
                        C = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

                    elastic_force = -state.particle_vol[p] * stress * dweight
                    v_in_add = (
                        weight
                        * state.particle_mass[p]
                        * (state.particle_v[p] + C * dpos)
                        + dt * elastic_force
                    )
                    wp.atomic_add(state.grid_v_in, ix, iy, iz, v_in_add)
                    wp.atomic_add(
                        state.grid_m, ix, iy, iz, weight * state.particle_mass[p]
                    )


# add gravity
@wp.kernel
def grid_normalization_and_gravity(
    state: MPMStateStruct, model: MPMModelStruct, dt: float
):
    grid_x, grid_y, grid_z = wp.tid()
    if state.grid_m[grid_x, grid_y, grid_z] > 1e-15:
        v_out = state.grid_v_in[grid_x, grid_y, grid_z] * (
            1.0 / state.grid_m[grid_x, grid_y, grid_z]
        )
        # add gravity
        v_out = v_out + dt * model.gravitational_accelaration
        state.grid_v_out[grid_x, grid_y, grid_z] = v_out


@wp.kernel
def g2p(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        grid_pos = state.particle_x[p] * model.inv_dx
        base_pos_x = wp.int(grid_pos[0] - 0.5)
        base_pos_y = wp.int(grid_pos[1] - 0.5)
        base_pos_z = wp.int(grid_pos[2] - 0.5)
        # Match g2p_src_dst: do not read OOB grid nodes. Previously this check
        # was commented out, so in-place g2p updated near-boundary particles
        # from illegal grid_v_out while the taped path froze them.
        if  base_pos_x < 0 or base_pos_x >= state.grid_v_out.shape[0] - 2 or \
            base_pos_y < 0 or base_pos_y >= state.grid_v_out.shape[1] - 2 or \
            base_pos_z < 0 or base_pos_z >= state.grid_v_out.shape[2] - 2:
            return
        fx = grid_pos - wp.vec3(
            wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z)
        )
        wa = wp.vec3(1.5) - fx
        wb = fx - wp.vec3(1.0)
        wc = fx - wp.vec3(0.5)
        w = wp.mat33(
            wp.cw_mul(wa, wa) * 0.5,
            wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
            wp.cw_mul(wc, wc) * 0.5,
        )
        dw = wp.mat33(fx - wp.vec3(1.5), -2.0 * (fx - wp.vec3(1.0)), fx - wp.vec3(0.5))
        new_v = wp.vec3(0.0, 0.0, 0.0)
        new_C = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        new_F = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        D = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                    # if  ix < 0 or ix >= state.grid_v_out.shape[0] or \
                    #     iy < 0 or iy >= state.grid_v_out.shape[1] or \
                    #     iz < 0 or iz >= state.grid_v_out.shape[2]:
                    dpos = wp.vec3(wp.float(i), wp.float(j), wp.float(k)) - fx
                    weight = w[0, i] * w[1, j] * w[2, k]  # tricubic interpolation
                    grid_v = state.grid_v_out[ix, iy, iz] # can be illegal access
                    new_v = new_v + grid_v * weight
                    new_C = new_C + wp.outer(grid_v, dpos) * (
                        weight * model.inv_dx * 4.0
                    )
                    dweight = compute_dweight(model, w, dw, i, j, k)
                    dv = wp.outer(grid_v, dweight)
                    new_F = new_F + dv
                    D = D + 0.5 * (dv + wp.transpose(dv))

        state.particle_v[p] = new_v
        state.particle_x[p] = state.particle_x[p] + dt * new_v
        state.particle_C[p] = new_C
        I33 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        F_tmp = (I33 + new_F * dt) * state.particle_F[p]
        state.particle_F_trial[p] = F_tmp
        
        # To support viscoplasticity
        
        state.particle_F_V_partial[p] = D
        F_V_tmp = (I33 + model.gamma[p] * state.particle_F_V_partial[p] * dt) * state.particle_F_V[p]
        state.particle_F_V_trial[p] = F_V_tmp
        F_total = F_tmp * F_V_tmp
        
        if model.update_cov_with_F:
            update_cov(state, p, F_total, dt)


# compute (Kirchhoff) stress = stress(returnMap(F_trial))
@wp.kernel
def compute_stress_from_F_trial(
    state: MPMStateStruct, model: MPMModelStruct, dt: float
):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        # apply return mapping
        if model.material == 1:  # metal
            state.particle_F[p] = von_mises_return_mapping(
                state.particle_F_trial[p], model, p
            )
        elif model.material == 2:  # sand
            state.particle_F[p] = sand_return_mapping(
                state.particle_F_trial[p], state, model, p
            )
        elif model.material == 3:  # visplas, with StVk+VM, no thickening
            state.particle_F[p] = viscoplasticity_return_mapping_with_StVK(
                state.particle_F_trial[p], model, p, dt
            )
        elif model.material == 5:
            state.particle_F[p] = von_mises_return_mapping_with_damage(
                state.particle_F_trial[p], model, p
            )
        elif model.material == 6:
            
            
            
            state.particle_F[p] = state.particle_F_trial[p]
            state.particle_F_V[p] = state.particle_F_V_trial[p]
        else:  # elastic
            state.particle_F[p] = state.particle_F_trial[p]

        # also compute stress here
        J = wp.determinant(state.particle_F[p])
        U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        sig = wp.vec3(0.0)
        wp.svd3(state.particle_F[p], U, sig, V)

        stress = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        
        if model.material == 0 or model.material == 5:
            stress = kirchoff_stress_FCR(
                state.particle_F[p], U, V, J, model.mu[p], model.lam[p]
            )
        if model.material == 1:
            stress = kirchoff_stress_StVK(
                state.particle_F[p], U, V, sig, model.mu[p], model.lam[p]
            )
        if model.material == 2:
            stress = kirchoff_stress_drucker_prager(
                state.particle_F[p], U, V, sig, model.mu[p], model.lam[p]
            )
        if model.material == 3:
            stress = kirchoff_stress_StVK(
                state.particle_F[p], U, V, sig, model.mu[p], model.lam[p]
            )
            
        if model.material == 6:
            # Visco-elastic model (Sec. III-C). J = det(F_E) is used for both terms; the
            # deformation gradients are updated in the standard MPM order (I + dt * grad v) F
            # (left multiplication), see F_tmp and F_V_tmp in g2p.
            stress_elastic = kirchoff_stress_FCR(
                state.particle_F[p], U, V, J, model.mu[p], model.lam[p]
            )
            stress_viscous = kirchoff_stress_V(
                state.particle_F_V_partial[p], J, model.eta[p]
            )
            stress = stress_elastic + stress_viscous
            

        stress = (stress + wp.transpose(stress)) / 2.0  # enfore symmetry
        state.particle_stress[p] = stress


@wp.kernel
def compute_cov_from_F(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()

    F = state.particle_F_trial[p]

    init_cov = wp.mat33(0.0)
    init_cov[0, 0] = state.particle_init_cov[p * 6]
    init_cov[0, 1] = state.particle_init_cov[p * 6 + 1]
    init_cov[0, 2] = state.particle_init_cov[p * 6 + 2]
    init_cov[1, 0] = state.particle_init_cov[p * 6 + 1]
    init_cov[1, 1] = state.particle_init_cov[p * 6 + 3]
    init_cov[1, 2] = state.particle_init_cov[p * 6 + 4]
    init_cov[2, 0] = state.particle_init_cov[p * 6 + 2]
    init_cov[2, 1] = state.particle_init_cov[p * 6 + 4]
    init_cov[2, 2] = state.particle_init_cov[p * 6 + 5]

    cov = F * init_cov * wp.transpose(F)

    # Clamp the values to prevent NaN
    
    state.particle_cov[p * 6] = cov[0, 0]
    state.particle_cov[p * 6 + 1] = cov[0, 1]
    state.particle_cov[p * 6 + 2] = cov[0, 2]
    state.particle_cov[p * 6 + 3] = cov[1, 1]
    state.particle_cov[p * 6 + 4] = cov[1, 2]
    state.particle_cov[p * 6 + 5] = cov[2, 2]


@wp.kernel
def compute_R_from_F(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()

    F = state.particle_F_trial[p]

    # polar svd decomposition
    U = wp.mat33(0.0)
    V = wp.mat33(0.0)
    sig = wp.vec3(0.0)
    wp.svd3(F, U, sig, V)

    if wp.determinant(U) < 0.0:
        U[0, 2] = -U[0, 2]
        U[1, 2] = -U[1, 2]
        U[2, 2] = -U[2, 2]

    if wp.determinant(V) < 0.0:
        V[0, 2] = -V[0, 2]
        V[1, 2] = -V[1, 2]
        V[2, 2] = -V[2, 2]

    # compute rotation matrix
    R = U * wp.transpose(V)
    state.particle_R[p] = wp.transpose(R)


@wp.kernel
def add_damping_via_grid(state: MPMStateStruct, scale: float):
    grid_x, grid_y, grid_z = wp.tid()
    state.grid_v_out[grid_x, grid_y, grid_z] = (
        state.grid_v_out[grid_x, grid_y, grid_z] * scale
    )


@wp.kernel
def apply_additional_params(
    state: MPMStateStruct,
    model: MPMModelStruct,
    params_modifier: MaterialParamsModifier,
):
    p = wp.tid()
    pos = state.particle_x[p]
    if (
        pos[0] > params_modifier.point[0] - params_modifier.size[0]
        and pos[0] < params_modifier.point[0] + params_modifier.size[0]
        and pos[1] > params_modifier.point[1] - params_modifier.size[1]
        and pos[1] < params_modifier.point[1] + params_modifier.size[1]
        and pos[2] > params_modifier.point[2] - params_modifier.size[2]
        and pos[2] < params_modifier.point[2] + params_modifier.size[2]
    ):
        model.E[p] = params_modifier.E
        model.nu[p] = params_modifier.nu
        model.eta[p] = params_modifier.eta
        model.gamma[p] = params_modifier.gamma
        state.particle_density[p] = params_modifier.density


@wp.kernel
def apply_additional_params_trans(
    state: MPMStateStruct,
    model: MPMModelStruct,
    params_modifier: MaterialParamsModifier,
):
    p = wp.tid()
    pos = state.particle_x[p]
    
    center = params_modifier.point
    size = params_modifier.size
    
    if (
        pos[0] > center[0] - size[0]
        and pos[0] < center[0] + size[0]
        and pos[1] > center[1] - size[1]
        and pos[1] < center[1] + size[1]
        and pos[2] > center[2] - size[2]
        and pos[2] < center[2] + size[2]
    ):
        dist_to_center = wp.vec3(
            abs(pos[0] - center[0]) / size[0],
            abs(pos[1] - center[1]) / size[1],
            abs(pos[2] - center[2]) / size[2]
        )
        
        max_dist = wp.max(dist_to_center)
        c = wp.float32(1.0) - max_dist
        
        model.E[p] = wp.exp(wp.log(params_modifier.E) * c + wp.log(model.E[p]) * (wp.float32(1.0) - c))
        model.nu[p] = wp.exp(wp.log(params_modifier.nu) * c + wp.log(model.nu[p]) * (wp.float32(1.0) - c))
        model.eta[p] = wp.exp(wp.log(params_modifier.eta) * c + wp.log(model.eta[p]) * (wp.float32(1.0) - c))
        model.gamma[p] = wp.exp(wp.log(params_modifier.gamma) * c + wp.log(model.gamma[p]) * (wp.float32(1.0) - c))
        state.particle_density[p] = wp.exp(wp.log(params_modifier.density) * c + wp.log(state.particle_density[p]) * (wp.float32(1.0) - c))


@wp.kernel
def selection_add_impulse_on_particles(
    state: MPMStateStruct, impulse_modifier: Impulse_modifier
):
    p = wp.tid()
    offset = state.particle_x[p] - impulse_modifier.point
    if (
        wp.abs(offset[0]) < impulse_modifier.size[0]
        and wp.abs(offset[1]) < impulse_modifier.size[1]
        and wp.abs(offset[2]) < impulse_modifier.size[2]
    ):
        impulse_modifier.mask[p] = 1
    else:
        impulse_modifier.mask[p] = 0


@wp.kernel
def selection_enforce_particle_velocity_translation(
    state: MPMStateStruct, velocity_modifier: ParticleVelocityModifier
):
    p = wp.tid()
    offset = state.particle_x[p] - velocity_modifier.point
    if (
        wp.abs(offset[0]) < velocity_modifier.size[0]
        and wp.abs(offset[1]) < velocity_modifier.size[1]
        and wp.abs(offset[2]) < velocity_modifier.size[2]
    ):
        velocity_modifier.mask[p] = 1
    else:
        velocity_modifier.mask[p] = 0


@wp.kernel
def selection_enforce_particle_velocity_cylinder(
    state: MPMStateStruct, velocity_modifier: ParticleVelocityModifier
):
    p = wp.tid()
    offset = state.particle_x[p] - velocity_modifier.point

    vertical_distance = wp.abs(wp.dot(offset, velocity_modifier.normal))

    horizontal_distance = wp.length(
        offset - wp.dot(offset, velocity_modifier.normal) * velocity_modifier.normal
    )
    if (
        vertical_distance < velocity_modifier.half_height_and_radius[0]
        and horizontal_distance < velocity_modifier.half_height_and_radius[1]
    ):
        velocity_modifier.mask[p] = 1
    else:
        velocity_modifier.mask[p] = 0


@wp.kernel()
def sum_array(x: wp.array(dtype=float), y: wp.array(dtype=float), z: wp.array(dtype=float)):
    tid = wp.tid()
    wp.atomic_add(z, 0, x[tid] * y[tid])
    

@wp.kernel()
def sum_vec3(x: wp.array(dtype=wp.vec3), y: wp.array(dtype=wp.vec3), z: wp.array(dtype=float)):
    tid = wp.tid()
    wp.atomic_add(z, 0, x[tid][0]*y[tid][0] + x[tid][1]*y[tid][1] + x[tid][2]*y[tid][2])
    
@wp.kernel()
def sum_mat33(x: wp.array(dtype=wp.mat33), y: wp.array(dtype=wp.mat33), z: wp.array(dtype=float)):
    tid = wp.tid()
    wp.atomic_add(z, 0, x[tid][0,0]*y[tid][0,0] + x[tid][0,1]*y[tid][0,1] + x[tid][0,2]*y[tid][0,2] + x[tid][1,0]*y[tid][1,0] + x[tid][1,1]*y[tid][1,1] + x[tid][1,2]*y[tid][1,2] + x[tid][2,0]*y[tid][2,0] + x[tid][2,1]*y[tid][2,1] + x[tid][2,2]*y[tid][2,2])


@wp.kernel()
def set_value(x: wp.array(dtype=float), y: wp.array(dtype=float)):
    tid = wp.tid()
    x[tid] = y[tid]


def wp_clamp(x, min, max):
    y = torch.clamp(wp.to_torch(x), min, max)
    wp.launch(kernel=set_value, dim=x.shape[0], inputs=[x, wp.from_torch(y)], device=x.device)
    
    
@wp.kernel()
def update_log_param(param: wp.array(dtype=float), grad: wp.array(dtype=float), lr: float, bound: float = 1.5, global_max: float = 1e9, global_min: float = 1e3):
    tid = wp.tid()
    log_param = wp.log10(param[tid])
    log_param -= grad[tid] * lr
    param[tid] = wp.clamp(wp.pow(10., log_param), wp.max(global_min, param[tid]/bound), wp.min(global_max, param[tid]*bound))

# use simple gradient descent
@wp.kernel()
def update_param(param: wp.array(dtype=float), grad: wp.array(dtype=float), lr: float, bound: float = 1.5, global_max: float = 1e9, global_min: float = 1e3):
    tid = wp.tid()
    grad_i = wp.clamp(grad[tid], -1e10, 1e10)
    param[tid] = wp.clamp(param[tid] - grad_i * lr, wp.max(global_min, param[tid]/bound), wp.min(global_max, param[tid]*bound))

    
@wp.kernel()
def smooth_loss(loss: wp.array(dtype=float), attr: wp.array(dtype=float), knn_array: wp.array(dtype=int)):
    tid = wp.tid()
    knn_idx = knn_array[tid]
    wp.atomic_add(loss, 0, wp.pow(attr[tid] - attr[knn_idx], 2.))


# --- write-out kernels for a Warp-safe multi-substep tape (no in-place x+=v) ---

@wp.kernel
def copy_particles_src_dst(src: MPMStateStruct, dst: MPMStateStruct):
    p = wp.tid()
    # Inactive particles are not written by stress/g2p. Active fields are
    # write-once in those kernels; copying them here would alias the tape.
    if src.particle_selection[p] != 0:
        dst.particle_x[p] = src.particle_x[p]
        dst.particle_v[p] = src.particle_v[p]
        dst.particle_C[p] = src.particle_C[p]
        dst.particle_F[p] = src.particle_F[p]
        dst.particle_F_trial[p] = src.particle_F_trial[p]
        dst.particle_F_V[p] = src.particle_F_V[p]
        dst.particle_F_V_partial[p] = src.particle_F_V_partial[p]
        dst.particle_F_V_trial[p] = src.particle_F_V_trial[p]
        dst.particle_stress[p] = src.particle_stress[p]


@wp.kernel
def zero_grid_state(state: MPMStateStruct):
    grid_x, grid_y, grid_z = wp.tid()
    state.grid_m[grid_x, grid_y, grid_z] = 0.0
    state.grid_v_in[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)
    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def stress_src_dst(src: MPMStateStruct, dst: MPMStateStruct, model: MPMModelStruct, dt: float):
    p = wp.tid()
    if src.particle_selection[p] == 0:
        dst.particle_F[p] = src.particle_F_trial[p]
        dst.particle_F_V[p] = src.particle_F_V_trial[p]
        J = wp.determinant(dst.particle_F[p])
        U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        sig = wp.vec3(0.0)
        wp.svd3(dst.particle_F[p], U, sig, V)
        stress = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if model.material == 6:
            stress_elastic = kirchoff_stress_FCR(
                dst.particle_F[p], U, V, J, model.mu[p], model.lam[p]
            )
            stress_viscous = kirchoff_stress_V(
                src.particle_F_V_partial[p], J, model.eta[p]
            )
            stress = stress_elastic + stress_viscous
        else:
            stress = kirchoff_stress_FCR(
                dst.particle_F[p], U, V, J, model.mu[p], model.lam[p]
            )
        stress = (stress + wp.transpose(stress)) / 2.0
        dst.particle_stress[p] = stress


@wp.kernel
def p2g_src_dst(
    src: MPMStateStruct,
    dst: MPMStateStruct,
    model: MPMModelStruct,
    dt: float,
    p_v: wp.array(dtype=wp.vec3),
):
    p = wp.tid()
    if src.particle_selection[p] == 0:
        stress = dst.particle_stress[p]
        grid_pos = src.particle_x[p] * model.inv_dx
        base_pos_x = wp.int(grid_pos[0] - 0.5)
        base_pos_y = wp.int(grid_pos[1] - 0.5)
        base_pos_z = wp.int(grid_pos[2] - 0.5)
        fx = grid_pos - wp.vec3(
            wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z)
        )
        wa = wp.vec3(1.5) - fx
        wb = fx - wp.vec3(1.0)
        wc = fx - wp.vec3(0.5)
        w = wp.mat33(
            wp.cw_mul(wa, wa) * 0.5,
            wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
            wp.cw_mul(wc, wc) * 0.5,
        )
        dw = wp.mat33(fx - wp.vec3(1.5), -2.0 * (fx - wp.vec3(1.0)), fx - wp.vec3(0.5))
        grid_size_x = dst.grid_v_in.shape[0]
        grid_size_y = dst.grid_v_in.shape[1]
        grid_size_z = dst.grid_v_in.shape[2]
        if base_pos_x < 0 or base_pos_x >= grid_size_x - 2 or \
           base_pos_y < 0 or base_pos_y >= grid_size_y - 2 or \
           base_pos_z < 0 or base_pos_z >= grid_size_z - 2:
            return
        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    dpos = (wp.vec3(wp.float(i), wp.float(j), wp.float(k)) - fx) * model.dx
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                    if ix < 0 or ix >= grid_size_x or \
                       iy < 0 or iy >= grid_size_y or \
                       iz < 0 or iz >= grid_size_z:
                        continue
                    weight = w[0, i] * w[1, j] * w[2, k]
                    dweight = compute_dweight(model, w, dw, i, j, k)
                    C = src.particle_C[p]
                    C = (1.0 - model.rpic_damping) * C + model.rpic_damping / 2.0 * (C - wp.transpose(C))
                    if model.rpic_damping < -0.001:
                        C = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    elastic_force = -src.particle_vol[p] * stress * dweight
                    v_in_add = weight * src.particle_mass[p] * (p_v[p] + C * dpos) + dt * elastic_force
                    wp.atomic_add(dst.grid_v_in, ix, iy, iz, v_in_add)
                    wp.atomic_add(dst.grid_m, ix, iy, iz, weight * src.particle_mass[p])


@wp.kernel
def g2p_src_dst(src: MPMStateStruct, dst: MPMStateStruct, model: MPMModelStruct, dt: float):
    p = wp.tid()
    if src.particle_selection[p] == 0:
        grid_pos = src.particle_x[p] * model.inv_dx
        base_pos_x = wp.int(grid_pos[0] - 0.5)
        base_pos_y = wp.int(grid_pos[1] - 0.5)
        base_pos_z = wp.int(grid_pos[2] - 0.5)
        fx = grid_pos - wp.vec3(
            wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z)
        )
        wa = wp.vec3(1.5) - fx
        wb = fx - wp.vec3(1.0)
        wc = fx - wp.vec3(0.5)
        w = wp.mat33(
            wp.cw_mul(wa, wa) * 0.5,
            wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
            wp.cw_mul(wc, wc) * 0.5,
        )
        dw = wp.mat33(fx - wp.vec3(1.5), -2.0 * (fx - wp.vec3(1.0)), fx - wp.vec3(0.5))
        if base_pos_x < 0 or base_pos_x >= dst.grid_v_out.shape[0] - 2 or \
           base_pos_y < 0 or base_pos_y >= dst.grid_v_out.shape[1] - 2 or \
           base_pos_z < 0 or base_pos_z >= dst.grid_v_out.shape[2] - 2:
            dst.particle_x[p] = src.particle_x[p]
            dst.particle_v[p] = src.particle_v[p]
            dst.particle_C[p] = src.particle_C[p]
            dst.particle_F_trial[p] = src.particle_F_trial[p]
            dst.particle_F_V_partial[p] = src.particle_F_V_partial[p]
            dst.particle_F_V_trial[p] = src.particle_F_V_trial[p]
            return
        new_v = wp.vec3(0.0, 0.0, 0.0)
        new_C = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        new_F = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        D = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                    dpos = wp.vec3(wp.float(i), wp.float(j), wp.float(k)) - fx
                    weight = w[0, i] * w[1, j] * w[2, k]
                    grid_v = dst.grid_v_out[ix, iy, iz]
                    new_v = new_v + grid_v * weight
                    new_C = new_C + wp.outer(grid_v, dpos) * (weight * model.inv_dx * 4.0)
                    dweight = compute_dweight(model, w, dw, i, j, k)
                    dv = wp.outer(grid_v, dweight)
                    new_F = new_F + dv
                    D = D + 0.5 * (dv + wp.transpose(dv))
        dst.particle_v[p] = new_v
        dst.particle_x[p] = src.particle_x[p] + dt * new_v
        dst.particle_C[p] = new_C
        I33 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        F_tmp = (I33 + new_F * dt) * dst.particle_F[p]
        dst.particle_F_trial[p] = F_tmp
        dst.particle_F_V_partial[p] = D
        F_V_tmp = (I33 + model.gamma[p] * D * dt) * dst.particle_F_V[p]
        dst.particle_F_V_trial[p] = F_V_tmp


@wp.kernel
def grid_norm_writeout(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    grid_x, grid_y, grid_z = wp.tid()
    m = state.grid_m[grid_x, grid_y, grid_z]
    if m > 1e-15:
        v_out = state.grid_v_in[grid_x, grid_y, grid_z] * (1.0 / m)
        v_out = v_out + dt * model.gravitational_accelaration
    else:
        v_out = wp.vec3(0.0, 0.0, 0.0)
    state.grid_v_out[grid_x, grid_y, grid_z] = v_out


@wp.kernel
def grid_scale_writeout(
    src: wp.array(dtype=wp.vec3, ndim=3),
    dst: wp.array(dtype=wp.vec3, ndim=3),
    scale: float,
):
    grid_x, grid_y, grid_z = wp.tid()
    dst[grid_x, grid_y, grid_z] = src[grid_x, grid_y, grid_z] * scale


@wp.kernel
def copy_grid_v(
    src: wp.array(dtype=wp.vec3, ndim=3),
    dst: wp.array(dtype=wp.vec3, ndim=3),
):
    grid_x, grid_y, grid_z = wp.tid()
    dst[grid_x, grid_y, grid_z] = src[grid_x, grid_y, grid_z]


@wp.kernel
def impulse_v_writeout(
    time: float,
    dt: float,
    src_v: wp.array(dtype=wp.vec3),
    dst_v: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    param: Impulse_modifier,
):
    p = wp.tid()
    v = src_v[p]
    if time >= param.start_time and time < param.end_time:
        if param.mask[p] == 1:
            impulse = wp.vec3(
                param.force[0] / mass[p],
                param.force[1] / mass[p],
                param.force[2] / mass[p],
            )
            v = v + impulse * dt
    dst_v[p] = v


@wp.kernel
def v_translation_writeout(
    time: float,
    src_v: wp.array(dtype=wp.vec3),
    dst_v: wp.array(dtype=wp.vec3),
    param: ParticleVelocityModifier,
):
    p = wp.tid()
    v = src_v[p]
    if time >= param.start_time and time < param.end_time:
        if param.mask[p] == 1:
            v = param.velocity
    dst_v[p] = v


@wp.kernel
def v_rotation_writeout(
    time: float,
    particle_x: wp.array(dtype=wp.vec3),
    src_v: wp.array(dtype=wp.vec3),
    dst_v: wp.array(dtype=wp.vec3),
    param: ParticleVelocityModifier,
):
    p = wp.tid()
    v = src_v[p]
    if time >= param.start_time and time < param.end_time:
        if param.mask[p] == 1:
            offset = particle_x[p] - param.point
            horizontal_distance = wp.length(
                offset - wp.dot(offset, param.normal) * param.normal
            )
            cosine = wp.dot(offset, param.horizontal_axis_1) / horizontal_distance
            theta = wp.acos(cosine)
            if wp.dot(offset, param.horizontal_axis_2) <= 0:
                theta = -theta
            axis1_scale = -horizontal_distance * wp.sin(theta) * param.rotation_scale
            axis2_scale = horizontal_distance * wp.cos(theta) * param.rotation_scale
            v = (
                axis1_scale * param.horizontal_axis_1
                + axis2_scale * param.horizontal_axis_2
                + param.translation_scale * param.normal
            )
    dst_v[p] = v


@wp.kernel
def cuboid_bc_writeout(
    time: float,
    dt: float,
    grid_v_src: wp.array(dtype=wp.vec3, ndim=3),
    grid_v_dst: wp.array(dtype=wp.vec3, ndim=3),
    model: MPMModelStruct,
    param: Dirichlet_collider,
):
    grid_x, grid_y, grid_z = wp.tid()
    v = grid_v_src[grid_x, grid_y, grid_z]
    if time >= param.start_time and time < param.end_time:
        offset = wp.vec3(
            float(grid_x) * model.dx - param.point[0],
            float(grid_y) * model.dx - param.point[1],
            float(grid_z) * model.dx - param.point[2],
        )
        if (
            wp.abs(offset[0]) < param.size[0]
            and wp.abs(offset[1]) < param.size[1]
            and wp.abs(offset[2]) < param.size[2]
        ):
            v = param.velocity
    elif param.reset == 1:
        if time < param.end_time + 15.0 * dt:
            v = wp.vec3(0.0, 0.0, 0.0)
    grid_v_dst[grid_x, grid_y, grid_z] = v


@wp.kernel
def bbox_bc_writeout(
    time: float,
    dt: float,
    grid_v_src: wp.array(dtype=wp.vec3, ndim=3),
    grid_v_dst: wp.array(dtype=wp.vec3, ndim=3),
    model: MPMModelStruct,
    param: Dirichlet_collider,
):
    grid_x, grid_y, grid_z = wp.tid()
    v = grid_v_src[grid_x, grid_y, grid_z]
    padding = 3
    if time >= param.start_time and time < param.end_time:
        if grid_x < padding and v[0] < 0:
            v = wp.vec3(0.0, v[1], v[2])
        if grid_x >= model.grid_dim_x - padding and v[0] > 0:
            v = wp.vec3(0.0, v[1], v[2])
        if grid_y < padding and v[1] < 0:
            v = wp.vec3(v[0], 0.0, v[2])
        if grid_y >= model.grid_dim_y - padding and v[1] > 0:
            v = wp.vec3(v[0], 0.0, v[2])
        if grid_z < padding and v[2] < 0:
            v = wp.vec3(v[0], v[1], 0.0)
        if grid_z >= model.grid_dim_z - padding and v[2] > 0:
            v = wp.vec3(v[0], v[1], 0.0)
    grid_v_dst[grid_x, grid_y, grid_z] = v


@wp.kernel
def surface_bc_writeout(
    time: float,
    dt: float,
    grid_v_src: wp.array(dtype=wp.vec3, ndim=3),
    grid_v_dst: wp.array(dtype=wp.vec3, ndim=3),
    model: MPMModelStruct,
    param: Dirichlet_collider,
):
    grid_x, grid_y, grid_z = wp.tid()
    v = grid_v_src[grid_x, grid_y, grid_z]
    if time >= param.start_time and time < param.end_time:
        offset = wp.vec3(
            float(grid_x) * model.dx - param.point[0],
            float(grid_y) * model.dx - param.point[1],
            float(grid_z) * model.dx - param.point[2],
        )
        n = wp.vec3(param.normal[0], param.normal[1], param.normal[2])
        dotproduct = wp.dot(offset, n)
        if dotproduct < 0.0:
            if param.surface_type == 0:
                v = wp.vec3(0.0, 0.0, 0.0)
            elif param.surface_type == 11:
                if float(grid_z) * model.dx < 0.4 or float(grid_z) * model.dx > 0.53:
                    v = wp.vec3(0.0, 0.0, 0.0)
                else:
                    v = wp.vec3(v[0], 0.0, v[2]) * 0.3
            else:
                normal_component = wp.dot(v, n)
                if param.surface_type == 1:
                    v = v - normal_component * n
                else:
                    v = v - wp.min(normal_component, 0.0) * n
                if normal_component < 0.0 and wp.length(v) > 1e-20:
                    v = wp.max(
                        0.0, wp.length(v) + normal_component * param.friction
                    ) * wp.normalize(v)
                v = wp.vec3(0.0, 0.0, 0.0)
    grid_v_dst[grid_x, grid_y, grid_z] = v