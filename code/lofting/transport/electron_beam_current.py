"""Directed monoenergetic electron-beam collection current (ground-experiment mode).

Reproduces the charging source of a lab dust-loft experiment: a parallel, monoenergetic
electron beam (e.g. 10 eV) arriving from a fixed direction (gun at beam_theta above the
sample) charges insulating grains by PURE STICKING — every collected primary deposits
-e, with no backscatter and no secondary electrons. There are no plasma ions and no
secondary emission: the directed beam is the only source, and it charges with J_net = -J_beam.

Stage 1a (this file) — GEOMETRIC line-of-sight collection with the monoenergetic
retarding self-limit:
  * A patch collects the beam only if it faces the beam AND has clear line of sight
    (calculate_illumination at the beam angle). Projected-area factor = cos(normal, beam).
  * Collection current density on a lit patch = beam_flux * cos(normal, beam).
  * Monoenergetic retarding self-limit: an E_beam electron reaches a patch at surface
    potential phi (<0) only if E_beam > e|phi|. Sharp cutoff -> charging saturates near
    phi = -E_beam/e (the stopping potential).

Stage 1b (later) will add Born/RK4 deflection so beam electrons deflected by the charged
grains can reach shadowed / microcavity faces — that is where any non-trivial loft
mechanism is expected to emerge, so it is kept OUT of this geometric baseline on purpose.

Sign convention: J_beam >= 0 is the magnitude of electrons arriving (a collection
current). The driver applies dQ/dt = J_net*A with J_net = -J_beam (charges negative).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from lofting.config import Config
from lofting.geom.generate import PatchArray
from lofting.geom.precompute import GeomData
from lofting.transport.illumination import calculate_illumination
from lofting.transport.raytrace import check_ray_with_landing
# L_MAX is the path-length budget after which a trajectory counts as lost. The beam integrates
# with its own _efield_soft / integrate_batch_adaptive below.
L_MAX = 60e-6       # path-length budget before a trajectory counts as lost

_K_E = 8.9875517873681764e9


@njit(cache=True)
def _efield_soft(rx, ry, rz, pc, q, eps2, excl):
    """E-field from FINITE-size patch charges: each patch j is a charged disk of its own size,
    so r^2 -> r^2 + eps2[j] removes the point-charge singularity (eps2[j] = A_j/pi). Far away
    (r >> eps) this is the bare point charge (deflection unchanged); near a patch the field is
    finite, so the -E_beam/e stopping potential has a well-defined equipotential AT the surface
    and the beam reflects there instead of geometrically over-shooting into the grain."""
    Ex = 0.0; Ey = 0.0; Ez = 0.0
    for j in range(pc.shape[0]):
        if j == excl:
            continue
        qj = q[j]
        if qj == 0.0:
            continue
        dx = rx - pc[j, 0]; dy = ry - pc[j, 1]; dz = rz - pc[j, 2]
        r2 = dx * dx + dy * dy + dz * dz + eps2[j]
        inv = qj / (r2 * math.sqrt(r2))
        Ex += inv * dx; Ey += inv * dy; Ez += inv * dz
    return _K_E * Ex, _K_E * Ey, _K_E * Ez


@njit(cache=True)
def _phi_soft(rx, ry, rz, pc, q, eps2, excl):
    p = 0.0
    for j in range(pc.shape[0]):
        if j == excl:
            continue
        qj = q[j]
        if qj == 0.0:
            continue
        dx = rx - pc[j, 0]; dy = ry - pc[j, 1]; dz = rz - pc[j, 2]
        p += qj / math.sqrt(dx * dx + dy * dy + dz * dz + eps2[j])
    return _K_E * p


@njit(cache=True, parallel=True)
def integrate_batch_adaptive(starts, v0s, pc, q, eps2, gc, gr,
                             ds_max, ds_min, kfac, L_max, max_steps, z_sky, z_void, qm):
    """RK4 with CONTINUOUS distance-adaptive ds (ds = kfac*dist_to_nearest_grain, clamped to
    [ds_min, ds_max]). Lets a trajectory start cm away (large ds in the field-free region) and
    refine to sub-nm near the grains in one integration, so the -E_beam/e stopping potential is
    enforced by the trajectory itself (the electron reflects at the -10 V equipotential before
    landing). Same RK4 body as the validated integrate_batch; ONLY the ds rule differs. No source
    exclusion (excl=-1) — the path feels the target face's own charge."""
    n = starts.shape[0]
    kind = np.full(n, 3, np.int64)
    grain = np.full(n, -1, np.int64)
    r_pre = np.zeros((n, 3)); v_pre = np.zeros((n, 3))
    edrift = np.zeros(n); nsteps = np.zeros(n, np.int64)
    N_g = gc.shape[0]
    for i in prange(n):
        rx = starts[i, 0]; ry = starts[i, 1]; rz = starts[i, 2]
        vx = v0s[i, 0]; vy = v0s[i, 1]; vz = v0s[i, 2]
        e0 = 0.5 * (vx * vx + vy * vy + vz * vz) + qm * _phi_soft(rx, ry, rz, pc, q, eps2, -1)
        e_char = 0.5 * (vx * vx + vy * vy + vz * vz) + abs(qm * _phi_soft(rx, ry, rz, pc, q, eps2, -1)) + 1e-30
        plen = 0.0; dmin = ds_max / kfac; done = False
        for s in range(max_steps):
            ds_l = kfac * dmin
            if ds_l < ds_min:
                ds_l = ds_min
            elif ds_l > ds_max:
                ds_l = ds_max
            ax, ay, az = _efield_soft(rx, ry, rz, pc, q, eps2, -1); ax *= qm; ay *= qm; az *= qm
            vmag = math.sqrt(vx * vx + vy * vy + vz * vz); amag = math.sqrt(ax * ax + ay * ay + az * az)
            dt = ds_l / (vmag + math.sqrt(ds_l * amag) + 1e-30)
            k1rx = vx; k1ry = vy; k1rz = vz; k1vx = ax; k1vy = ay; k1vz = az
            e2x, e2y, e2z = _efield_soft(rx + .5 * dt * k1rx, ry + .5 * dt * k1ry, rz + .5 * dt * k1rz, pc, q, eps2, -1)
            k2rx = vx + .5 * dt * k1vx; k2ry = vy + .5 * dt * k1vy; k2rz = vz + .5 * dt * k1vz
            k2vx = qm * e2x; k2vy = qm * e2y; k2vz = qm * e2z
            e3x, e3y, e3z = _efield_soft(rx + .5 * dt * k2rx, ry + .5 * dt * k2ry, rz + .5 * dt * k2rz, pc, q, eps2, -1)
            k3rx = vx + .5 * dt * k2vx; k3ry = vy + .5 * dt * k2vy; k3rz = vz + .5 * dt * k2vz
            k3vx = qm * e3x; k3vy = qm * e3y; k3vz = qm * e3z
            e4x, e4y, e4z = _efield_soft(rx + dt * k3rx, ry + dt * k3ry, rz + dt * k3rz, pc, q, eps2, -1)
            k4rx = vx + dt * k3vx; k4ry = vy + dt * k3vy; k4rz = vz + dt * k3vz
            k4vx = qm * e4x; k4vy = qm * e4y; k4vz = qm * e4z
            nrx = rx + dt / 6.0 * (k1rx + 2 * k2rx + 2 * k3rx + k4rx)
            nry = ry + dt / 6.0 * (k1ry + 2 * k2ry + 2 * k3ry + k4ry)
            nrz = rz + dt / 6.0 * (k1rz + 2 * k2rz + 2 * k3rz + k4rz)
            nvx = vx + dt / 6.0 * (k1vx + 2 * k2vx + 2 * k3vx + k4vx)
            nvy = vy + dt / 6.0 * (k1vy + 2 * k2vy + 2 * k3vy + k4vy)
            nvz = vz + dt / 6.0 * (k1vz + 2 * k2vz + 2 * k3vz + k4vz)
            plen += math.sqrt((nrx - rx) ** 2 + (nry - ry) ** 2 + (nrz - rz) ** 2)
            dmin = 1e9; hit_g = -1
            for g in range(N_g):
                dist = math.sqrt((nrx - gc[g, 0]) ** 2 + (nry - gc[g, 1]) ** 2 + (nrz - gc[g, 2]) ** 2) - gr[g]
                if dist < dmin:
                    dmin = dist
                if dist <= 0.0:
                    hit_g = g
            if hit_g >= 0:
                kind[i] = 0; grain[i] = hit_g
                r_pre[i, 0] = rx; r_pre[i, 1] = ry; r_pre[i, 2] = rz
                v_pre[i, 0] = vx; v_pre[i, 1] = vy; v_pre[i, 2] = vz
                done = True
            elif nrz > z_sky and nvz > 0.0:
                kind[i] = 1; done = True
            elif nrz < z_void and nvz < 0.0:
                kind[i] = 2; done = True
            elif plen > L_max:
                done = True
            rx = nrx; ry = nry; rz = nrz; vx = nvx; vy = nvy; vz = nvz
            if done:
                ef = 0.5 * (vx * vx + vy * vy + vz * vz) + qm * _phi_soft(rx, ry, rz, pc, q, eps2, -1)
                edrift[i] = abs(ef - e0) / e_char; nsteps[i] = s + 1
                break
    return kind, grain, r_pre, v_pre, edrift, nsteps


def electron_beam_rk4(
    state_charge: np.ndarray,
    state_potential: np.ndarray,
    geom: GeomData,
    patches: PatchArray,
    cfg: Config,
) -> tuple[np.ndarray, dict]:
    """Exact-trajectory electron-beam collection — the RK4 reference for Stage 1b.

    Same beam-tube model as electron_beam_single_kick, but each tube's electron is
    integrated by the RK4 reference integrator
    instead of a single Born kick. The RK4 follows the full curved path in the frozen
    charge field, so it captures BOTH the transverse deflection AND the longitudinal
    retarding self-consistently — an electron that cannot climb a grain's negative
    potential is reflected and counted as lost (no separate gate needed). This is the
    most-trustworthy transport when the 10 eV beam meets ~-10 V grains (strong-deflection
    regime where the Born single-kick is least valid); use it to validate / replace Born.

    """
    illum, is_lit, beam_vec = calculate_illumination(
        patches, geom.grain_centers, geom.grain_radii,
        cfg.beam_theta_deg, cfg.beam_phi_deg,
    )
    A = geom.patch_areas
    v_beam = math.sqrt(2.0 * cfg.beam_energy_eV * cfg.e / cfg.m_e)
    qm = -cfg.e / cfg.m_e
    epsilon = cfg.epsilon_frac * cfg.R_S
    z_sky = float(np.max(geom.grain_centers[:, 2] + geom.grain_radii)) + 1e-12
    z_void = float(np.min(geom.grain_centers[:, 2] - geom.grain_radii)) - 1e-12

    charge_eff = np.asarray(state_charge, dtype=np.float64).copy()
    charge_eff[geom.boundary_patch_ids - 1] = 0.0
    # Dielectric control (option 3): a surface charge on a dielectric grain produces a reduced
    # near-field in vacuum (~x2/(1+eps_r)); the screened electron self-limits at MORE real charge.
    # We model this by scaling the TRANSPORT field only (charge_eff); the real state_charge and the
    # loft force (check_takeoff, eps0/Gauss far-field) are untouched. eps_r=1 -> factor 1 (vacuum).
    charge_eff *= 2.0 / (1.0 + getattr(cfg, 'beam_epsilon_r', 1.0))

    lit_ids = np.where(illum > 0.0)[0]
    I_P = cfg.beam_flux * illum[lit_ids] * A[lit_ids]
    # Start at the REAL gun: 5 cm of HEIGHT above the sample along the 45-deg beam (slant
    # distance = height/cos(theta)). The electron carries the full E_beam there (phi ~ 0 at the
    # cm scale), so its energy-conserving trajectory enforces the -E_beam/e stopping potential by
    # itself -- no launch-energy fudge, no separate gate. The distance-adaptive integrator makes
    # the cm start cheap (mm steps in the field-free region, sub-nm at the grains).
    L_gun = cfg.beam_gun_height / max(math.cos(math.radians(cfg.beam_theta_deg)), 1e-6)
    starts = geom.patch_centers[lit_ids] + beam_vec * L_gun
    v0s = np.tile((-v_beam) * beam_vec, (len(lit_ids), 1))
    # FINITE-size patch charges: each patch is a uniformly charged disk of radius a=sqrt(A/pi).
    # The Plummer softening eps=a/2 (eps2 = A/(4 pi)) reproduces the disk's finite self-potential
    # q/(2 pi eps0 a) at the surface, so the -10 V stopping potential caps each face at the RIGHT
    # charge (a model improvement, not a gate). Far patches (r >> eps) are the bare point charge,
    # so the deflection is unchanged.
    eps2 = (A / (4.0 * math.pi)).astype(np.float64) * getattr(cfg, 'soften_scale', 1.0) ** 2
    ds_max, ds_min, kfac = 1.0e-3, getattr(cfg, 'beam_ds_min', 0.5e-9), 0.2
    kind, grain, r_pre, v_pre, edr, _ = integrate_batch_adaptive(
        starts, v0s, geom.patch_centers, charge_eff, eps2,
        geom.grain_centers, geom.grain_radii,
        ds_max, ds_min, kfac, 1.5 * L_gun, 200000, z_sky, z_void, qm)

    I_collect = np.zeros(geom.N_patches, dtype=np.float64)
    n_deflected = n_reflected = n_lost = 0
    I_lost = 0.0
    for i in range(len(lit_ids)):
        if kind[i] != 0:                              # reflected (could not climb) or escaped
            n_reflected += 1; n_lost += 1; I_lost += I_P[i]
            continue
        vv = v_pre[i] / np.linalg.norm(v_pre[i])
        out = check_ray_with_landing(r_pre[i], vv, L_MAX, geom, epsilon, z_sky, z_void)
        if out.type == 'patch':
            Q = out.patch_id - 1
            I_collect[Q] += I_P[i]
            if Q != int(lit_ids[i]):
                n_deflected += 1
        else:
            n_lost += 1; I_lost += I_P[i]

    J_beam = I_collect / A
    I_in = float(I_P.sum())
    diag = {
        'beam_vec': beam_vec, 'illum': illum, 'n_lit': int(len(lit_ids)),
        'n_deflected': n_deflected, 'n_reflected': n_reflected, 'n_lost': n_lost,
        'I_in': I_in, 'I_collected': float(I_collect.sum()), 'I_lost': I_lost,
        'edrift_max': float(edr.max()) if len(edr) else 0.0,
        'current_balance_err': (abs(I_in - float(I_collect.sum()) - I_lost) / I_in)
                               if I_in > 0 else 0.0,
    }
    return J_beam, diag
