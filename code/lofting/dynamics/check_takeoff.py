"""Three-stage quasi-static takeoff criterion.

Sign conventions:
  - axis_dir and xi_hat are oriented once by the lift_velocity check, then frozen.
  - Every torque contribution after that keeps the natural sign of cross(arm, force).
  - Stage 1 and 2 use patch-summed torque, not COM approximation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from lofting.config import Config
from lofting.geom.precompute import GeomData
from lofting.geom.contacts import ContactData
from lofting.electrostatics.efield import compute_E_field_matrix, compute_E_field_matrix_soft


SEQ_LIST = np.array([
    [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0],
], dtype=np.int64)   # 0-based contact indices


@dataclass
class TakeoffDiag:
    F_C_net: np.ndarray          # (3,) net Coulomb force on small grain
    F_C_patch: np.ndarray        # (N_p x 3) per-patch Coulomb force (zero for non-small patches)
    stage3_margin: np.ndarray    # (n_coh,)
    best_s1_margin: np.ndarray   # (n_coh,)
    best_s2_margin: np.ndarray   # (n_coh,)
    min_margin: np.ndarray       # (n_coh,)


def check_takeoff(
    state_charge: np.ndarray,
    state_potential: np.ndarray,
    geom: GeomData,
    contacts: ContactData,
    cfg: Config,
) -> tuple[np.ndarray, list, TakeoffDiag]:
    """Three-stage quasi-static takeoff criterion.

    Returns
    -------
    crossed_mask : (n_coh,) bool — True when all three stages pass
    sequences    : list of length n_coh; each entry is a dict with keys
                   first_break, second_break, pivot (1-based contact indices)
                   or None if not crossed
    ct_diag      : TakeoffDiag
    """
    n_coh = len(cfg.F_coh_list)
    crossed_mask = np.zeros(n_coh, dtype=bool)
    sequences: List[Optional[dict]] = [None] * n_coh

    # Small-grain patches (0-based)
    small_id_0 = contacts.small_id - 1
    small_patch_mask = geom.patch_grain_id == contacts.small_id
    small_patch_ids_0 = np.where(small_patch_mask)[0]
    r_small = geom.patch_centers[small_patch_ids_0]    # (n_sp x 3)
    q_small = state_charge[small_patch_ids_0]          # (n_sp,)

    # Source: active patches NOT on the small grain and NOT boundary
    source_mask = (geom.patch_grain_id != contacts.small_id) & (geom.patch_roles != 2)
    if getattr(cfg, 'soften_takeoff', False):
        # STRATA: same Plummer softening as transport/loft (eps2_j = A_j/(4 pi)), so the
        # takeoff force matches the loft-velocity force at contact. Bare point charge otherwise
        # (default).
        eps2_src = (geom.patch_areas[source_mask] / (4.0 * np.pi)
                    * getattr(cfg, 'soften_scale', 1.0) ** 2)
        E_patches = compute_E_field_matrix_soft(
            r_small,
            geom.patch_centers[source_mask],
            state_charge[source_mask],
            eps2_src,
        )   # (n_sp x 3)
    else:
        E_patches = compute_E_field_matrix(
            r_small,
            geom.patch_centers[source_mask],
            state_charge[source_mask],
        )   # (n_sp x 3)

    F_C_patch = q_small[:, np.newaxis] * E_patches    # (n_sp x 3)
    F_C_net = np.sum(F_C_patch, axis=0)               # (3,)

    # Global torques about origin
    m_S = contacts.m_S
    g_vec = np.array([0.0, 0.0, -m_S * cfg.g_surface])
    tau_C_global = np.sum(np.cross(r_small, F_C_patch), axis=0)
    tau_g_global = np.cross(contacts.r_S, g_vec)
    tau_CG_global = tau_C_global + tau_g_global
    F_CG_net = F_C_net + g_vec

    # --- Stage 1 precomputation ---
    s1_CG_proj = np.zeros(3, dtype=np.float64)
    s1_coh_proj = np.zeros(3, dtype=np.float64)

    for k in range(3):
        others = [i for i in range(3) if i != k]
        i_c, j_c = others[0], others[1]
        axis_ref = contacts.c[i_c]
        axis_dir = contacts.c[j_c] - contacts.c[i_c]
        axis_dir = axis_dir / np.linalg.norm(axis_dir)

        # Orient: positive torque lifts contact k
        lift_vel = np.cross(axis_dir, contacts.c[k] - axis_ref)
        if float(np.dot(lift_vel, np.array([0.0, 0.0, 1.0]))) < 0:
            axis_dir = -axis_dir

        tau_CG_ref = tau_CG_global - np.cross(axis_ref, F_CG_net)
        s1_CG_proj[k] = float(np.dot(tau_CG_ref, axis_dir))

        tau_coh_unit = np.cross(contacts.c[k] - axis_ref, -contacts.n_S[k])
        s1_coh_proj[k] = float(np.dot(tau_coh_unit, axis_dir))

    # --- Stage 2 precomputation ---
    n_seqs = 6
    s2_CG_proj = np.zeros(n_seqs, dtype=np.float64)
    s2_coh_proj = np.zeros(n_seqs, dtype=np.float64)

    for si in range(n_seqs):
        sb = int(SEQ_LIST[si, 1])   # 0-based second_break contact
        pv = int(SEQ_LIST[si, 2])   # 0-based pivot contact
        c_piv = contacts.c[pv]

        d_vec = contacts.c[sb] - c_piv
        raw = np.cross(d_vec, np.array([0.0, 0.0, 1.0]))
        if float(np.linalg.norm(raw)) < 1e-30:
            raw = np.cross(d_vec, np.array([1.0, 0.0, 0.0]))
        xi_hat = raw / np.linalg.norm(raw)

        lift_vel = np.cross(xi_hat, contacts.c[sb] - c_piv)
        if float(np.dot(lift_vel, np.array([0.0, 0.0, 1.0]))) < 0:
            xi_hat = -xi_hat

        tau_CG_piv = tau_CG_global - np.cross(c_piv, F_CG_net)
        s2_CG_proj[si] = float(np.dot(tau_CG_piv, xi_hat))

        tau_coh_unit = np.cross(contacts.c[sb] - c_piv, -contacts.n_S[sb])
        s2_coh_proj[si] = float(np.dot(tau_coh_unit, xi_hat))

    # Stage 3: force balance (F_coh-independent part)
    F_C_net_z = float(F_C_net[2])
    gravity_z = m_S * cfg.g_surface   # positive magnitude

    # --- Build full F_C_patch array (N_p x 3) ---
    F_C_patch_full = np.zeros((geom.N_patches, 3), dtype=np.float64)
    F_C_patch_full[small_patch_ids_0] = F_C_patch

    ct_diag = TakeoffDiag(
        F_C_net=F_C_net,
        F_C_patch=F_C_patch_full,
        stage3_margin=np.zeros(n_coh),
        best_s1_margin=np.zeros(n_coh),
        best_s2_margin=np.zeros(n_coh),
        min_margin=np.zeros(n_coh),
    )

    # --- Per-cohesion evaluation ---
    for k_coh in range(n_coh):
        F_coh = cfg.F_coh_list[k_coh]

        stage3_margin = F_C_net_z - gravity_z - F_coh * contacts.cos_theta_c
        ct_diag.stage3_margin[k_coh] = stage3_margin

        s1_margins = s1_CG_proj + F_coh * s1_coh_proj    # (3,)
        ct_diag.best_s1_margin[k_coh] = float(np.max(s1_margins))

        s2_margins = s2_CG_proj + F_coh * s2_coh_proj    # (n_seqs,)
        s1_pass = s1_margins[SEQ_LIST[:, 0]] > 0          # (n_seqs,) bool
        if np.any(s1_pass):
            ct_diag.best_s2_margin[k_coh] = float(np.max(s2_margins[s1_pass]))
        else:
            ct_diag.best_s2_margin[k_coh] = -math.inf

        ct_diag.min_margin[k_coh] = min(
            stage3_margin,
            ct_diag.best_s1_margin[k_coh],
            ct_diag.best_s2_margin[k_coh],
        )

        if stage3_margin <= 0:
            continue

        # Sequence search
        for si in range(n_seqs):
            fb = int(SEQ_LIST[si, 0])
            if s1_margins[fb] <= 0:
                continue
            if s2_margins[si] <= 0:
                continue
            crossed_mask[k_coh] = True
            sb = int(SEQ_LIST[si, 1])
            pv = int(SEQ_LIST[si, 2])
            sequences[k_coh] = {
                'first_break': fb + 1,    # 1-based
                'second_break': sb + 1,
                'pivot': pv + 1,
            }
            break

    # Verbose diagnostics
    if cfg.verbose:
        for k_coh in range(n_coh):
            s2_val = ct_diag.best_s2_margin[k_coh]
            s2_str = f"{s2_val:+.2e}" if not math.isinf(s2_val) else "    -Inf  "
            label = cfg.F_coh_labels[k_coh]
            print(
                f"    [takeoff {label:<8s}] S3={ct_diag.stage3_margin[k_coh]:+.2e} N  "
                f"S1={ct_diag.best_s1_margin[k_coh]:+.2e} Nm  "
                f"S2={s2_str} Nm  "
                f"min={ct_diag.min_margin[k_coh]:+.2e}"
                + ("  [CROSSED]" if crossed_mask[k_coh] else "")
            )

    return crossed_mask, sequences, ct_diag
