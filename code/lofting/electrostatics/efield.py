"""Electric field helpers.
"""
from __future__ import annotations

import numpy as np

K_E = 8.9875517873681764e9   # 1 / (4 pi eps0), N m^2 C^-2


def compute_E_at_point(
    r: np.ndarray,
    exclude_patch_id: int,
    patch_centers: np.ndarray,
    patch_charges: np.ndarray,
) -> np.ndarray:
    """Superposed point-charge electric field at position r.

    Parameters
    ----------
    r                : (3,) position vector (m)
    exclude_patch_id : 1-based patch id to omit (pass 0 to exclude nothing)
    patch_centers    : (N_p x 3) patch centres (m)
    patch_charges    : (N_p,) patch charges (C)

    Returns
    -------
    E : (3,) electric field vector (V/m)
    """
    d = r - patch_centers                   # (N_p x 3)
    r2 = np.sum(d * d, axis=1)             # (N_p,)

    q_eff = patch_charges.copy()

    if 1 <= exclude_patch_id <= len(patch_charges):
        q_eff[exclude_patch_id - 1] = 0.0  # 0-based

    # Guard numerically coincident patches
    bad = r2 < 1e-30
    q_eff[bad] = 0.0

    r2_safe = r2.copy()
    r2_safe[r2_safe < 1e-30] = 1.0         # avoid divide-by-zero; q_eff==0 there
    coef = q_eff / (r2_safe ** 1.5)        # (N_p,)

    E = K_E * (coef @ d)                   # (3,)
    return E


def compute_E_field_matrix(
    query_centers: np.ndarray,
    source_centers: np.ndarray,
    source_charges: np.ndarray,
) -> np.ndarray:
    """Vectorised Coulomb field at N_q points from N_s charges, no exclusion.

    Parameters
    ----------
    query_centers  : (N_q x 3)
    source_centers : (N_s x 3)
    source_charges : (N_s,)

    Returns
    -------
    E_mat : (N_q x 3)
    """
    N_q = query_centers.shape[0]
    N_s = source_centers.shape[0]
    source_charges = source_charges.ravel()

    if N_s == 0 or N_q == 0:
        return np.zeros((N_q, 3), dtype=np.float64)

    # d[i, s, c] = query[i, c] - source[s, c]
    d = query_centers[:, np.newaxis, :] - source_centers[np.newaxis, :, :]  # (N_q x N_s x 3)
    r2 = np.sum(d * d, axis=2)                                               # (N_q x N_s)
    r2_safe = np.maximum(r2, 1e-60)
    r3 = r2_safe ** 1.5

    coef = source_charges[np.newaxis, :] / r3   # (N_q x N_s)
    E_mat = K_E * np.sum(coef[:, :, np.newaxis] * d, axis=1)   # (N_q x 3)
    return E_mat


def compute_E_field_matrix_soft(
    query_centers: np.ndarray,
    source_centers: np.ndarray,
    source_charges: np.ndarray,
    source_eps2: np.ndarray,
) -> np.ndarray:
    """Plummer-softened Coulomb field at N_q points from N_s finite-size charges, no exclusion.

    Same as compute_E_field_matrix but each source j is a charged disk of its own size, so
    r^2 -> r^2 + eps2_j (eps2_j = A_j/(4 pi), i.e. softening length s_j = a_j/2 with a_j the
    equal-area disk radius). This removes the point-charge singularity for close query-source
    pairs; far away (r >> s) it reverts to the bare point charge. Matches the softened kernel
    used in transport (electron_beam_current._efield_soft) and loft (beam_loft_velocity), so a
    softened takeoff-force is consistent with those.

    Parameters
    ----------
    query_centers  : (N_q x 3)
    source_centers : (N_s x 3)
    source_charges : (N_s,)
    source_eps2    : (N_s,)  softening squared-length per source, eps2_j = A_j/(4 pi)

    Returns
    -------
    E_mat : (N_q x 3)
    """
    N_q = query_centers.shape[0]
    N_s = source_centers.shape[0]
    source_charges = source_charges.ravel()
    source_eps2 = np.asarray(source_eps2, dtype=np.float64).ravel()

    if N_s == 0 or N_q == 0:
        return np.zeros((N_q, 3), dtype=np.float64)

    d = query_centers[:, np.newaxis, :] - source_centers[np.newaxis, :, :]  # (N_q x N_s x 3)
    r2 = np.sum(d * d, axis=2) + source_eps2[np.newaxis, :]                  # (N_q x N_s) softened
    r3 = r2 ** 1.5

    coef = source_charges[np.newaxis, :] / r3   # (N_q x N_s)
    E_mat = K_E * np.sum(coef[:, :, np.newaxis] * d, axis=1)   # (N_q x 3)
    return E_mat
