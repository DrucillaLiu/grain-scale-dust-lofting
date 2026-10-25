"""Identify support contacts for the small grain.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ContactData:
    small_id: int              # 1-based grain id of the small grain
    r_S: np.ndarray            # (3,) small grain centre
    bottom_ids: np.ndarray     # (3,) 1-based sorted ids of the three supporters
    r_bottom: np.ndarray       # (3 x 3) centres of supporting grains
    n_S: np.ndarray            # (3 x 3) unit vectors from each bottom grain toward small grain
    c: np.ndarray              # (3 x 3) contact-point positions
    cos_theta_c: float         # mean(n_S @ z_hat)
    m_S: float = 0.0           # small grain mass (kg); filled by driver after construction


def identify_support_contacts(
    grain_centers: np.ndarray,
    grain_types: np.ndarray,
    grain_radii: np.ndarray,
    R_S: float,
    R_L: float,
) -> ContactData:
    """Identify the three support contacts."""
    small_ids = np.where(grain_types == 3)[0]
    if len(small_ids) != 1:
        raise ValueError(f"Expected exactly one small grain (type==3), found {len(small_ids)}")
    small_idx = int(small_ids[0])   # 0-based
    small_id = small_idx + 1        # 1-based
    r_S = grain_centers[small_idx]

    bottom_mask = grain_types == 1
    bottom_idx_all = np.where(bottom_mask)[0]   # 0-based
    if len(bottom_idx_all) < 3:
        raise ValueError(f"Need at least 3 bottom grains, have {len(bottom_idx_all)}")

    diffs = grain_centers[bottom_idx_all] - r_S
    dists = np.linalg.norm(diffs, axis=1)

    order = np.argsort(dists)
    closest_three = order[:3]
    bottom_ids_sorted = np.sort(bottom_idx_all[closest_three])   # 0-based, sorted

    expected = R_L + R_S
    dist_sorted = dists[order[:3]]
    rel_err = np.abs(dist_sorted - expected) / expected
    if np.max(rel_err) > 1e-6:
        raise RuntimeError(
            f"Supporting bottom grains are at centre-to-centre distances "
            f"{dist_sorted} but expected {expected}. "
            f"Max relative error {np.max(rel_err):.2e} exceeds tolerance 1e-6."
        )

    if len(order) >= 4:
        next_gap = (dists[order[3]] - dists[order[2]]) / expected
        if next_gap < 1e-3:
            import warnings
            warnings.warn(
                f"Fourth-closest bottom grain is only {next_gap:.2e} R_contact away "
                f"from the third; the supporting triple may be ambiguous.",
                RuntimeWarning,
            )

    r_bottom = grain_centers[bottom_ids_sorted]   # (3 x 3)
    n_S = r_S - r_bottom                          # (3 x 3)
    norms = np.linalg.norm(n_S, axis=1, keepdims=True)
    n_S = n_S / norms
    c = r_S - R_S * n_S
    z_hat = np.array([0.0, 0.0, 1.0])
    cos_theta_c = float(np.mean(n_S @ z_hat))

    return ContactData(
        small_id=small_id,
        r_S=r_S.copy(),
        bottom_ids=bottom_ids_sorted + 1,    # 1-based
        r_bottom=r_bottom.copy(),
        n_S=n_S.copy(),
        c=c.copy(),
        cos_theta_c=cos_theta_c,
    )
