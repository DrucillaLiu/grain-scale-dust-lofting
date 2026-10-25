"""Solar illumination (shadow test).
"""
from __future__ import annotations

import math
import numpy as np
from typing import Tuple

from lofting.geom.generate import PatchArray


def calculate_illumination(
    patches: PatchArray,
    grain_centers: np.ndarray,
    grain_radii: np.ndarray,
    theta_deg: float,
    phi_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-patch illumination factor and boolean Is_Lit.

    Parameters
    ----------
    patches       : PatchArray from geometry generator
    grain_centers : (N_g x 3)
    grain_radii   : (N_g,)
    theta_deg     : solar zenith angle (deg)
    phi_deg       : solar azimuth angle (deg)

    Returns
    -------
    Illumination_Factor : (N_p,) cosine factor [0, cos_alpha]
    Is_Lit              : (N_p,) bool
    Sun_Vec             : (3,) unit vector pointing TO the sun
    """
    Sun_Vec = np.array([
        math.sin(math.radians(theta_deg)) * math.cos(math.radians(phi_deg)),
        math.sin(math.radians(theta_deg)) * math.sin(math.radians(phi_deg)),
        math.cos(math.radians(theta_deg)),
    ], dtype=np.float64)
    Sun_Vec = Sun_Vec / np.linalg.norm(Sun_Vec)

    N_p = len(patches)
    N_g = len(grain_centers)
    Illumination_Factor = np.zeros(N_p, dtype=np.float64)
    Is_Lit = np.zeros(N_p, dtype=bool)

    RayDir = Sun_Vec
    Centers = grain_centers
    Radii = grain_radii

    for i in range(N_p):
        normal = patches.normals[i]
        center = patches.centers[i]
        grain_id = patches.grain_ids[i]   # 1-based

        cos_alpha = float(np.dot(normal, Sun_Vec))
        if cos_alpha <= 0.0:
            continue

        # Shadow ray
        Origin = center + normal * 1e-9
        is_blocked = False

        L = Centers - Origin                            # (N_g x 3)
        t_ca = L @ RayDir                               # (N_g,)
        d2 = np.sum(L * L, axis=1) - t_ca ** 2         # (N_g,)
        r2 = Radii ** 2                                  # (N_g,)

        for g in range(N_g):
            if g + 1 == grain_id:   # skip own grain (1-based comparison)
                continue
            if t_ca[g] < 0:
                continue
            # SIZE-BUG FIX (2026-06-08): same as check_ray_to_space — the absolute
            # `r2[g] - 1e-12` makes a 1-um grain (r2=1e-12) cast NO sun-shadow while a
            # 25-um grain does, breaking scale-invariance of the lit fraction. Use a
            # scale-relative grazing epsilon so solid grains shadow regardless of size.
            if d2[g] < r2[g] * (1.0 - 1e-9):
                is_blocked = True
                break

        if not is_blocked:
            Illumination_Factor[i] = cos_alpha
            Is_Lit[i] = True

    print(f"Total lit patches: {int(np.sum(Is_Lit))}")
    return Illumination_Factor, Is_Lit, Sun_Vec
