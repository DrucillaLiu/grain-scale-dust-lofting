"""Ray-tracing stack.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from lofting.geom.precompute import GeomData
from lofting.transport.numba_kernels import (
    check_ray_nb, _NUMBA_RAYTRACE_OK,
)


@dataclass
class RayOutcome:
    type: str              # 'patch' | 'sky' | 'void'
    patch_id: int          # 1-based global patch id (only if type=='patch', else -1)
    cos_land: float        # |dot(face_normal, direction)| (only if 'patch')
    t: float               # distance to landing / max_dist
    intersection_point: np.ndarray   # (3,)


# ---------------------------------------------------------------------------
# check_ray_to_space
# ---------------------------------------------------------------------------

def check_ray_to_space(
    p_start: np.ndarray,
    p_end: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    self_id: int,          # 1-based grain id to exclude
) -> bool:
    """True if the segment p_start → p_end is unobstructed.
    self_id is 1-based to match the reference implementation convention.
    """
    ray_vec = p_end - p_start
    ray_len = float(np.linalg.norm(ray_vec))
    if ray_len < 1e-30:
        return True
    ray_dir = ray_vec / ray_len

    N_g = len(centers)
    L = centers - p_start                       # (N_g x 3)
    t_ca = L @ ray_dir                          # (N_g,)
    d2 = np.sum(L * L, axis=1) - t_ca ** 2     # (N_g,)
    r2 = radii ** 2                              # (N_g,)

    for g in range(N_g):
        if g + 1 == self_id:    # skip self grain (1-based)
            continue
        if t_ca[g] < 0:
            continue
        if d2[g] > r2[g] * (1.0 - 1e-9):
            continue
        # Entry distance
        t_hc = math.sqrt(max(0.0, r2[g] - d2[g]))
        t0 = t_ca[g] - t_hc
        if t0 > 1e-9 and t0 < ray_len:
            return False

    return True


# ---------------------------------------------------------------------------
# check_ray_geometric
# ---------------------------------------------------------------------------

def check_ray_geometric(
    start: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    grain_centers: np.ndarray,
    grain_radii: np.ndarray,
    exclude_grain_id: int,   # 1-based
) -> bool:
    """True if the straight ray is open (no blocker within max_dist).
    Grain-level exclusion is correct here (outgoing cast; self-grain hit suppressed).
    """
    p_end = start + direction * max_dist
    return check_ray_to_space(start, p_end, grain_centers, grain_radii, exclude_grain_id)


# ---------------------------------------------------------------------------
# check_ray_with_landing  (NO grain-level exclusion)
# ---------------------------------------------------------------------------

def _classify_endpoint(
    start: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    z_sky: float,
    z_void: float,
) -> RayOutcome:
    end_pt = start + direction * max_dist
    if end_pt[2] >= z_sky:
        t = 'sky'
    else:
        t = 'void'
    return RayOutcome(type=t, patch_id=-1, cos_land=0.0, t=max_dist, intersection_point=end_pt)


def check_ray_with_landing(
    start: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    geom: GeomData,
    epsilon: float,
    z_sky_threshold: float,
    z_void_threshold: float,
) -> RayOutcome:
    """Trace a ray and classify its outcome as 'patch', 'sky', or 'void'.
    NO grain-level exclusion.

    Uses Numba JIT (check_ray_nb) when available; falls back to numpy.
    """
    if _NUMBA_RAYTRACE_OK:
        out_type, patch_id, cos_land, t = check_ray_nb(
            float(start[0]),    float(start[1]),    float(start[2]),
            float(direction[0]), float(direction[1]), float(direction[2]),
            float(max_dist), float(epsilon),
            float(z_sky_threshold), float(z_void_threshold),
            geom.grain_centers, geom.grain_radii,
            geom.faces_v1_flat, geom.faces_v2_flat, geom.faces_v3_flat,
            geom.face_normals_flat, geom.face_patch_ids_flat,
            geom.grain_face_start,
        )
        it = int(out_type)
        if it == 0:    # patch
            return RayOutcome(
                type='patch', patch_id=int(patch_id),
                cos_land=float(cos_land), t=float(t),
                intersection_point=start + direction * float(t),
            )
        elif it == 1:  # sky
            return RayOutcome(type='sky', patch_id=-1, cos_land=0.0, t=float(t),
                              intersection_point=start + direction * float(t))
        else:          # void
            return RayOutcome(type='void', patch_id=-1, cos_land=0.0, t=float(t),
                              intersection_point=start + direction * float(t))

    # --- Numpy fallback ---
    grain_centers = geom.grain_centers
    grain_radii = geom.grain_radii
    N_g = geom.N_grains

    cand_grain = []
    cand_t0 = []

    for g in range(N_g):
        L = grain_centers[g] - start
        t_ca = float(np.dot(L, direction))
        Lmag2 = float(np.dot(L, L))
        r2 = grain_radii[g] ** 2
        d2 = Lmag2 - t_ca ** 2
        if d2 > r2:
            continue
        t_hc = math.sqrt(max(0.0, r2 - d2))
        t0 = t_ca - t_hc
        t1 = t_ca + t_hc
        if t1 < epsilon:
            continue
        if t0 > max_dist:
            continue
        cand_grain.append(g)
        cand_t0.append(max(t0, 0.0))

    if not cand_grain:
        return _classify_endpoint(start, direction, max_dist, z_sky_threshold, z_void_threshold)

    order = np.argsort(cand_t0)
    cand_grain = [cand_grain[i] for i in order]
    cand_t0 = [cand_t0[i] for i in order]

    best_t = max_dist + 1.0
    best_patch_id = -1
    best_cos_land = 0.0
    best_inter_pt = np.zeros(3)

    for ci in range(len(cand_grain)):
        if cand_t0[ci] >= best_t:
            break

        g_id = cand_grain[ci]
        v1 = geom.faces_v1[g_id]
        v2 = geom.faces_v2[g_id]
        v3 = geom.faces_v3[g_id]
        fpids = geom.face_patch_id[g_id]
        fnorms = geom.face_normal[g_id]

        edge1 = v2 - v1
        edge2 = v3 - v1

        d0, d1, d2_ = direction[0], direction[1], direction[2]
        h = np.column_stack([
            d1 * edge2[:, 2] - d2_ * edge2[:, 1],
            d2_ * edge2[:, 0] - d0 * edge2[:, 2],
            d0 * edge2[:, 1] - d1 * edge2[:, 0],
        ])
        a = np.sum(edge1 * h, axis=1)
        parallel = np.abs(a) < 1e-30
        a_safe = a.copy()
        a_safe[parallel] = 1.0
        f = 1.0 / a_safe
        s_vec = start - v1
        u = f * np.sum(s_vec * h, axis=1)
        q = np.column_stack([
            s_vec[:, 1] * edge1[:, 2] - s_vec[:, 2] * edge1[:, 1],
            s_vec[:, 2] * edge1[:, 0] - s_vec[:, 0] * edge1[:, 2],
            s_vec[:, 0] * edge1[:, 1] - s_vec[:, 1] * edge1[:, 0],
        ])
        v_param = f * (q @ direction)
        t_param = f * np.sum(edge2 * q, axis=1)

        valid = (
            ~parallel
            & (u >= 0) & (u <= 1)
            & (v_param >= 0) & ((u + v_param) <= 1)
            & (t_param > epsilon)
            & (t_param <= max_dist)
        )

        if np.any(valid):
            t_valid = t_param[valid]
            idx_valid = np.where(valid)[0]
            k_local = int(np.argmin(t_valid))
            t_min = float(t_valid[k_local])
            if t_min < best_t:
                best_t = t_min
                k = idx_valid[k_local]
                best_patch_id = int(fpids[k])
                best_cos_land = float(abs(np.dot(fnorms[k], direction)))
                best_inter_pt = start + direction * t_min

    if best_patch_id > 0 and best_t <= max_dist:
        return RayOutcome(
            type='patch', patch_id=best_patch_id,
            cos_land=best_cos_land, t=best_t,
            intersection_point=best_inter_pt,
        )

    return _classify_endpoint(start, direction, max_dist, z_sky_threshold, z_void_threshold)
