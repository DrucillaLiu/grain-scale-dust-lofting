"""Precompute per-grain face caches from the PatchArray.

GeomData is the flat per-element cache every other module consumes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from lofting.geom.generate import PatchArray


@dataclass
class GeomData:
    """Flat + per-grain geometry cache ."""
    grain_centers: np.ndarray    # (N_g x 3)
    grain_radii: np.ndarray      # (N_g,)
    grain_roles: np.ndarray      # (N_g,) int64: 1=active 2=boundary 3=small
    N_grains: int
    N_patches: int

    # Per-grain face lists (list of length N_g, each element is an ndarray)
    faces_v1: List[np.ndarray]   # faces_v1[g] : (Nf_g x 3)
    faces_v2: List[np.ndarray]
    faces_v3: List[np.ndarray]
    face_patch_id: List[np.ndarray]   # (Nf_g,) int64 1-based patch ids
    face_normal: List[np.ndarray]     # (Nf_g x 3)

    # Flat arrays
    patch_centers: np.ndarray    # (N_p x 3)
    patch_normals: np.ndarray    # (N_p x 3)
    patch_areas: np.ndarray      # (N_p,)
    patch_grain_id: np.ndarray   # (N_p,) int64 1-based

    # Role fields
    patch_roles: np.ndarray      # (N_p,) int64
    boundary_patch_ids: np.ndarray  # (N_bnd,) 1-based indices

    # Flat (CSR-style) face arrays for Numba ray-tracing
    # grain_face_start[g] .. grain_face_start[g+1] indexes grain g's faces
    faces_v1_flat: np.ndarray      # (total_faces, 3) float64
    faces_v2_flat: np.ndarray
    faces_v3_flat: np.ndarray
    face_normals_flat: np.ndarray  # (total_faces, 3) float64
    face_patch_ids_flat: np.ndarray  # (total_faces,) int32, 1-based
    grain_face_start: np.ndarray   # (N_grains+1,) int32


def precompute_patch_faces(
    patches: PatchArray,
    grain_centers: np.ndarray,
    grain_radii: np.ndarray,
    grain_roles: Optional[np.ndarray] = None,
) -> GeomData:
    """Build flat + per-grain geometry cache from PatchArray.
    grain_roles is optional (default: all active).
    """
    N_p = len(patches)
    N_g = len(grain_centers)

    if grain_roles is None:
        grain_roles = np.ones(N_g, dtype=np.int64)
    else:
        grain_roles = np.asarray(grain_roles, dtype=np.int64).ravel()

    # Flat arrays
    patch_centers = np.zeros((N_p, 3), dtype=np.float64)
    patch_normals = np.zeros((N_p, 3), dtype=np.float64)
    patch_areas = np.zeros(N_p, dtype=np.float64)
    patch_grain_id = np.zeros(N_p, dtype=np.int64)

    for i in range(N_p):
        patch_centers[i] = patches.centers[i]
        patch_normals[i] = patches.normals[i]
        patch_areas[i] = patches.areas[i]
        patch_grain_id[i] = patches.grain_ids[i]  # 1-based

    # Per-grain face lists
    counts = np.zeros(N_g, dtype=np.int64)
    for i in range(N_p):
        g = patch_grain_id[i] - 1   # 0-based grain index
        counts[g] += 1

    faces_v1 = [np.zeros((counts[g], 3)) for g in range(N_g)]
    faces_v2 = [np.zeros((counts[g], 3)) for g in range(N_g)]
    faces_v3 = [np.zeros((counts[g], 3)) for g in range(N_g)]
    face_patch_id = [np.zeros(counts[g], dtype=np.int64) for g in range(N_g)]
    face_normal = [np.zeros((counts[g], 3)) for g in range(N_g)]

    cursor = np.zeros(N_g, dtype=np.int64)
    for i in range(N_p):
        g = patch_grain_id[i] - 1
        k = cursor[g]
        faces_v1[g][k] = patches.v1[i]
        faces_v2[g][k] = patches.v2[i]
        faces_v3[g][k] = patches.v3[i]
        face_patch_id[g][k] = i + 1    # 1-based patch id
        face_normal[g][k] = patches.normals[i]
        cursor[g] += 1

    # Patch roles: each patch inherits its grain's role
    patch_roles = grain_roles[patch_grain_id - 1]  # (N_p,)
    boundary_patch_ids = np.where(patch_roles == 2)[0] + 1   # 1-based

    # Build flat (CSR-style) face arrays for Numba ray-tracing
    total_faces = sum(counts)
    grain_face_start = np.zeros(N_g + 1, dtype=np.int32)
    for g in range(N_g):
        grain_face_start[g + 1] = grain_face_start[g] + counts[g]

    faces_v1_flat      = np.empty((total_faces, 3), dtype=np.float64)
    faces_v2_flat      = np.empty((total_faces, 3), dtype=np.float64)
    faces_v3_flat      = np.empty((total_faces, 3), dtype=np.float64)
    face_normals_flat  = np.empty((total_faces, 3), dtype=np.float64)
    face_patch_ids_flat = np.empty(total_faces, dtype=np.int32)

    for g in range(N_g):
        s = int(grain_face_start[g])
        e = int(grain_face_start[g + 1])
        faces_v1_flat[s:e]       = faces_v1[g]
        faces_v2_flat[s:e]       = faces_v2[g]
        faces_v3_flat[s:e]       = faces_v3[g]
        face_normals_flat[s:e]   = face_normal[g]
        face_patch_ids_flat[s:e] = face_patch_id[g].astype(np.int32)

    return GeomData(
        grain_centers=grain_centers.copy(),
        grain_radii=grain_radii.copy(),
        grain_roles=grain_roles,
        N_grains=N_g,
        N_patches=N_p,
        faces_v1=faces_v1,
        faces_v2=faces_v2,
        faces_v3=faces_v3,
        face_patch_id=face_patch_id,
        face_normal=face_normal,
        patch_centers=patch_centers,
        patch_normals=patch_normals,
        patch_areas=patch_areas,
        patch_grain_id=patch_grain_id,
        patch_roles=patch_roles,
        boundary_patch_ids=boundary_patch_ids,
        faces_v1_flat=faces_v1_flat,
        faces_v2_flat=faces_v2_flat,
        faces_v3_flat=faces_v3_flat,
        face_normals_flat=face_normals_flat,
        face_patch_ids_flat=face_patch_ids_flat,
        grain_face_start=grain_face_start,
    )
