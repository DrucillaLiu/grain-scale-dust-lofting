"""HCP microcavity geometry generator.
generate_icosphere sub-function).

Critical CP-1 invariant: icosphere vertex ordering must be bit-identical to
the reference implementation.  The unique-rounding step uses numpy.round(v * 1e10) / 1e10 with
numpy.unique(..., axis=0, return_inverse=True) — exact analogue of the reference implementation's
unique(round(v*1e10)/1e10, 'rows').
"""
from __future__ import annotations

import math
import numpy as np
from typing import Tuple

# ---------------------------------------------------------------------------
# Public types for the per-element surface description
# ---------------------------------------------------------------------------

class PatchArray:
    """Flat storage for all patches (equivalent to the reference implementation Patches struct array)."""

    def __init__(self):
        self.ids: list[int] = []
        self.grain_ids: list[int] = []
        self.types: list[int] = []      # grain_type (1=bottom, 2=top, 3=small)
        self.centers: list[np.ndarray] = []   # 1x3 each
        self.normals: list[np.ndarray] = []   # 1x3 each
        self.areas: list[float] = []
        self.v1: list[np.ndarray] = []
        self.v2: list[np.ndarray] = []
        self.v3: list[np.ndarray] = []

    def append(self, pid, grain_id, grain_type, center, normal, area, v1, v2, v3):
        self.ids.append(pid)
        self.grain_ids.append(grain_id)
        self.types.append(grain_type)
        self.centers.append(center)
        self.normals.append(normal)
        self.areas.append(area)
        self.v1.append(v1)
        self.v2.append(v2)
        self.v3.append(v3)

    def __len__(self):
        return len(self.ids)


# ---------------------------------------------------------------------------
# Icosphere generator  (port of generate_icosphere nested function in the reference implementation)
# ---------------------------------------------------------------------------

def generate_icosphere(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an icosphere with n subdivision levels.

    Returns (v, f):
        v : (N_v x 3) float64 unit-sphere vertex coordinates
        f : (N_f x 3) int64  0-based face vertex indices

    The unique-deduplication uses round(v * 1e10) / 1e10 exactly as in the reference implementation,
    preserving vertex ordering for CP-1 equivalence.
    """
    t = (1.0 + math.sqrt(5.0)) / 2.0
    v = np.array([
        [-1,  t,  0], [ 1,  t,  0], [-1, -t,  0], [ 1, -t,  0],
        [ 0, -1,  t], [ 0,  1,  t], [ 0, -1, -t], [ 0,  1, -t],
        [ t,  0, -1], [ t,  0,  1], [-t,  0, -1], [-t,  0,  1],
    ], dtype=np.float64)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    v = v / norms

    # the reference implementation 1-based face indices converted to 0-based
    f = np.array([
        [ 0,11, 5], [ 0, 5, 1], [ 0, 1, 7], [ 0, 7,10], [ 0,10,11],
        [ 1, 5, 9], [ 5,11, 4], [11,10, 2], [10, 7, 6], [ 7, 1, 8],
        [ 3, 9, 4], [ 3, 4, 2], [ 3, 2, 6], [ 3, 6, 8], [ 3, 8, 9],
        [ 4, 9, 5], [ 2, 4,11], [ 6, 2,10], [ 8, 6, 7], [ 9, 8, 1],
    ], dtype=np.int64)

    for _ in range(n):
        f_new_list = []
        for j in range(len(f)):
            v1 = v[f[j, 0]]
            v2 = v[f[j, 1]]
            v3 = v[f[j, 2]]
            a = (v1 + v2) / 2.0
            b = (v2 + v3) / 2.0
            c = (v3 + v1) / 2.0
            a = a / np.linalg.norm(a)
            b = b / np.linalg.norm(b)
            c = c / np.linalg.norm(c)

            idx_base = len(v)
            v = np.vstack([v, a, b, c])
            ia, ib, ic = idx_base, idx_base + 1, idx_base + 2

            f_new_list.append([f[j, 0], ia, ic])
            f_new_list.append([f[j, 1], ib, ia])
            f_new_list.append([f[j, 2], ic, ib])
            f_new_list.append([ia,       ib, ic])

        f_new = np.array(f_new_list, dtype=np.int64)

        # Deduplicate vertices with the same rounding as the reference implementation:
        # unique(round(v * 1e10) / 1e10, 'rows') → returns sorted unique rows + ic
        v_rounded = np.round(v * 1e10) / 1e10
        v_unique, ic = np.unique(v_rounded, axis=0, return_inverse=True)
        v = v_unique
        f = ic[f_new]

    return v, f


# ---------------------------------------------------------------------------
# Microcavity geometry generator
# ---------------------------------------------------------------------------

def generate_microcavity_geometry_small(
    R_L: float,
    R_S: float,
    Res: int,
    R_cutoff: float,
    include_top: bool = True,
    grid_size: int = 3,
    active_factor: float = 1.3,
) -> Tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate the HCP microcavity geometry.

    include_top=True (default) builds the validated TWO-layer cavity (bottom + top large
    grains, small grain in the T0 vacancy) — the BURIED-grain
    control. include_top=False deletes the top layer ENTIRELY (no charge source AND no shadow)
    so the small grain's crown is genuinely EXPOSED to the beam over a bottom-only cradle —
    the surface-grain config that reproduces the ground-experiment loft. (The earlier
    single-layer was a *fake* single layer: the top grains were boundary, contributing no
    charge but still shadowing the small grain in the line-of-sight illumination test.)

    Returns
    -------
    Patches       : PatchArray with all patch data
    grain_centers : (N_g x 3) float64
    grain_types   : (N_g,) int64  (1=bottom, 2=top, 3=small)
    grain_radii   : (N_g,) float64
    grain_roles   : (N_g,) int64  (1=active, 2=boundary, 3=small)
    """
    d = 2.0 * R_L
    vec_u = np.array([d, 0.0, 0.0])
    vec_v = np.array([d * math.cos(math.radians(60)), d * math.sin(math.radians(60)), 0.0])
    dz_layer = d * math.sqrt(2.0 / 3.0)

    # grid_size: half-width of the (2n+1)x(2n+1) hexagonal lattice of cradle grains. Default 3
    # (7x7 -> <=49 bottom grains) reproduces every earlier result bit-for-bit; raise it only for
    # the assumption-8 domain-convergence study.
    i_range = np.arange(-grid_size, grid_size + 1)
    j_range = np.arange(-grid_size, grid_size + 1)
    # meshgrid with indexing='xy' matches the reference implementation meshgrid(i,j)
    i_grid, j_grid = np.meshgrid(i_range, j_range)

    Bx = i_grid * vec_u[0] + j_grid * vec_v[0]
    By = i_grid * vec_u[1] + j_grid * vec_v[1]
    Bz = np.zeros_like(Bx)

    shift_x = (vec_u[0] + vec_v[0]) / 3.0
    shift_y = (vec_u[1] + vec_v[1]) / 3.0
    Tx = Bx + shift_x
    Ty = By + shift_y
    Tz = np.ones_like(Tx) * dz_layer

    Bx = Bx - shift_x
    By = By - shift_y
    Tx = Tx - shift_x
    Ty = Ty - shift_y

    grain_centers_list = []
    grain_types_list = []
    grain_radii_list = []

    # Bottom grains
    for k in range(Bx.size):
        bx = Bx.flat[k]
        by = By.flat[k]
        bz = Bz.flat[k]
        dist = math.sqrt(bx ** 2 + by ** 2)
        if dist < R_cutoff + 1e-9:
            grain_centers_list.append([bx, by, bz])
            grain_types_list.append(1)
            grain_radii_list.append(R_L)

    # Top grains (exclude T0 vacancy at origin). Skipped entirely for the exposed surface-grain
    # config (include_top=False) so the small grain is neither charged-screened nor shadowed.
    if include_top:
        for k in range(Tx.size):
            tx = Tx.flat[k]
            ty = Ty.flat[k]
            tz = Tz.flat[k]
            dist = math.sqrt(tx ** 2 + ty ** 2)
            if dist < 0.5 * R_L:
                continue   # T0 vacancy at the origin. Threshold is RELATIVE (was an absolute 1e-6 m,
                # which wrongly deleted the whole inner top-grain ring once 2*R_L < 1 um, e.g. the
                # 460 nm beam grains -> 6 missing top grains, top layer mis-flagged boundary). The
                # nearest real top grain is at 2*R_L, so 0.5*R_L skips only T0 at every scale.
            if dist < R_cutoff + 1e-9:
                grain_centers_list.append([tx, ty, tz])
                grain_types_list.append(2)
                grain_radii_list.append(R_L)

    grain_centers = np.array(grain_centers_list, dtype=np.float64)
    grain_types = np.array(grain_types_list, dtype=np.int64)
    grain_radii = np.array(grain_radii_list, dtype=np.float64)

    # Small grain position
    bottom_mask = grain_types == 1
    dists_bot = np.sqrt(grain_centers[bottom_mask, 0] ** 2 + grain_centers[bottom_mask, 1] ** 2)
    r_xy_support = np.min(dists_bot)
    slant_dist = R_L + R_S
    if r_xy_support >= slant_dist:
        raise RuntimeError("Geometry Error: Small grain falls through the gap!")
    h_small = math.sqrt(slant_dist ** 2 - r_xy_support ** 2)

    grain_centers = np.vstack([grain_centers, [0.0, 0.0, h_small]])
    grain_types = np.append(grain_types, 3)
    grain_radii = np.append(grain_radii, R_S)

    N_g = len(grain_types)

    # Grain roles (1=active, 2=boundary, 3=small) — active if within active_factor*d of the axis.
    # Default 1.3 (rings 1-2 active). Raise it to enlarge the active region for a
    # domain-size convergence test (e.g. 1.7 -> rings 1-3 active, outer ring boundary).
    dist_xy = np.sqrt(grain_centers[:, 0] ** 2 + grain_centers[:, 1] ** 2)
    grain_roles = np.ones(N_g, dtype=np.int64)
    grain_roles[(grain_types != 3) & (dist_xy >= active_factor * d)] = 2
    grain_roles[grain_types == 3] = 3

    print(f"Geometry Generated: {N_g} Total Grains.")

    # Build patch array
    Patches = PatchArray()
    patch_count = 0

    v_unit, f_unit = generate_icosphere(Res)

    for k in range(N_g):
        C = grain_centers[k]
        R = grain_radii[k]

        v = v_unit * R + C   # (N_v x 3)

        for m in range(len(f_unit)):
            v1 = v[f_unit[m, 0]]
            v2 = v[f_unit[m, 1]]
            v3 = v[f_unit[m, 2]]

            patch_count += 1
            ctr = (v1 + v2 + v3) / 3.0
            n_vec = ctr - C
            n_vec = n_vec / np.linalg.norm(n_vec)
            edge1 = v2 - v1
            edge2 = v3 - v1
            area = 0.5 * np.linalg.norm(np.cross(edge1, edge2))

            Patches.append(
                pid=patch_count,
                grain_id=k + 1,          # 1-based grain id (matches the reference implementation)
                grain_type=int(grain_types[k]),
                center=ctr.copy(),
                normal=n_vec.copy(),
                area=float(area),
                v1=v1.copy(),
                v2=v2.copy(),
                v3=v3.copy(),
            )

    print(f"Equal-Area Mesh Generated: {len(Patches)} Patches.")
    return Patches, grain_centers, grain_types, grain_radii, grain_roles
