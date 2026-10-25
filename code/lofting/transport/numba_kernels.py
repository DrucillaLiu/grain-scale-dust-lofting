"""Numba JIT kernels for the Born integration and ray-tracing hot paths.

Two groups of kernels:

1. born_integrate_nb  - the single-kick transport inner loop.
2. check_ray_nb       — full Möller-Trumbore ray tracer; replaces the Python
                        loop + numpy MT in check_ray_with_landing.

All kernels use nogil=True so Python threads can run them concurrently.
Compile-at-import ensures no first-call latency.

Callers check _NUMBA_OK / _NUMBA_RAYTRACE_OK before calling and fall back to
the pure-numpy implementations when Numba is unavailable.
"""
from __future__ import annotations

import numpy as np

_NUMBA_OK          = False
_NUMBA_RAYTRACE_OK = False
_NUMBA_PRANGE_OK   = False

# ---------------------------------------------------------------------------
# Helper: outcome type codes (must match precompute_pe._TYPE_* constants)
# ---------------------------------------------------------------------------
RT_PATCH = np.int8(0)
RT_SKY   = np.int8(1)
RT_VOID  = np.int8(2)

try:
    import numba as nb

    # -----------------------------------------------------------------------
    # Born integration kernel
    # -----------------------------------------------------------------------
    K_E_NB = 8.9875517873681764e9
    # warm-up Born kernel
    _d_pc = np.zeros((4, 3), dtype=np.float64)
    _d_q  = np.zeros(4, dtype=np.float64)
    _d_r  = np.zeros(3, dtype=np.float64)
    _d_h  = np.array([0., 0., 1.], dtype=np.float64)
    born_integrate_nb(_d_r, _d_h, 0, _d_pc, _d_q, 2, 1e-6)
    _NUMBA_OK = True

    # -----------------------------------------------------------------------
    # Ray-tracing kernel — scalar Möller-Trumbore over flat face arrays
    # -----------------------------------------------------------------------

    @nb.njit(nogil=True)
    def check_ray_nb(
        ox: float, oy: float, oz: float,      # ray origin
        dx: float, dy: float, dz: float,      # ray direction (unit)
        max_dist: float,
        epsilon: float,
        z_sky: float,
        z_void: float,
        grain_centers: np.ndarray,            # (N_g, 3) float64
        grain_radii:   np.ndarray,            # (N_g,)   float64
        faces_v1: np.ndarray,                 # (F, 3)   float64
        faces_v2: np.ndarray,
        faces_v3: np.ndarray,
        face_normals: np.ndarray,             # (F, 3)   float64
        face_patch_ids: np.ndarray,           # (F,)     int32, 1-based
        grain_face_start: np.ndarray,         # (N_g+1,) int32
    ):
        """Full ray tracer. Returns (out_type, patch_id, cos_land, t).

        out_type: 0=patch  1=sky  2=void
        patch_id: 1-based global id (meaningful only when out_type==0)
        """
        N_g = len(grain_radii)

        # --- Pass 1: ray-sphere broad-phase (sorted by entry distance) ---
        # Collect up to N_g candidates in two small fixed-size buffers
        cand_g  = nb.typed.List.empty_list(nb.int64)
        cand_t0 = nb.typed.List.empty_list(nb.float64)

        for g in range(N_g):
            Lx = grain_centers[g, 0] - ox
            Ly = grain_centers[g, 1] - oy
            Lz = grain_centers[g, 2] - oz
            t_ca = Lx * dx + Ly * dy + Lz * dz
            Lmag2 = Lx * Lx + Ly * Ly + Lz * Lz
            r2 = grain_radii[g] * grain_radii[g]
            d2 = Lmag2 - t_ca * t_ca
            if d2 > r2:
                continue
            t_hc_sq = r2 - d2
            if t_hc_sq < 0.0:
                t_hc_sq = 0.0
            t_hc = t_hc_sq ** 0.5
            t0 = t_ca - t_hc
            t1 = t_ca + t_hc
            if t1 < epsilon:
                continue
            if t0 > max_dist:
                continue
            entry = t0 if t0 > 0.0 else 0.0
            # insertion sort into cand by entry distance
            inserted = False
            for ci in range(len(cand_t0)):
                if entry < cand_t0[ci]:
                    cand_g.insert(ci, nb.int64(g))
                    cand_t0.insert(ci, entry)
                    inserted = True
                    break
            if not inserted:
                cand_g.append(nb.int64(g))
                cand_t0.append(entry)

        if len(cand_g) == 0:
            # No grain hit — classify endpoint
            end_z = oz + dz * max_dist
            if end_z >= z_sky:
                return nb.int8(1), nb.int32(-1), 0.0, max_dist   # sky
            else:
                return nb.int8(2), nb.int32(-1), 0.0, max_dist   # void

        # --- Pass 2: Möller-Trumbore per candidate grain ---
        best_t       = max_dist + 1.0
        best_pid     = nb.int32(-1)
        best_cos     = 0.0

        for ci in range(len(cand_g)):
            if cand_t0[ci] >= best_t:
                break   # no closer hit possible

            g = cand_g[ci]
            fi_start = int(grain_face_start[g])
            fi_end   = int(grain_face_start[g + 1])

            for fi in range(fi_start, fi_end):
                # Möller-Trumbore (scalar)
                e1x = faces_v2[fi, 0] - faces_v1[fi, 0]
                e1y = faces_v2[fi, 1] - faces_v1[fi, 1]
                e1z = faces_v2[fi, 2] - faces_v1[fi, 2]
                e2x = faces_v3[fi, 0] - faces_v1[fi, 0]
                e2y = faces_v3[fi, 1] - faces_v1[fi, 1]
                e2z = faces_v3[fi, 2] - faces_v1[fi, 2]

                hx = dy * e2z - dz * e2y
                hy = dz * e2x - dx * e2z
                hz = dx * e2y - dy * e2x
                a  = e1x * hx + e1y * hy + e1z * hz
                if abs(a) < 1e-30:
                    continue
                f  = 1.0 / a
                sx = ox - faces_v1[fi, 0]
                sy = oy - faces_v1[fi, 1]
                sz = oz - faces_v1[fi, 2]
                u  = f * (sx * hx + sy * hy + sz * hz)
                if u < 0.0 or u > 1.0:
                    continue
                qx = sy * e1z - sz * e1y
                qy = sz * e1x - sx * e1z
                qz = sx * e1y - sy * e1x
                v  = f * (dx * qx + dy * qy + dz * qz)
                if v < 0.0 or u + v > 1.0:
                    continue
                t = f * (e2x * qx + e2y * qy + e2z * qz)
                if t <= epsilon or t > max_dist:
                    continue
                if t < best_t:
                    best_t   = t
                    best_pid = face_patch_ids[fi]
                    nx = face_normals[fi, 0]
                    ny = face_normals[fi, 1]
                    nz = face_normals[fi, 2]
                    cos_v = dx * nx + dy * ny + dz * nz
                    best_cos = cos_v if cos_v >= 0.0 else -cos_v

        if best_pid > 0 and best_t <= max_dist:
            return nb.int8(0), best_pid, best_cos, best_t   # patch

        end_z = oz + dz * max_dist
        if end_z >= z_sky:
            return nb.int8(1), nb.int32(-1), 0.0, max_dist   # sky
        else:
            return nb.int8(2), nb.int32(-1), 0.0, max_dist   # void

    # Warm-up: compile check_ray_nb with minimal dummy geometry
    _g_c  = np.array([[0., 0., 2e-6]], dtype=np.float64)
    _g_r  = np.array([1e-6], dtype=np.float64)
    _fv1  = np.array([[[-1e-6, -1e-6, 1e-6]]], dtype=np.float64).reshape(1, 3)
    _fv2  = np.array([[[1e-6, -1e-6, 1e-6]]], dtype=np.float64).reshape(1, 3)
    _fv3  = np.array([[[0., 1e-6, 1e-6]]], dtype=np.float64).reshape(1, 3)
    _fn   = np.array([[0., 0., -1.]], dtype=np.float64)
    _fpid = np.array([1], dtype=np.int32)
    _gfs  = np.array([0, 1], dtype=np.int32)
    check_ray_nb(0., 0., 0., 0., 0., 1., 1e-3, 1e-9, 5e-6, -5e-6,
                 _g_c, _g_r, _fv1, _fv2, _fv3, _fn, _fpid, _gfs)
    _NUMBA_RAYTRACE_OK = True
    # Warm-up both prange kernels with tiny dummy data
    _N1   = 2
    _pc   = np.zeros((2, 3)); _pn = np.zeros((2, 3)); _pn[:, 2] = 1.
    _sv   = np.array([[0., 0., 1.]]); _ce = np.zeros(2)
    _orf  = np.array([0], dtype=np.int64); _ors = np.array([0, 1, 1], dtype=np.int32)
    _vb   = np.array([0., 1.]); _wb = np.array([0., 1.])
    _W    = np.zeros((2, 2)); _acc = np.zeros(2); _fsk = np.zeros(2)
    _fvd  = np.zeros(2); _raw = np.zeros(2)
    beam_pass2_prange(_pc, _pn, _sv, _ce, _orf, _ors, _vb, _wb,
                     -1.758e11, 2, 1e-6, 8e-6, 2*np.pi/1,
                     _g_c, _g_r, _fv1, _fv2, _fv3, _fn, _fpid, _gfs,
                     5e-6, -5e-6, 1e-3, 1e-9, True, 0.0,
                     False, np.zeros(2),
                     _W, _acc, _fsk, _fvd, _raw)

    _lp  = np.zeros((1, 3)); _dirs = np.zeros((1, 1, 3)); _dirs[0, 0, 2] = 1.
    _ce2 = np.ones((1, 1)); _cb = np.ones(1)
    _ot  = np.zeros((1, 1), dtype=np.int8)
    _opid= np.zeros((1, 1), dtype=np.int32)
    _ocl = np.zeros((1, 1)); _ot2 = np.full((1, 1), 1e-3)
    _WPE = np.zeros((2, 1)); _aet = np.zeros(1); _fsp = np.zeros(1)
    _fvp = np.zeros(1); _rp = np.zeros(1); _cbo = np.zeros(1); _fbl = np.zeros(1)
    _lpid = np.array([1], dtype=np.int64); _phi = np.zeros(2)
    pe_pass2_prange(1, _lpid, _lp, _dirs, _ce2, _cb, _ot, _opid, _ocl, _ot2,
                    _pc, _ce, _vb, _wb, -1.758e11,
                    2, 1e-6, 2*np.pi/1,
                    _g_c, _g_r, _fv1, _fv2, _fv3, _fn, _fpid, _gfs,
                    5e-6, -5e-6, 1e-3, 1e-9, True, 0.0,
                    False, _phi, 3.5e11, 1,
                    _WPE, _aet, _fsp, _fvp, _rp, _fbl, _cbo)

    _NUMBA_PRANGE_OK = True

except Exception:
    def check_ray_nb(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("numba unavailable")