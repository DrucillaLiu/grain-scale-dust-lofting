"""Stage 2 — minimal beam-charging loop on the 460 nm microcavity (ground-experiment mode).

Usage: python beam_stage2_charge.py [--res 1] [--steps 60] [--dt 5e-3] [--out outputs/beam_s2]
"""
from __future__ import annotations
import argparse
import math
import time
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lofting.config import config_default
from lofting.geom.generate import generate_microcavity_geometry_small
from lofting.geom.precompute import precompute_patch_faces
from lofting.geom.contacts import identify_support_contacts
from lofting.dynamics.check_takeoff import check_takeoff
from lofting.transport.illumination import calculate_illumination
from lofting.transport.electron_beam_current import electron_beam_rk4

K_E = 8.9875517873681764e9


def surface_potential(q, ctr, bnd):
    """Point-charge surface potential (boundary excluded), V — full set (O(N^2), snapshots only)."""
    qe = q.copy(); qe[bnd] = 0.0
    phi = np.zeros(len(q))
    for i in range(len(q)):
        d = ctr - ctr[i]; r = np.sqrt(np.einsum('ij,ij->i', d, d)); r[i] = 1e9
        phi[i] = K_E * np.sum(qe / r)
    return phi


def phi_subset(q, ctr, bnd, tgt):
    """Point-charge surface potential at a SUBSET of target patches (boundary excluded), V.
    Cheap enough for every step (loop over the small target set, vectorized over sources)."""
    qe = q.copy(); qe[bnd] = 0.0
    out = np.empty(len(tgt))
    for ii, i in enumerate(tgt):
        d = ctr - ctr[i]; r = np.sqrt(np.einsum('ij,ij->i', d, d)); r[i] = 1e9
        out[ii] = K_E * np.sum(qe / r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', type=int, default=1)
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--dt', type=float, default=5e-3)
    ap.add_argument('--out', default='outputs/beam_s2')
    ap.add_argument('--no-top', action='store_true',
                    help='exposed surface-grain config A (delete the top layer entirely); '
                         'default keeps the two-layer buried-grain control')
    ap.add_argument('--active-factor', type=float, default=1.3,
                    help='active-region radius in units of d=2*R_L (1.3=shells 1-2, 1.7=1-3, 2.2=1-4) '
                         'for the domain-size convergence test')
    ap.add_argument('--r-cutoff', type=float, default=4.4,
                    help='grain-generation cutoff in units of R_L (default 4.4); raise it so a '
                         'complete boundary shell exists beyond the active region')
    ap.add_argument('--n-diag', type=int, default=30,
                    help='number of per-face diag snapshots (C-series style stride); each stores '
                         'charge/potential/J_e/F_C_patch per patch. Set =steps for every-step.')
    ap.add_argument('--R_S', type=float, default=230e-9, help='small (target) grain radius (m)')
    ap.add_argument('--R_L', type=float, default=460e-9, help='large (cradle) grain radius (m)')
    ap.add_argument('--epsilon-r', type=float, default=1.0,
                    help='grain dielectric constant for the option-3 polarization control '
                         '(1.0=vacuum; 3.8=SiO2). Scales the transport field by 2/(1+eps_r).')
    ap.add_argument('--equil', action='store_true',
                    help='STRATA: stop at FORCE equilibrium (small-grain F_C_z flat over a window), '
                         'not a fixed step count; --steps becomes the safety cap.')
    ap.add_argument('--equil-window', type=int, default=25, help='equilibrium window (steps)')
    ap.add_argument('--equil-tol', type=float, default=0.004,
                    help='equilibrium: stop when (max-min of F_C_z over the window) < tol*max(|F_C_z|,0.005nN)')
    ap.add_argument('--stop-all-lofted', action='store_true',
                    help='stop once EVERY cohesion value in --f-coh has crossed the three-stage '
                         'criterion. For the release pass only, where the equilibrium state is not '
                         'wanted: release quantities are captured at the crossing step, so nothing '
                         'is lost by stopping. Note it must be ALL values, not the first -- cells '
                         'carrying several measured cohesions would otherwise silently truncate '
                         'the larger ones.')
    ap.add_argument('--stop-charge', type=float, default=0.0,
                    help='stop when the ACTIVE-REGION CHARGE has converged: |dQ_tot| over a window '
                         'of --stop-window seconds, divided by |Q_tot|, falls below this value. '
                         'Charging is purely additive (J_beam >= 0, so every patch |q| is '
                         'non-decreasing), hence sum_j|dq_j| = |dQ_tot| exactly and the total is a '
                         'SUFFICIENT convergence test for the whole distribution -- unlike the '
                         'force, which is a small difference of cancelling terms in deeply sunk '
                         'geometries and can sit flat while the charge still moves. 0 = off.')
    ap.add_argument('--stop-window', type=float, default=0.1,
                    help='window for --stop-charge, in SECONDS (not steps), so the test covers the '
                         'same physical span whatever dt and whatever the charging rate')
    ap.add_argument('--f-coh', default=None,
                    help='comma-separated MEASURED cohesion values in nN, used INSTEAD of the '
                         'DMT/asperity-reduction ladder. Each value is tested in-loop against the '
                         'three-stage criterion exactly as the ladder is, so t_takeoff and the '
                         'launch speed are recorded per value. Omit to keep the default ladder.')
    ap.add_argument('--f-coh-labels', default=None,
                    help='comma-separated labels for --f-coh (default: the values themselves)')
    ap.add_argument('--grid-size', type=int, default=3,
                    help='half-width of the (2n+1)^2 cradle lattice. 3 = the production default '
                         '(<=49 bottom grains); raise it together with --r-cutoff so a COMPLETE '
                         'boundary shell still exists beyond the active region.')
    ap.add_argument('--soften-scale', type=float, default=1.0,
                    help='scale the Plummer softening LENGTH s_j (default 1.0 = s_j = a_j/2). '
                         'Convergence test of that choice; near-contact element pairs can sit at '
                         'separations of order s_j and contribute strongly to the net force, so '
                         'the value has to be checked. Applied identically to the transport field, '
                         'the takeoff force and the release energy.')
    ap.add_argument('--ds-min', type=float, default=0.5e-9,
                    help='ray-march step floor near grains (m); default 0.5nm. Lower it (scaled to R_S) '
                         'to confirm the sub-config force spread is integration-resolution, not physics.')
    args = ap.parse_args()

    cfg = config_default()
    cfg.use_electron_beam = True
    cfg.beam_energy_eV, cfg.beam_flux = 10.0, 2.0e-3
    cfg.beam_theta_deg, cfg.beam_phi_deg = 45.0, 0.0
    cfg.beam_epsilon_r = args.epsilon_r
    cfg.beam_ds_min = args.ds_min
    cfg.soften_scale = args.soften_scale
    cfg.soften_takeoff = True    # STRATA: softened takeoff force, consistent with transport/loft
    R_S, R_L = args.R_S, args.R_L

    P, gc, gt, gr, grl = generate_microcavity_geometry_small(
        R_L, R_S, args.res, args.r_cutoff * R_L, include_top=not args.no_top,
        active_factor=args.active_factor, grid_size=args.grid_size)
    geom = precompute_patch_faces(P, gc, gr, grl)
    A = geom.patch_areas; ctr = geom.patch_centers
    bnd = np.zeros(geom.N_patches, bool); bnd[geom.boundary_patch_ids - 1] = True
    illum, is_lit, beam_vec = calculate_illumination(P, geom.grain_centers, geom.grain_radii, 45.0, 0.0)
    role = np.array([geom.grain_roles[int(g) - 1] for g in geom.patch_grain_id])
    active = role != 2

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"[beam-s2] res={args.res} N_p={geom.N_patches} n_lit={int(is_lit.sum())} "
          f"active={int(active.sum())} dt={args.dt} steps={args.steps}", flush=True)

    # takeoff setup: Earth gravity + SiO2 vdW cohesion classes, for plot-aligned margins
    cfg.g_surface = 9.8; cfg.rho_grain = 2200.0; cfg.verbose = False
    F_sm = 6.5e-20 * (R_S * R_L / (R_S + R_L)) / (6.0 * (0.4e-9) ** 2)   # vdW, reduced radius R*
    if args.f_coh:                       # MEASURED cohesion values (nN) from the literature
        cfg.F_coh_list = [float(v) * 1e-9 for v in args.f_coh.split(',')]
        cfg.F_coh_labels = (args.f_coh_labels.split(',') if args.f_coh_labels
                            else [f'{v.strip()}nN' for v in args.f_coh.split(',')])
        if len(cfg.F_coh_labels) != len(cfg.F_coh_list):
            raise SystemExit('--f-coh-labels must have the same count as --f-coh')
    else:                                # default: DMT smooth value / asperity-reduction ladder
        asp = [1, 10, 20, 30, 50, 75, 100, 150, 200, 300]       # asperity-reduction scan (TERRA)
        cfg.F_coh_list = [F_sm / f for f in asp]
        cfg.F_coh_labels = ['smooth'] + [f'asp_{f}x' for f in asp[1:]]
    n_coh = len(cfg.F_coh_list)
    contacts = identify_support_contacts(geom.grain_centers, gt, geom.grain_radii, R_S, R_L)
    contacts.m_S = (4.0 / 3.0) * math.pi * R_S ** 3 * cfg.rho_grain
    SG = role == 3; SG_ids = np.where(SG)[0]
    zeros_phi = np.zeros(geom.N_patches)
    snap_stride = max(1, args.steps // args.n_diag)    # stride-based (run length is variable under --equil)

    # Dielectric (option-3) effective-medium: the inter-grain near-field force is screened by the
    # same 2/(1+eps_r) as the transport. check_takeoff uses K_E (eps0); passing charge*sqrt(f) makes
    # F_C ~ K_E*(sqrt(f) q)^2 = f*K_E*q^2 -> the consistent eps0*f force (sqrt(f)=1 when eps_r=1).
    f_diel = 2.0 / (1.0 + args.epsilon_r); sqrt_f = math.sqrt(f_diel)

    # --- launch speed AT THE MOMENT OF TAKEOFF (not at force equilibrium) ------------------------
    # Same energy method as analysis/beam/fig1_strata.loft_velocity, but evaluated with the charge
    # state of the step at which each cohesion class first passes all three stages. A class with a
    # low (measured) cohesion leaves early, carrying less charge, so its launch speed is lower --
    # that difference is the whole reason for running measured cohesion values.
    #     U0 = K_E f sum_{i in target, j in active large} q_i q_j / sqrt(r_ij^2 + eps_j^2)
    #     v  = sqrt(2 U0 / m_S)
    SRC = role == 1                     # active large grains (the repelling sources)
    eps2_src = (A[SRC] / (4.0 * math.pi))[None, :] * cfg.soften_scale ** 2
    ctr_sg, ctr_src = ctr[SG], ctr[SRC]

    def release_state(q):
        """(U_C0, F_vec) at the current charge state: the mutual Coulomb PE that the grain can
        release on escaping, and the full 3-component Coulomb force on it. U_C0 is what the hop
        height follows from (U_C0 = U_C(h) + m_S g h); the force vector records how far the push
        is from vertical, which the vertical-displacement model cannot represent."""
        dv = ctr_sg[:, None, :] - ctr_src[None, :, :]
        r2 = np.sum(dv * dv, axis=2) + eps2_src
        qq = q[SG][:, None] * q[SRC][None, :]
        U0 = K_E * f_diel * float(np.sum(qq / np.sqrt(r2)))
        Fv = K_E * f_diel * np.einsum('ij,ijk->k', qq / r2 ** 1.5, dv)
        return U0, Fv

    state_charge = np.zeros(geom.N_patches); t = 0.0
    t_hist, F_C_net_z_hist, I_collected_hist = [], [], []
    s1_h, s2_h, s3_h, minm_h = [], [], [], []
    # C3-C5b-aligned per-step process quantities (for the same plotting pipeline)
    phi_sg_min_h, phi_sg_max_h, J_sg_net_h, Q_tot_h = [], [], [], []
    t_takeoff = np.full(n_coh, np.nan)
    U_C0_takeoff = np.full(n_coh, np.nan)          # mutual Coulomb PE at release (J)
    F_vec_takeoff = np.full((n_coh, 3), np.nan)    # full Coulomb force at release (N)
    crossed_final = np.zeros(n_coh, bool); seq_final = None
    diag_snapshots = []
    for step in range(1, args.steps + 1):
        J_beam, d = electron_beam_rk4(state_charge, None, geom, P, cfg)
        state_charge = state_charge - J_beam * A * args.dt      # dQ = -J_beam*A*dt
        t += args.dt
        crossed, seq, ct = check_takeoff(state_charge * sqrt_f, zeros_phi, geom, contacts, cfg)
        phi_sg = phi_subset(state_charge, ctr, bnd, SG_ids)     # small-grain surface potential
        t_hist.append(t); F_C_net_z_hist.append(float(ct.F_C_net[2])); I_collected_hist.append(d['I_collected'])
        s1_h.append(ct.best_s1_margin.copy()); s2_h.append(ct.best_s2_margin.copy())
        s3_h.append(ct.stage3_margin.copy()); minm_h.append(ct.min_margin.copy())
        phi_sg_min_h.append(float(phi_sg.min())); phi_sg_max_h.append(float(phi_sg.max()))
        J_sg_net_h.append(float(-(J_beam[SG] * A[SG]).sum()))   # small-grain net current (charging, <0)
        Q_tot_h.append(float(state_charge[active].sum()))
        crossed_final = crossed; seq_final = seq
        for k in range(n_coh):
            if crossed[k] and math.isnan(t_takeoff[k]):
                t_takeoff[k] = t
                U_C0_takeoff[k], F_vec_takeoff[k] = release_state(state_charge)
        # Release pass: every cohesion value has crossed, so there is nothing left to capture.
        all_lofted = bool(args.stop_all_lofted and not np.isnan(t_takeoff).any())
        # FORCE-equilibrium detection (small-grain F_C_z flat over the window). Total current never
        # zeros (boundary keeps collecting), so equilibrium is on the active-region FORCE, not I_coll.
        equilibrated = False
        if args.stop_charge > 0.0 and t > args.stop_window:
            j = int(np.searchsorted(np.asarray(t_hist), t - args.stop_window))
            j = min(max(j, 0), len(Q_tot_h) - 1)
            Qn = abs(Q_tot_h[-1])
            if Qn > 0 and abs(Q_tot_h[-1] - Q_tot_h[j]) < args.stop_charge * Qn:
                equilibrated = True
        if args.equil and step > args.equil_window:
            w = np.array(F_C_net_z_hist[-args.equil_window:]) * 1e9
            if (w.max() - w.min()) < args.equil_tol * max(abs(w[-1]), 0.005):
                equilibrated = True
        if step % snap_stride == 0 or equilibrated or all_lofted or step == args.steps:
            z = np.zeros(geom.N_patches)
            diag_snapshots.append({'step': step, 't': t,
                'charge': state_charge.copy(), 'potential': surface_potential(state_charge, ctr, bnd),
                'J_e': J_beam.copy(), 'J_i': z.copy(), 'J_ph_emit': z.copy(),
                'J_ph_rec': z.copy(), 'J_ph_net': z.copy(),
                'F_C_patch': ct.F_C_patch.copy()})    # per-patch Coulomb force
        if step % 10 == 0 or step == 1 or equilibrated or all_lofted:
            n_loft = int(crossed.sum())
            tag = ' [EQUILIBRIUM]' if equilibrated else (' [ALL LOFTED]' if all_lofted else '')
            print(f"  step {step:3d} t={t:.3f}s F_C_z={ct.F_C_net[2]*1e9:+.3f}nN "
                  f"I_coll={d['I_collected']:.2e}A phi_sg=[{phi_sg.min():.1f},{phi_sg.max():.1f}]V "
                  f"loft {n_loft}/{n_coh}{tag}", flush=True)
        if equilibrated or all_lofted:
            break

    # equil_reached must record whether a stop rule ACTUALLY fired, whichever rule was in use.
    # It used to read `args.equil and equilibrated`, so it was False for every charge-rule run --
    # including converged ones -- leaving no way to tell convergence from hitting the --steps cap.
    n_steps_run = len(t_hist); equil_reached = bool(equilibrated)
    stopped_all_lofted = bool(all_lofted)
    if not equil_reached and not stopped_all_lofted:
        print(f"  *** WARNING: no stop rule fired; ran the full --steps={args.steps} cap. "
              f"This cell is NOT converged and must not be used. ***", flush=True)
    # sinking ratio: how deep the small grain sits below the support-grain-top plane, per diameter.
    # support grains = bottom layer (z=0, radius R_L) -> tops at R_L; small-grain bottom = z_sg - R_S.
    sgz = float(geom.grain_centers[np.asarray(geom.grain_roles) == 3][0, 2])
    sinking_ratio = (R_L - (sgz - R_S)) / (2.0 * R_S)
    phi = surface_potential(state_charge, ctr, bnd)
    np.savez(out / f'beam_G_res{args.res}.npz',
             t_hist=np.array(t_hist), F_C_net_z_hist=np.array(F_C_net_z_hist),
             I_collected_hist=np.array(I_collected_hist),
             stage3_margin_hist=np.array(s3_h).T, best_s1_margin_hist=np.array(s1_h).T,
             best_s2_margin_hist=np.array(s2_h).T, min_margin_hist=np.array(minm_h).T,
             phi_sg_min_hist=np.array(phi_sg_min_h), phi_sg_max_hist=np.array(phi_sg_max_h),
             J_sg_net_hist=np.array(J_sg_net_h), Q_tot_hist=np.array(Q_tot_h),
             takeoff=crossed_final, sequence=np.array(seq_final, dtype=object),
             t_takeoff=t_takeoff, U_C0_takeoff=U_C0_takeoff, F_vec_takeoff=F_vec_takeoff,
             F_coh_list=np.array(cfg.F_coh_list),
             F_coh_labels=np.array(cfg.F_coh_labels, dtype=object),
             state_charge_final=state_charge, state_potential_final=phi,
             diag_snapshots=np.array(diag_snapshots, dtype=object),
             illumination={'lit_patch_ids': np.where(is_lit)[0] + 1},
             geom_meta={'R_S': R_S, 'R_L': R_L, 'Res': args.res, 'beam_energy_eV': cfg.beam_energy_eV,
                        'beam_flux': cfg.beam_flux, 'theta_sun_deg': cfg.beam_theta_deg,
                        'include_top': not args.no_top, 'active_factor': args.active_factor,
                        'r_cutoff': args.r_cutoff, 'epsilon_r': args.epsilon_r,
                        'grid_size': args.grid_size, 'dt': args.dt,
                        'stop_rule': ('charge' if args.stop_charge > 0 else
                                      ('force' if args.equil else 'fixed-steps')),
                        'stop_charge': args.stop_charge, 'stop_window': args.stop_window,
                        'soften_takeoff': True, 'soften_scale': args.soften_scale,
                        'sinking_ratio': sinking_ratio, 'equil_reached': equil_reached,
                        'stopped_all_lofted': stopped_all_lofted,
                        'n_steps_run': n_steps_run, 't_equil': t},
             is_lit=is_lit, active=active, patch_areas=A, patch_centers=ctr)
    F_z = float(F_C_net_z_hist[-1])
    print(f"\n[beam-G] DONE. final surface potential (active): "
          f"min={phi[active].min():.1f}V max={phi[active].max():.1f}V", flush=True)
    print(f"  lit-crown phi mean={phi[is_lit].mean():.1f}V ; "
          f"shadow-active phi mean={phi[active & ~is_lit].mean():.1f}V", flush=True)
    print(f"  I_collected first->last: {I_collected_hist[0]:.2e} -> {I_collected_hist[-1]:.2e} A "
          f"(saturation: {100*(1-I_collected_hist[-1]/I_collected_hist[0]):.0f}% down)", flush=True)
    print(f"  LOFT: F_Coulomb_z(small grain) = {F_z*1e9:+.3f} nN | Earth gravity "
          f"{contacts.m_S*9.8*1e9:.2e} nN | smooth-sphere SiO2 vdW {F_sm*1e9:.1f} nN", flush=True)
    print(f"  takeoff by class: " + " ".join(
        f"{cfg.F_coh_labels[k]}=" + ('no' if math.isnan(t_takeoff[k]) else
                                     't=%.2fs,U=%.2eJ' % (t_takeoff[k], U_C0_takeoff[k]))
        for k in range(n_coh)), flush=True)
    print(f"  saved {out / f'beam_G_res{args.res}.npz'}", flush=True)


if __name__ == '__main__':
    main()
