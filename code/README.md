Grain-scale charging and release model
=======================================

A directed, monoenergetic electron beam charges a packed bed of insulating grains. Every beam
electron is integrated along its own curved trajectory through the charged bed, so an electron
that cannot climb the local negative potential turns back of its own accord: there is no separate
cut-off. At each step a three-stage criterion asks whether the target grain can leave.

  lofting/geom/            grain packing, equal-area surface meshing, contact finding
  lofting/transport/       the beam, line-of-sight shadowing, trajectory integration, landing
  lofting/electrostatics/  the softened Coulomb kernel, used for both field and potential
  lofting/dynamics/        check_takeoff.py -- the three-stage release criterion
  lofting/config.py        every parameter, with its units
  scripts/                 beam_stage2_charge.py -- runs one configuration
  requirements.txt         numpy and numba are all the model needs

THE THREE-STAGE CRITERION  (dynamics/check_takeoff.py)
  stage 1  torque about the line joining contacts 1 and 2 -- the grain breaks one contact
  stage 2  torque about the pivot, judged only on sequences that passed stage 1 -- it rolls
  stage 3  force balance at the centre of mass:  F_z > m g + F_coh cos(theta_c)
  All three must hold at the same step. Stage 3 compares against the VERTICAL component of the
  adhesion, not the full F_coh, because only one contact is left by then.

ARGUMENTS THAT DEFINE A CELL
  --R_S / --R_L   target and cradle grain radii in metres; their ratio sets the sinking depth
  --no-top        delete the top layer (exposed target); omit it for the buried target
  --f-coh         adhesion values in nN, as a list. Adhesion never feeds back into the charging,
                  so one charging run is tested against every value in the list at every step.
  --epsilon-r     grain relative permittivity; scales the transport field by 2/(1+eps_r)

REPRODUCING EACH FIGURE
  The stopping rule and the time step depend on the quantity reported, exactly as Supplementary
  Table 1 states, so the runs come in three batches. Step sizes are quoted, not derived: they are
  what the runs used.

  A. Fig. 1b, Fig. 2, Fig. 4 (adhesion ignored)
     Stop: net vertical force flat over 25 steps --
           max(F_z) - min(F_z) < 0.004 * max(|F_z|, 0.005), F_z in nN.
     Step: dt = 5 ms for every cell.

       python scripts/beam_stage2_charge.py --res 2 --steps 400 --equil --n-diag 30          --dt 5e-3 --epsilon-r 3.8 --active-factor 2.2 --r-cutoff 6.2 --grid-size 3          --R_S 2.3e-07 --R_L 2.3e-07 --no-top --out runs/A_s018_loose

     R_S = 2.3e-07 throughout; the cells differ only in R_L and in --no-top:
       R_L = 2.30e-07 (sinking 0.18), 3.07e-07 (0.29), 4.60e-07 (0.54), 9.20e-07 (1.54),
       each run with --no-top (exposed) and without it (buried).
     Fig. 2 additionally uses two d = 10 um step-convergence cells, differing only in the step:
       --dt 2.5e-4 --R_S 5e-06 --R_L 5e-06 --no-top          (sinking 0.18)
       --dt 2.5e-4 --R_S 5e-06 --R_L 1e-05 --no-top          (sinking 0.54)

  B. Fig. 3 and Fig. 4 (with adhesion)
     Stop: the same force test over 40 steps (--equil-window 40).
     Step: dt = min(5 ms, 2.907 ms x 1um/R_L), which holds the potential deposited in the first
           step at 1.0 V. A coarser step lets the first step's electrons arrive before any
           barrier exists and inflates the saturated force.

       python scripts/beam_stage2_charge.py --res 2 --steps 400 --equil --equil-window 40          --n-diag 30 --dt 5e-3 --epsilon-r 3.8 --no-top --active-factor 2.2 --r-cutoff 6.2          --R_S 2.3e-07 --R_L 2.3e-07 --f-coh 1.00003177349,0.500015886745,0.100003177349          --f-coh-labels th_N50,th_N100,th_N500 --out runs/B_d046_L018

     42 cells: 14 target diameters x 3 sinking depths, all with --no-top. Three were run at
     dt = 5 ms although the rule gives less (0.63/0.54, 0.69/0.54 and 1.94/0.18, i.e. a first-step
     potential of 1.084, 1.187 and 1.668 V); reproduce those three with dt = 5e-3.

  C. Fig. 1c-f and Supplementary Figs. 2 and 3
     Stop: total charge on the active elements, not the force --
           |dQ| / |Q| < 0.002 over a window of 0.126 s x 1um/R_L. --stop-window must be given:
           this version does not derive it from R_L.
     Step: dt = 6.267 ms x 1um/R_L.

       python scripts/beam_stage2_charge.py --res 2 --steps 600 --stop-charge 0.002          --stop-window 5.478261e-01 --n-diag 30 --dt 2.724774e-02 --epsilon-r 3.8          --active-factor 2.2 --r-cutoff 6.2 --grid-size 3          --R_S 2.3e-07 --R_L 2.3e-07 --no-top --out runs/C_loose_s018_R230

     Four cells, R_S = 2.3e-07 throughout:
       R_L = 2.30e-07 : --dt 2.724774e-02  --stop-window 5.478261e-01   (sinking 0.18)
       R_L = 4.60e-07 : --dt 1.362387e-02  --stop-window 2.739130e-01   (sinking 0.54)
     each run with --no-top (exposed) and without it (buried).


