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
