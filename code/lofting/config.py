"""Parameters of the grain-scale charging and release model.

All quantities are SI (m, kg, s, A, V, C) unless the comment says otherwise. Every field here is
read by the model; the run script overrides the ones that define a particular cell.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # --- physical constants -----------------------------------------------------------------
    e: float = 1.602176634e-19          # elementary charge (C)
    m_e: float = 9.1093837015e-31       # electron mass (kg)

    # --- environment ------------------------------------------------------------------------
    # Surface gravity of the body the run represents: 9.8 for the laboratory chamber, 1.62 for the
    # Moon. The run script sets it; the release criterion weighs the grain against this value.
    g_surface: float = 1.62

    # --- geometry ---------------------------------------------------------------------------
    R_L: float = 2e-6                   # radius of the cradle grains (m)
    R_S: float = 1e-6                   # radius of the target grain (m); R_S/R_L sets the sinking
    rho_grain: float = 3000.0           # grain mass density (kg/m^3)
    Res: int = 2                        # icosphere subdivisions, i.e. elements per grain

    # --- electron beam ------------------------------------------------------------------------
    use_electron_beam: bool = False     # the run script turns this on
    beam_energy_eV: float = 10.0        # monoenergetic beam energy (eV)
    beam_flux: float = 2.0e-3           # beam current density (A/m^2) = 200 nA/cm^2
    beam_theta_deg: float = 45.0        # beam zenith angle (deg)
    beam_phi_deg: float = 0.0           # beam azimuth (deg)
    beam_gun_height: float = 0.05       # gun HEIGHT above the sample (m); slant = height/cos(theta)
    beam_epsilon_r: float = 1.0         # grain relative permittivity; scales the transport field
    #                                     by 2/(1+eps_r). 1.0 = vacuum, 3.8 = fused silica.
    beam_ds_min: float = 0.5e-9         # floor on the trajectory step near a grain (m)

    # --- trajectory integration ----------------------------------------------------------
    epsilon_frac: float = 1e-3          # near-start reject radius = epsilon_frac * R_S

    # --- Coulomb softening ----------------------------------------------------------------------
    # Each element is a uniformly charged disk of radius a = sqrt(A/pi) treated as a point charge
    # with Plummer softening eps = a/2, which reproduces the disk's finite self-potential at its
    # own surface. soften_takeoff applies the same softening in the release force, so transport
    # and release see one field.
    soften_takeoff: bool = False
    soften_scale: float = 1.0           # multiplies the softening length

    # --- adhesion ---------------------------------------------------------------------------
    # Adhesion never feeds back into the charging, so one charging run can be tested against any
    # number of values: the release criterion is evaluated against every entry of F_coh_list at
    # every step. The run script replaces these with the values a given cell reports.
    F_coh_clean: float = 3.0e-8
    F_coh_moderate: float = 3.0e-10
    F_coh_rough: float = 3.0e-11
    F_coh_labels: List[str] = field(default_factory=lambda: ['clean', 'moderate', 'rough'])

    # --- diagnostics ----------------------------------------------------------------------------
    W_snapshot_steps: List[int] = field(default_factory=list)
    verbose: bool = True

    def __post_init__(self):
        self.F_coh_list: List[float] = [self.F_coh_clean, self.F_coh_moderate, self.F_coh_rough]

    def copy(self) -> "Config":
        """Return a shallow copy so run scripts can override fields."""
        import copy
        c = copy.copy(self)
        c.F_coh_list = list(self.F_coh_list)
        c.F_coh_labels = list(self.F_coh_labels)
        c.W_snapshot_steps = list(self.W_snapshot_steps)
        c.__post_init__()
        return c


def config_default() -> Config:
    """Return a Config with all defaults."""
    return Config()
