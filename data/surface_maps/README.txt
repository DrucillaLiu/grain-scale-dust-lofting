Per-element surface maps (Fig. 2d-k and Supplementary Fig. 2)
==============================================================

One CSV per panel, named for the manuscript panel. These are the panels' own data: every discrete
element of every grain in the computational cell, with the quantity that panel colours.

COLUMNS
  element_index  0-based index into the cell's element array; stable within a panel
  grain_id       1-based grain the element belongs to; the target grain is named in the header
  x_nm,y_nm,z_nm element centre, nm, cell coordinates (z up, z = 0 at the substrate sphere centres)
  area_m2        element area
  value          the plotted quantity -- see the units below
  drawn          1 if the element is visible in the published panel (front-facing and inside the
                 crop), 0 otherwise. All elements are listed either way: the hidden ones carry
                 real values and are needed to reproduce any sum over the grain.

UNITS
  Fig_2d..g_*.csv        net charge of the element, elementary charges (negative = electrons)
  Fig_2h..k_*.csv        vertical electrostatic force on the element, pN, positive = upward
  Supp_Fig_2a,b_*.csv    equilibrium potential at the element, V

The trailing run name is the cell: loose = isolated, compact = enclosed, s018 / s054 = sinking
depth S = 0.18 / 0.54, R230 = target radius R_S in nm. These cells were stopped on total charge
(Supplementary Table 1), not on force. The value column is the unclipped quantity; the printed
colour scale clips only the drawn elements, as stated in the figure.