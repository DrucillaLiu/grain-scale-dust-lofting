# Grain-scale electrostatic dust lofting -- code and data

Supporting material for "Grain-scale geometry enables electrostatic dust lofting on
airless bodies in darkness". A directed 10 eV electron beam charges a packed bed of
insulating grains; the model follows every beam electron through the charged bed and
tests at each step whether the target grain can leave.

## Layout

```
code/lofting/          the model: geometry, beam transport, field, release criterion
code/scripts/          beam_stage2_charge.py -- runs one configuration
data/figure_data.xlsx  one sheet per figure, named for the MANUSCRIPT figure
data/surface_maps/     per-element maps, one CSV per panel (see its README.txt)
```

## Running the model

See `code/README.md`. It gives the command for each batch, because the stopping rule and
the time step differ by reported quantity exactly as Supplementary Table 1 states.

## Units

SI throughout the code. Each workbook column header names its unit; forces are quoted in
nN or pN, charges in elementary charges, hop heights in mm. Earth and lunar apex are
separate columns: the lunar value is a fresh solve at g = 1.62 m/s2, not the Earth value
rescaled, because the residual Coulomb attraction matters for the low hops.
