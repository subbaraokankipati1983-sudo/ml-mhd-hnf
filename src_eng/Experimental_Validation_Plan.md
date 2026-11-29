# Experimental validation plan (a plan only - NO measurements exist; the manuscript makes no experimental claim)

## Aim
Test the one prediction that matters for design: the reduced Nusselt number rises almost linearly with the suction parameter,
about +0.62 per +0.1 in f_w near Nu_x = 18 (model, Fig. "case"), with the suction pressure drop proportional to f_w.

## Which experiment can test what
| Rig | What it can test | What it cannot test |
|---|---|---|
| A. Moving porous belt or sheet, coolant film, suction through the wall (closest to the model) | Nu_x versus f_w, pressure drop versus suction, shear | Soret/Dufour/dispersion/MHD terms unless a conducting, reacting mixture is used |
| B. Stationary heated porous plate with suction (easy to build) | Qualitative trend of Nu with suction only | The stretching-sheet similarity solution itself; do not call this a validation of the model |
| C. Published experimental data from the literature | Trend comparison only if geometry and regime match | Anything the original authors did not measure |
| D. CFD of the full 2-D equations (computational) | The similarity reduction and the boundary-layer assumptions | Real physics |

## Measurements (rig A)
Wall and coolant temperatures (thermocouples or IR), wall heat flux (heat-flux sensors or energy balance), sheet speed and its gradient b,
suction flow rate and wall pressure drop, coolant properties at film temperature. Repeat each setting at least 3 times; vary f_w over 0.5-3.

## Uncertainty and analysis
Propagate sensor uncertainties to Nu_x/Re_x^(1/2) and f_w (Monte Carlo or first-order). Use src_eng/compare_experiment.py with your CSV
(columns fw, Nu_meas, Nu_unc). Report rms z (about 1 means agreement within stated uncertainty), plus the raw data and uncertainty budget in the repository.

## Honest reporting
State exactly what was measured, the regime (single-phase), and which model terms were active. Agreement of a trend is "consistent with the
model", not "the model is validated". Disagreement is a result too and goes in the paper.
