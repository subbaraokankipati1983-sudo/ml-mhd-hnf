# ml-mhd-hnf

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23735489.svg)](https://doi.org/10.5281/zenodo.23735489)

Solver-in-the-loop optimization and engineering design of an MHD micropolar Cu-Al2O3/water hybrid nanofluid boundary layer with suction, thermal dispersion, chemical reaction and Soret-Dufour coupling. The repository accompanies the article "Solver-verified, reliability-based design of suction cooling with a micropolar hybrid nanofluid layer".

## Contents
- `src/model.py`: collocation BVP solver. The energy equation and the wall flux use the same effective conductivity, Nu_x = -A4 (1 + D) theta'(0), with the dispersion closure k_d = D k_hnf u/U_w.
- `src/cheb_check.py`, `src/cheb_verify.py`: independent Chebyshev spectral collocation solver (cross-check; results in `results/cheb.json`).
- `src/stage1_lhs.py` ... `src/stage6_admissibility.py`: Latin-hypercube dataset, surrogates, validation, sensitivity, Sobol and Pareto analyses, and the cross-diffusion admissibility analysis (Du*Sr < k_hnf/k_f).
- `src/stage3_de.py`: solver-in-the-loop differential evolution (reference box, wide box, suction caps, admissibility-margin caps, closure variants).
- `src/stage7_closure_family.py`, `src/stage8_conformal.py`, `src/stage9_figs.py`: closure-exponent sweep, split-conformal intervals for the Nu surrogate, and the corresponding figure. `model.py` has the optional `closure='power'` (exponent `pexp`).
- `src/figs.py`, `src/graphical_abstract.py`, `src/mktables.py`: figures and table values.
- `src_eng/`: engineering design study (constrained design, Monte Carlo uncertainty, reliability design, importance analysis including solver-based Sobol indices, cost comparison, exact suction-solution check, second case). See `src_eng/REPRODUCE_engineering_study.md`.
- `results/`: archived outputs (LHS dataset, DE runs, validation, admissibility, Chebyshev check, suction caps).
- `figures/`: figure files. `reproduction_check/`: report of a clean reproduction run.
- `quick_check.py`: clean-clone smoke test (seconds). `reproduce_all.py`: regenerates everything (about 45 min on two CPU cores). `verify_results.py`: checks the archived results against the values quoted in the article.
- `src/check_refs.py references.bib main.tex`: offline bibliography checker (required fields, DOI syntax, year range, citation use).

## Quick check
```
pip install -r requirements.txt
python quick_check.py      # re-solves the baseline, the Crane limit and the reference optimum
python verify_results.py   # checks archived results against the values in the article
```

## Engineering design study
```
cd src_eng
sh runall.sh                            # e1 -> e2 -> e3 -> e3b -> e4 -> e5 -> figures; roughly 1.5 h on one CPU core
python3 verify_engineering_results.py   # compares the JSON results with the numbers in the article
python3 check_suction_exact.py          # solver vs the exact suction solution (Gupta and Gupta, 1977)
python3 e7_second_case.py D             # second case: solute removal (see REPRODUCE_engineering_study.md)
```
The scripts need `../src/common.py` and `../src/lhs_raw.npy` from this repository. The dimensional case is illustrative (see `src_eng/eng_common.py`); no experimental data are included.

## Notes
- The default model includes the corrected vortex-viscosity factor, micro-rotation inertia and the wall flux with dispersion. Setting `nu_disp=False` in `src/common.py` gives the bulk-conductivity flux used only as a comparison case.
- Deterministic results reproduce identically; the random-forest, gradient-boosting and Sobol stages vary in the third to fourth digit between runs, which changes only the last printed digit of two cross-validation table rows and the sampled Pareto and conformal figures.
- Figure numbering: files in `figures/` are numbered one below the article for Figures 2 to 4 and 6 to 10, because Figure 1 of the article is a schematic drawn in LaTeX.
