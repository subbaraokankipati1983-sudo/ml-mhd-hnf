# Reproducing the engineering design study (Section "Engineering design study" of the manuscript)

Place this folder as `src_eng/` next to `src/` in the repository (scripts import `../src/common.py` and read `../src/lhs_raw.npy`).

Requirements: the same as the main repository (Python 3, numpy, scipy, scikit-learn, matplotlib). One CPU core is enough.

```
cd src_eng
sh runall.sh                       # e1 -> e2 -> e3 -> e3b -> e4 -> e5 -> figures (order matters); roughly 1-1.5 h on one core (estimate)
python3 verify_engineering_results.py   # compares the new JSON files with the numbers quoted in the manuscript
```

| Script | What it does | Output | Manuscript item |
|---|---|---|---|
| `eng_common.py` | illustrative case constants, dimensional mapping | - | Eq. (dim), case data |
| `e1_case.py` | constrained design by differential evolution, 5 seeds | `e1_case.json` | constrained design table, case figure |
| `e2_uncertainty.py` | 4 x 1000-sample Monte Carlo through the solver | `e2_uncertainty.json` | uncertainty table and figure |
| `e3_robust.py`, `e3b_verify.py` | reliability curve (300 scenarios) and independent 1000-sample check | `e3_robust.json`, `e3b_verify.json` | reliability table and figure |
| `e4_importance.py` | permutation, Shapley, Spearman, solver-based Sobol | `e4_importance.json` | importance table and figure |
| `e5_cost.py` | solver/surrogate cost, four search strategies | `e5_cost.json` | strategy table, cost text |
| `e6_audit_response.py` | model-form variants (A0-A4), exact Shapley decomposition (B), larger optimizer budget (C1-C3), classification of non-converged samples (D), total wall shear (E) | `e6A_*.json`, `e6B_shapley.json`, `e6C_*.json`, `e6D_classify.json`, `e6E_shear.json` | variants table, Shapley table, Supplementary S15 |
| `e7_second_case.py` | second illustrative application, solute removal from a moving sheet (stages D, R<f_w list>, V<f_w list>) | `e7D.json`, `e7R.json`, `e7V.json`, `e7N.json` | second-application subsection and table |
| `pde_residual_check.py` | substitutes the similarity solution into the original PDEs (finite differences) | printed table | Supplementary S14 |
| `fig_workflow.py`, `figs_eng.py`, `fig16.py` | figures | `../figures_eng/` | workflow and result figures |

Notes: timings depend on the machine; the Monte Carlo and Sobol results depend on the fixed random seeds in the scripts; the `*.json` files in the archive are the results used in the manuscript. The dimensional case (wall thickness, permeability, pressure budget, shear limit, wall excess, required flux) is illustrative and is defined in `eng_common.py`.
