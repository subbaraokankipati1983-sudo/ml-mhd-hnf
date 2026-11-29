#!/bin/sh
# Engineering design study (run from this directory; needs ../src/lhs_raw.npy). Order matters. Roughly 1-1.5 h on one CPU core (estimate).
cd "$(dirname "$0")"
python3 e1_case.py          # constrained design, 5 seeds      -> e1_case.json
python3 e2_uncertainty.py   # Monte Carlo (reads e1_case.json) -> e2_uncertainty.json
python3 e3_robust.py        # reliability curve                -> e3_robust.json
python3 e3b_verify.py       # independent verification         -> e3b_verify.json
python3 e4_importance.py    # permutation, Shapley, Sobol      -> e4_importance.json
python3 e5_cost.py          # cost and strategy comparison     -> e5_cost.json
# additional checks (model-form variants, exact Shapley, classification, shear, larger budget)
python3 e6_audit_response.py B; python3 e6_audit_response.py E; python3 e6_audit_response.py D
for i in 0 1 2 3 4; do python3 e6_audit_response.py A$i; done
for i in 1 2 3; do python3 e6_audit_response.py C$i; done
python3 e7_second_case.py D; python3 e7_second_case.py R2.2,2.3,2.4,2.5,2.6,2.7; python3 e7_second_case.py R2.35,2.45; python3 e7_second_case.py V2.32; python3 e7_second_case.py V2.45,2.50   # second application (solute removal)
python3 pde_residual_check.py      # residual check against the original PDEs (prints; also see Supplementary S14)
python3 fig_workflow.py; python3 figs_eng.py; python3 fig16.py   # figures -> ../figures_eng/
