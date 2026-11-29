"""Compare MEASURED reduced Nusselt numbers with the solver (template for real data only).
CSV columns (header required): fw, Nu_meas, Nu_unc  [optional: Ha,K,S,D,Sr,Du,phi to override the nominal parameters]
  fw      suction parameter  f_w = v_w / sqrt(nu_f * b)
  Nu_meas measured Nu_x / Re_x^(1/2) (see Eq. wallq of the manuscript)
  Nu_unc  1-sigma measurement uncertainty of Nu_meas
Usage: python3 compare_experiment.py measurements.csv
No measurement data are shipped with this repository; the manuscript makes no experimental claim."""
import sys, csv, numpy as np
from eng_common import NOM, NAMES, run, xfull
rows=list(csv.DictReader(open(sys.argv[1])))
print("fw    Nu_meas  Nu_unc   Nu_model  (meas-model)/unc")
chi=[]
for r in rows:
    op={k:float(r[k]) for k in ['Ha','K','S','D','Sr','Du','phi'] if k in r and r[k]!=''}
    d=dict(fw=float(r['fw']),phi=op.pop('phi',0.0),Ha=op.pop('Ha',0.0))
    m=run(xfull(d,op),tol=1e-8,einf=12,nodes=1000)['Nu']
    z=(float(r['Nu_meas'])-m)/float(r['Nu_unc']); chi.append(z)
    print(f"{d['fw']:.3f} {float(r['Nu_meas']):8.3f} {float(r['Nu_unc']):7.3f} {m:9.3f}  {z:8.2f}")
chi=np.array(chi); print(f"n={len(chi)}  mean z={chi.mean():.2f}  rms z={np.sqrt((chi**2).mean()):.2f}  (rms z near 1 = agreement within stated uncertainty)")
