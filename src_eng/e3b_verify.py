"""E3b: independent 1000-sample Monte Carlo verification of candidate robust designs (scenario-B uncertainty, new random seed)."""
from eng_common import *
from e3_robust import rel_op
from scipy.stats import qmc
import json
out={}
U=qmc.LatinHypercube(d=8,seed=4242).random(1000)*2-1
for fw in [2.55,2.70,2.80]:
    x0=xfull(dict(fw=fw,phi=0.0,Ha=0.0)); ys=[];cf=[]
    for u in U:
        x=[x0[i]*(1+rel_op[nm]*u[i]) for i,nm in enumerate(NAMES)]; x[NAMES.index('phi')]=max(x[NAMES.index('phi')],0)
        r=run(x,tol=1e-6) or run(x,tol=1e-6,einf=14,nodes=800)
        ys.append(r['Nu'] if r else np.nan); cf.append(r['Cf'] if r else np.nan)
    y=np.array(ys); c=np.array(cf)
    out[str(fw)]=dict(P=float(np.mean(y>=DER['Nu_req'])),nfail=int(np.isnan(y).sum()),mean=float(np.nanmean(y)),p1=float(np.nanpercentile(y,1)),p5=float(np.nanpercentile(y,5)),
        Ps=float(power_suction(fw)),Cf_mean=float(np.nanmean(c)),Pd=float(power_drag(np.nanmean(c))),dp=float(DER['dp_per_fw']*fw),tau=float(DER['tau_per_Cf']*np.nanmax(np.abs(c))))
    print(fw,out[str(fw)],flush=True)
json.dump(out,open('e3b_verify.json','w'))
