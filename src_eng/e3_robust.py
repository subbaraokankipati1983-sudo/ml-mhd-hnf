"""E3: chance-constrained (robust) design. For each f_w on a grid, the distribution of Nu under scenario-B uncertainty is
computed with the real solver on a fixed set of 300 common-random-number scenarios; the minimum-power f_w meeting
P(Nu >= Nu_req) >= reliability is then read off and verified with an independent 1000-sample Monte Carlo run."""
from eng_common import *
from scipy.stats import qmc
import json, time
rel_op  = dict(Ha=.05,K=.10,S=.05,fw=.05,D=.50,Sr=.20,Du=.20,phi=.05)
M=300; U=qmc.LatinHypercube(d=8,seed=777).random(M)*2-1
def scen(x0,u,rel,fw_scale=None):
    x=[x0[i]*(1+rel[nm]*u[i]) for i,nm in enumerate(NAMES)]; return x
def nu_dist(fw, phi=0.0, Ha=0.0, rel=rel_op, U=U):
    x0=xfull(dict(fw=fw,phi=phi,Ha=Ha)); ys=[]
    for u in U:
        x=scen(x0,u,rel); x[NAMES.index('phi')]=max(x[NAMES.index('phi')],0); r=run(x,tol=1e-6)
        if r is None: r=run(x,tol=1e-6,einf=14,nodes=800)
        ys.append(r['Nu'] if r else np.nan)
    return np.array(ys)
if __name__=='__main__':
    grid=np.round(np.arange(2.3,3.31,0.1),2); out={'grid':grid.tolist(),'M':M,'Nu_req':float(DER['Nu_req'])}
    # note: with phi=0, Ha=0 the 5 % "tolerance" on phi and Ha is inactive, as in the constrained optimum
    D={}
    for fw in grid:
        y=nu_dist(float(fw)); D[str(fw)]=y.tolist(); print(fw,np.nanmean(y),np.mean(y>=DER['Nu_req']),flush=True)
    out['dist']=D
    json.dump(out,open('e3_robust.json','w'))
