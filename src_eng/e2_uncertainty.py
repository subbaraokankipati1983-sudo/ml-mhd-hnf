"""E2: Monte Carlo uncertainty propagation through the real solver (1000 LHS samples per case)."""
from eng_common import *
from scipy.stats import qmc, spearmanr
import json, time
o=json.load(open('e1_case.json')); DOR=o['de_runs'][2]['x']       # design of record = lowest-power constrained design (seed 3)
rel_tol = dict(Ha=.05,K=.05,S=.05,fw=.05,D=.05,Sr=.05,Du=.05,phi=.05)           # (A) +-5 % tolerance on every parameter
rel_op  = dict(Ha=.05,K=.10,S=.05,fw=.05,D=.50,Sr=.20,Du=.20,phi=.05)           # (B) tolerance + closure/operating uncertainty
def mc(x0, rel, n=1000, seed=0, tag=''):
    names=NAMES; u=qmc.LatinHypercube(d=8,seed=seed).random(n)*2-1
    X=np.array([[x0[i]*(1+rel[nm]*u[j,i]) for i,nm in enumerate(names)] for j in range(n)])
    rows=[]; t=time.time()
    for x in X:
        r=run(x,tol=1e-6)
        if r is None: r=run(x,tol=1e-6,einf=14,nodes=800)
        rows.append([r['Nu'],r['Cf'],r['Sh']] if r else [np.nan]*3)
    Y=np.array(rows); ok=np.isfinite(Y[:,0])
    res=dict(tag=tag,n=n,conv=int(ok.sum()),sec=time.time()-t)
    for j,k in enumerate(['Nu','Cf','Sh']):
        y=Y[ok,j]; res[k]=dict(mean=float(y.mean()),sd=float(y.std(ddof=1)),cv=float(y.std(ddof=1)/abs(y.mean())),p5=float(np.percentile(y,5)),p50=float(np.percentile(y,50)),p95=float(np.percentile(y,95)),min=float(y.min()),max=float(y.max()))
    res['Nu_samples']=Y[ok,0].tolist(); res['Sh_samples']=Y[ok,2].tolist(); res['Cf_samples']=Y[ok,1].tolist()
    res['P_meet']=float(np.mean(Y[ok,0]>=DER['Nu_req'])); res['P_meet_all']=float(np.sum(Y[ok,0]>=DER['Nu_req'])/n)
    res['spearman_Nu']={nm:float(spearmanr(X[ok,i],Y[ok,0])[0]) for i,nm in enumerate(names)}
    res['spearman_Sh']={nm:float(spearmanr(X[ok,i],Y[ok,2])[0]) for i,nm in enumerate(names)}
    res['Nu_nominal']=float(run(x0,tol=1e-8,einf=12,nodes=1000)['Nu'])
    return res
if __name__=='__main__':
    x_dor=xfull(dict(fw=DOR[0],phi=DOR[1],Ha=DOR[2]))
    xo=[1.095,0.567,0.302,2.676,0.273,1.0,0.793,0.0023]; xo=[xo[i] for i in range(8)]
    # paper reference optimum is given in NAMES order Ha,K,S,fw,D,Sr,Du,phi
    out={'dor':DOR,'x_dor':x_dor}
    out['dor_tol']=mc(x_dor,rel_tol,tag='dor_tol'); print('A',out['dor_tol']['Nu']['mean'],out['dor_tol']['P_meet'],flush=True)
    out['dor_op']=mc(x_dor,rel_op,tag='dor_op'); print('B',out['dor_op']['Nu']['mean'],out['dor_op']['P_meet'],flush=True)
    out['opt_tol']=mc(xo,rel_tol,tag='opt_tol'); print('C',out['opt_tol']['Nu']['mean'],flush=True)
    out['opt_op']=mc(xo,rel_op,tag='opt_op'); print('D',out['opt_op']['Nu']['mean'],flush=True)
    out['rel_tol']=rel_tol; out['rel_op']=rel_op
    json.dump(out,open('e2_uncertainty.json','w'),default=float)
