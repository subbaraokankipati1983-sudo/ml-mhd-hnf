"""E6: additional analyses requested by the simulated peer review (closure/flux/exponent variants, exact Shapley decomposition,
larger optimizer budget, classification of non-converged samples, total wall shear)."""
from eng_common import *
from scipy.optimize import brentq, differential_evolution
from scipy.stats import qmc
import json, time, itertools, sys
which=sys.argv[1] if len(sys.argv)>1 else 'all'
rel_op=dict(Ha=.05,K=.10,S=.05,fw=.05,D=.50,Sr=.20,Du=.20,phi=.05)
def nu_at(fw,op=None,**extra):
    r=evaluate(dict(fw=fw,phi=0.0,Ha=0.0),op,tol=1e-7,**extra); return None if r is None else r['Nu']
# ---------- A: closure / flux / exponent variants ----------
if which=='all' or which.startswith('A'):
    variants={'adopted closure':({},{}), 'no dispersion (D=0)':({},{'D':0.0}), 'shear-based dispersion':({'closure':'shear'},{}),
              'molecular-only wall flux':({'nu_disp':False},{}), 'exactly self-similar scalings (r1=m=0)':({'r1':0.0,'m':0.0},{})}
    out={}
    U=qmc.LatinHypercube(d=8,seed=1234).random(500)*2-1
    sel=[int(which[1:])] if which.startswith('A') and len(which)>1 else list(range(len(variants)))
    for vi,(name,(extra,op)) in enumerate(variants.items()):
        if vi not in sel: continue
        t=time.time(); rec={'Nu':{}}
        for fw in (2.55,2.70,2.80): rec['Nu'][str(fw)]=nu_at(fw,op,**extra)
        f=lambda fw: (nu_at(fw,op,**extra) or np.nan)-DER['Nu_req']
        try: rec['fw_req']=brentq(f,1.0,5.0,xtol=1e-3)
        except Exception as e: rec['fw_req']=None
        rec['P']={}
        for fw in (2.55,2.70,2.80):
            x0=xfull(dict(fw=fw,phi=0.0,Ha=0.0),op); ok=0; n=0
            for u in U:
                x=[x0[i]*(1+rel_op[nm]*u[i]) for i,nm in enumerate(NAMES)]; x[NAMES.index('phi')]=max(x[NAMES.index('phi')],0)
                r=run(x,tol=1e-6,**extra) or run(x,tol=1e-6,einf=14,nodes=800,**extra)
                if r: n+=1; ok+= r['Nu']>=DER['Nu_req']
            rec['P'][str(fw)]=ok/500.0
        rec['sec']=time.time()-t; out[name]=rec; print(name,rec,flush=True)
        json.dump({name:rec},open(f'e6A_{vi}.json','w'),indent=1,default=float)
# ---------- B: exact Shapley decomposition of the Nu gain ----------
if which in('all','B'):
    xb=dict(Ha=1,K=0.5,S=0.2,fw=1.5,D=1.0,Sr=0.5,Du=0.3,phi=0.06); xo=dict(Ha=1.095,K=0.567,S=0.302,fw=2.676,D=0.273,Sr=1.0,Du=0.793,phi=0.0023)
    groups={'suction f_w':['fw'],'Dufour Du':['Du'],'Soret Sr':['Sr'],'micropolarity K':['K'],'Ha and S':['Ha','S'],'dispersion D':['D'],'loading phi':['phi']}
    names=list(groups); val={}
    for k in range(len(names)+1):
        for S_ in itertools.combinations(range(len(names)),k):
            x=dict(xb)
            for i in S_:
                for p in groups[names[i]]: x[p]=xo[p]
            r=run([x[n] for n in NAMES],tol=1e-8,einf=12,nodes=1000); val[S_]=r['Nu']
    from math import factorial
    n=len(names); sh={}
    for i in range(n):
        tot=0
        for k in range(n):
            for S_ in itertools.combinations([j for j in range(n) if j!=i],k):
                w=factorial(k)*factorial(n-k-1)/factorial(n); tot+=w*(val[tuple(sorted(S_+(i,)))]-val[S_])
        sh[names[i]]=tot
    out=dict(base=val[()],opt=val[tuple(range(n))],shapley=sh)
    # forward and reverse sequential for reference
    print(out,flush=True); json.dump(out,open('e6B_shapley.json','w'),indent=1)
# ---------- D: classification of non-converged samples (case B, unconstrained optimum) ----------
if which in('all','D'):
    xo=[1.095,0.567,0.302,2.676,0.273,1.0,0.793,0.0023]
    u=qmc.LatinHypercube(d=8,seed=0).random(1000)*2-1
    X=np.array([[xo[i]*(1+rel_op[nm]*u[j,i]) for i,nm in enumerate(NAMES)] for j in range(1000)])
    ratio=np.array([x[6]*x[5]/props(x[7]/2,x[7]/2)['kr'] for x in X])
    import os; os.environ["MAXN"]="4000"
    idx_ge=np.where(ratio>=1)[0]; idx_lt=np.where(ratio<1)[0][:150]
    fail_ge=sum(run(X[j],tol=1e-6) is None for j in idx_ge); fail_lt=sum(run(X[j],tol=1e-6) is None for j in idx_lt)
    out=dict(n=1000,ratio_ge1=int(len(idx_ge)),ge1_that_fail=int(fail_ge),lt1_checked=int(len(idx_lt)),lt1_that_fail=int(fail_lt),max_ratio=float(ratio.max()))
    print(out,flush=True); json.dump(out,open('e6D_classify.json','w'),indent=1)
# ---------- E: full wall shear ----------
if which in('all','E'):
    out={}
    for name,d in {'baseline':dict(fw=1.5,phi=0.06,Ha=1.0),'constrained optimum':dict(fw=2.5502,phi=2.6e-4,Ha=0.2863),'fw=2.70':dict(fw=2.70,phi=0.0,Ha=0.0),'fw=2.80':dict(fw=2.80,phi=0.0,Ha=0.0)}.items():
        a=evaluate(d,tol=1e-8,einf=12,nodes=1000); b=evaluate(d,tol=1e-8,einf=12,nodes=1000,cf_total=True)
        out[name]=dict(Cf=a['Cf'],Cf_total=b['Cf'],tau=DER['tau_per_Cf']*abs(a['Cf']),tau_total=DER['tau_per_Cf']*abs(b['Cf']))
    print(out,flush=True); json.dump(out,open('e6E_shear.json','w'),indent=1)
# ---------- C: larger optimizer budget ----------
if which=='all' or which.startswith('C'):
    out=[]
    def solverJ(x):
        r=run(x,tol=1e-5); return -1e3 if r is None else J(r)
    seeds=[int(which[1:])] if which.startswith('C') and len(which)>1 else [1,2,3]
    for seed in seeds:
        t=time.time(); res=differential_evolution(lambda x:-solverJ(x),[tuple(r) for r in OPT],seed=seed,popsize=12,maxiter=40,tol=1e-6,mutation=(0.4,1.2),recombination=0.7,polish=False)
        rr=run(res.x,tol=1e-8,einf=12,nodes=1000) or run(res.x,tol=1e-8,einf=16,nodes=1200)
        out.append(dict(seed=seed,x=res.x.tolist(),Nu=rr['Nu'],J=J(rr),nfev=int(res.nfev),sec=time.time()-t)); print(out[-1],flush=True)
        json.dump(out,open(f'e6C_{seed}.json','w'),indent=1)
