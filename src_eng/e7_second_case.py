"""E7: second illustrative application - solute removal from a moving sheet by a suction-assisted water-based layer.
Requirement: wall solute flux j >= j_req.  j = Sh_x * dC * sqrt(b*nu_f)/Sc  (Dm = nu_f/Sc).  Stages: D (deterministic), R<fw> (reliability point), V (verification + rank correlations)."""
from eng_common import *
from scipy.optimize import brentq
from scipy.stats import qmc, spearmanr
import json, sys, time
NOM2=dict(K=0.5,S=0.2,D=0.5,Sr=0.05,Du=0.02)     # assumed operating parameters (small cross-diffusion for a large-Sc solute)
SC0=10.0; KR0=0.5; DC=1.0                          # Schmidt number, reaction parameter, wall concentration excess (kg/m3): assumptions
J_REQ=2.2e-3                                       # kg/(m2 s), required wall solute flux (assumption)
J_PER_SH=DC*np.sqrt(CASE['b']*CASE['nu_f'])        # j = Sh * J_PER_SH / Sc
SH_REQ=J_REQ*SC0/J_PER_SH
REL=dict(Ha=.05,K=.10,S=.05,fw=.05,D=.50,Sr=.20,Du=.20,phi=.05)
def sh_at(fw,phi=0.0,Ha=0.0,**ex):
    d=dict(fw=fw,phi=phi,Ha=Ha); r=evaluate(d,NOM2,tol=1e-7,Sc=SC0,Kr=KR0,**ex)
    if r is None: r=evaluate(d,NOM2,tol=1e-7,Sc=SC0,Kr=KR0,einf=14,nodes=1000,**ex)
    return r
def sample_j(x0,u,rel=REL):
    x=[x0[i]*(1+rel[nm]*u[i]) for i,nm in enumerate(NAMES)]; x[NAMES.index('phi')]=max(x[NAMES.index('phi')],0)
    sc=SC0*(1+0.2*u[8]); kr=KR0*(1+0.2*u[9])
    r=run(x,tol=1e-6,Sc=sc,Kr=kr) or run(x,tol=1e-6,Sc=sc,Kr=kr,einf=14,nodes=1000)
    return (None,None,None) if r is None else (r['Sh']*J_PER_SH/sc, r['Nu'], r['Cf'])
which=sys.argv[1]
if which=='D':
    out=dict(SH_REQ=SH_REQ,J_REQ=J_REQ,J_PER_SH=J_PER_SH)
    f=lambda fw: sh_at(fw)['Sh']-SH_REQ
    out['fw_req']=brentq(f,1.0,4.0,xtol=1e-4)
    base=sh_at(1.5); out['baseline']=dict(Sh=base['Sh'],j=base['Sh']*J_PER_SH/SC0,Nu=base['Nu'],Cf=base['Cf'])
    # does particle loading or field help?  required fw for several (phi,Ha)
    out['fw_req_phi_Ha']={}
    for phi in (0.0,0.04,0.08):
        for Ha in (0.0,2.0,5.0):
            g=lambda fw: sh_at(fw,phi,Ha)['Sh']-SH_REQ
            try: out['fw_req_phi_Ha'][f'{phi}_{Ha}']=brentq(g,1.0,4.5,xtol=1e-3)
            except Exception: out['fw_req_phi_Ha'][f'{phi}_{Ha}']=None
    # asymptotic check Sh ~ Sc*fw (Sr=Du=0): difference at several suction values and Sc
    out['asym']=[]
    for sc in (10.0,50.0,100.0):
        for fw in (1.0,2.0,3.0):
            r=evaluate(dict(fw=fw,phi=0.0,Ha=0.0),dict(K=0.0,S=0.0,D=0.0,Sr=0.0,Du=0.0),tol=1e-8,Sc=sc,Kr=0.0,einf=14,nodes=1000)
            out['asym'].append((sc,fw,r['Sh'],r['Sh']-sc*fw))
    # full wall quantities at the deterministic design
    d=sh_at(out['fw_req']); out['design']=dict(fw=out['fw_req'],Sh=d['Sh'],Nu=d['Nu'],Cf=d['Cf'],q=heat_flux(d['Nu']),dp=DER['dp_per_fw']*out['fw_req'],Ps=power_suction(out['fw_req']))
    print(json.dumps(out,default=float,indent=1)); json.dump(out,open('e7D.json','w'),default=float,indent=1)
elif which.startswith('R'):
    fws=[float(v) for v in which[1:].split(',')]; U=qmc.LatinHypercube(d=10,seed=2468).random(300)*2-1; res={}
    for fw in fws:
        x0=xfull(dict(fw=fw,phi=0.0,Ha=0.0),NOM2); js=[sample_j(x0,u)[0] for u in U]; js=np.array([np.nan if v is None else v for v in js])
        res[str(fw)]=dict(P=float(np.nanmean(js>=J_REQ)),nfail=int(np.isnan(js).sum()),mean=float(np.nanmean(js)),p5=float(np.nanpercentile(js,5)))
        print(fw,res[str(fw)],flush=True)
    import os
    old=json.load(open('e7R.json')) if os.path.exists('e7R.json') else {}; old.update(res); json.dump(old,open('e7R.json','w'),indent=1)
elif which.startswith('V'):
    fws=[float(v) for v in which[1:].split(',')]; U=qmc.LatinHypercube(d=10,seed=1357).random(1000)*2-1; res={}
    for fw in fws:
        x0=xfull(dict(fw=fw,phi=0.0,Ha=0.0),NOM2); rows=[sample_j(x0,u) for u in U]
        j=np.array([np.nan if r[0] is None else r[0] for r in rows]); ok=np.isfinite(j)
        names=NAMES+['Sc','Kr']; X=np.array([[x0[i]*(1+REL[nm]*u[i]) if i<8 else (SC0 if i==8 else KR0)*(1+0.2*u[i]) for i,nm in enumerate(NAMES+['Sc','Kr'])] for u in U]) if False else None
        rho={}
        for i,nm in enumerate(NAMES): rho[nm]=float(spearmanr(U[ok,i],j[ok])[0]) if nm not in ('phi','Ha') or fw<0 else 0.0
        rho['Sc']=float(spearmanr(U[ok,8],j[ok])[0]); rho['Kr']=float(spearmanr(U[ok,9],j[ok])[0])
        res[str(fw)]=dict(P=float(np.mean(j[ok]>=J_REQ)),nfail=int((~ok).sum()),mean=float(j[ok].mean()),cv=float(j[ok].std()/j[ok].mean()),p5=float(np.percentile(j[ok],5)),rho=rho,dp=DER['dp_per_fw']*fw,Ps=power_suction(fw))
        print(fw,res[str(fw)],flush=True)
    import os
    old=json.load(open('e7V.json')) if os.path.exists('e7V.json') else {}; old.update(res); json.dump(old,open('e7V.json','w'),indent=1)
