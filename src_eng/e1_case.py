"""E1: deterministic constrained engineering design (solver in the loop).
minimise specific power P = P_suction + P_drag  s.t.  Nu >= Nu_req (wall-temperature limit at the required flux),
dp <= dp_max (suction pressure budget), tau_w <= tau_max, Du*Sr/A4 <= 0.9 (admissibility margin)."""
from eng_common import *
from scipy.optimize import differential_evolution
import json, time
LO=np.array([0.5,0.0,0.0]); HI=np.array([3.2,0.08,5.0])     # fw, phi, Ha
def metrics(d, op=None, tol=1e-6, **kw):
    r=evaluate(dict(fw=d[0],phi=d[1],Ha=d[2]),op,tol=tol,**kw)
    if r is None: return None
    P=power_suction(d[0])+power_drag(r['Cf'])
    return dict(Nu=r['Nu'],Cf=r['Cf'],Sh=r['Sh'],Cn=r['Cn'],q=heat_flux(r['Nu']),P=P,Ps=power_suction(d[0]),Pd=power_drag(r['Cf']),
                dp=DER['dp_per_fw']*d[0],tau=DER['tau_per_Cf']*abs(r['Cf']),vw=DER['vw_per_fw']*d[0],
                Twall_excess_req=DER['dT']*DER['Nu_req']/r['Nu'], rms=r['rms'])
def penalised(d, op=None, nu_req=None, ratio_cap=0.9, tol=1e-5):
    nu_req = DER['Nu_req'] if nu_req is None else nu_req
    x=xfull(dict(fw=d[0],phi=d[1],Ha=d[2]),op)
    if adm_ratio(x)>ratio_cap: return 1e3
    m=metrics(d,op,tol=tol)
    if m is None or not np.isfinite(m['Nu']): return 1e3
    viol = max(0,(nu_req-m['Nu'])/nu_req) + max(0,(m['dp']-DER['dp_max'])/DER['dp_max']) + max(0,(m['tau']-DER['tau_max'])/DER['tau_max'])
    return m['P']/100.0 + 1e3*viol
def de_design(seed, op=None, nu_req=None, maxiter=18, pop=8, trace=None):
    cnt=[0]
    def f(x):
        cnt[0]+=1; return penalised(x,op,nu_req)
    def cb(xk, convergence=None):
        if trace is not None: trace.append((cnt[0], float(f(xk))-0 ))
    res=differential_evolution(f,list(zip(LO,HI)),seed=seed,popsize=pop,maxiter=maxiter,tol=1e-6,mutation=(0.4,1.2),recombination=0.7,polish=False,callback=cb)
    return res.x, cnt[0]
if __name__=='__main__':
    out={'DER':{k:float(v) for k,v in DER.items()},'NOM':NOM}
    # reference designs
    out['baseline']=metrics([1.5,0.06,1.0])
    out['baseline_nu_req_ratio']=out['baseline']['q']/CASE['q_req']
    # paper's 8-variable optimum evaluated at its own operating parameters, dimensionalised
    xo=[1.095,0.567,0.302,2.676,0.273,1.0,0.793,0.0023]; ro=run(xo,tol=1e-8,einf=12,nodes=1000)
    out['paper_opt']=dict(Nu=ro['Nu'],Cf=ro['Cf'],Sh=ro['Sh'],q=heat_flux(ro['Nu']),dp=DER['dp_per_fw']*2.676,Ps=power_suction(2.676),Pd=power_drag(ro['Cf']),vw=DER['vw_per_fw']*2.676)
    # scan of Nu vs fw at nominal operating parameters (phi=0,Ha=0) and (phi=0.06,Ha=1)
    scan=[]
    for fw in np.linspace(0.5,3.2,28):
        a=metrics([fw,0.0,0.0]); b=metrics([fw,0.06,1.0])
        scan.append(dict(fw=float(fw),Nu0=a['Nu'],Nu1=b['Nu'],P0=a['P'],dp=a['dp'],q0=a['q'],q1=b['q']))
    out['scan']=scan
    # constrained solver-in-the-loop design, 5 seeds
    runs=[]; traces=[]
    for s in range(1,6):
        t=time.time(); tr=[]; x,n=de_design(s,trace=tr); sec=time.time()-t
        m=metrics(x,tol=1e-8,einf=12,nodes=1000)
        runs.append(dict(seed=s,x=[float(v) for v in x],evals=n,sec=sec,**m)); traces.append(tr)
        print(s,x,m['Nu'],m['P'],sec,flush=True)
    out['de_runs']=runs; out['de_traces']=traces
    out['Nu_req']=float(DER['Nu_req'])
    json.dump(out,open('e1_case.json','w'),indent=1,default=float)
