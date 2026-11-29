"""E5: computational cost, convergence behaviour and efficiency of solver, surrogate and optimiser (objective J of the paper)."""
from eng_common import *
from sklearn.ensemble import GradientBoostingRegressor
from scipy.optimize import differential_evolution
from scipy.stats import qmc
import json, time, tracemalloc, resource, pickle
a=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src','lhs_raw.npy')); ok=a[:,-1]==1
kr=np.array([props(p/2,p/2)['kr'] for p in a[:,7]]); ok=ok&(a[:,5]*a[:,6]<kr); Dm=a[ok]; X=Dm[:,:8]
Y=dict(Cf=Dm[:,8],Cn=Dm[:,9],Nu=Dm[:,10],Sh=Dm[:,11])
fwd=lambda y,t: np.arcsinh(y) if t in('Nu','Sh') else y
inv=lambda z,t: np.sinh(z) if t in('Nu','Sh') else z
out={}
# --- solver per-call cost over 200 random designs in the optimisation box
rng=np.random.default_rng(1); Xr=qmc.scale(qmc.LatinHypercube(d=8,seed=5).random(200),OPT[:,0],OPT[:,1])
ts=[];nn=[];it=[]; 
for tol in [1e-5,1e-8]:
    ts=[];nn=[]
    for x in Xr:
        t=time.perf_counter(); r=run(x,tol=tol); ts.append(time.perf_counter()-t)
        if r: nn.append(len(r['sol'].x))
    out[f'solver_tol{tol:g}']=dict(median=float(np.median(ts)),p25=float(np.percentile(ts,25)),p75=float(np.percentile(ts,75)),p95=float(np.percentile(ts,95)),nodes_median=float(np.median(nn)),nfail=int(200-len(nn)))
tracemalloc.start(); r=run(Xr[0],tol=1e-8); cur,peak=tracemalloc.get_traced_memory(); tracemalloc.stop(); out['solver_peak_MB']=peak/1e6
# --- surrogate: training and prediction cost
t=time.perf_counter(); models={}
for k in ['Cf','Cn','Nu','Sh']:
    models[k]=GradientBoostingRegressor(n_estimators=600,max_depth=4,learning_rate=0.04,subsample=0.9,random_state=0).fit(X,fwd(Y[k],k))
out['sur_train_sec']=time.perf_counter()-t
out['sur_size_MB']=len(pickle.dumps(models))/1e6
Z=qmc.scale(qmc.LatinHypercube(d=8,seed=9).random(100000),OPT[:,0],OPT[:,1])
t=time.perf_counter(); P={k:inv(models[k].predict(Z),k) for k in models}; out['sur_predict_100k_sec']=time.perf_counter()-t
out['sur_per_call_us']=out['sur_predict_100k_sec']/100000*1e6
tracemalloc.start(); _=models['Nu'].predict(Z[:100000]); cur,peak=tracemalloc.get_traced_memory(); tracemalloc.stop(); out['sur_peak_MB']=peak/1e6
out['speedup_per_call']=out['solver_tol1e-05']['median']/(out['sur_per_call_us']*1e-6/4)
Jsur=lambda z: (lambda p: p['Nu']-0.15*np.abs(p['Cf'])-0.05*np.abs(p['Sh']))({k:inv(models[k].predict(np.atleast_2d(z)),k) for k in models})
# --- strategies, seeds 1..5
def solverJ(x):
    r=run(x,tol=1e-5); return -1e3 if r is None else J(r)
def final(x):
    for einf,nodes in [(12,1000),(16,1200),(20,1200)]:
        r=run(x,einf=einf,nodes=nodes,tol=1e-8)
        if r: return J(r),r['Nu']
    return np.nan,np.nan
S={'solver_de':[],'surrogate_de':[],'screen_rank':[],'random_search':[]}
traces={}
for seed in range(1,6):
    # S1 solver-in-the-loop DE (768 calls), with generation trace
    cnt=[0]; tr=[]
    def f(x): cnt[0]+=1; return -solverJ(x)
    def cb(xk,convergence=None): tr.append((cnt[0],-f(xk)))
    t=time.perf_counter(); res=differential_evolution(f,[tuple(r) for r in OPT],seed=seed,popsize=6,maxiter=15,tol=1e-5,mutation=(0.4,1.2),recombination=0.7,polish=False,callback=cb)
    sec=time.perf_counter()-t; Jv,Nv=final(res.x); S['solver_de'].append(dict(seed=seed,calls=cnt[0],sec=sec,J=Jv,Nu=Nv,x=res.x.tolist())); 
    if seed<=3: traces[seed]=tr
    # S2 surrogate-only DE (large budget), then solver verification
    t=time.perf_counter(); res2=differential_evolution(lambda x:-float(Jsur(x)[0]),[tuple(r) for r in OPT],seed=seed,popsize=20,maxiter=150,tol=1e-8,polish=False); sec2=time.perf_counter()-t
    Jv2,Nv2=final(res2.x); S['surrogate_de'].append(dict(seed=seed,calls=0,sec=sec2,J_pred=float(-res2.fun),J=Jv2,Nu=Nv2,x=res2.x.tolist()))
    # S3 surrogate screening of 20000 LHS points, solver re-ranking of the 100 best
    Zs=qmc.scale(qmc.LatinHypercube(d=8,seed=100+seed).random(20000),OPT[:,0],OPT[:,1]); pp={k:inv(models[k].predict(Zs),k) for k in models}
    Jp=pp['Nu']-0.15*np.abs(pp['Cf'])-0.05*np.abs(pp['Sh']); top=np.argsort(-Jp)[:100]
    t=time.perf_counter(); vals=[solverJ(Zs[i]) for i in top]; sec3=time.perf_counter()-t; ib=top[int(np.argmax(vals))]
    Jv3,Nv3=final(Zs[ib]); S['screen_rank'].append(dict(seed=seed,calls=100,sec=sec3,J=Jv3,Nu=Nv3,J_pred=float(Jp[ib])))
    # S4 random search with the same solver budget as S1
    Zr=qmc.scale(qmc.LatinHypercube(d=8,seed=200+seed).random(768),OPT[:,0],OPT[:,1]); t=time.perf_counter(); vr=[solverJ(x) for x in Zr]; sec4=time.perf_counter()-t
    Jv4,Nv4=final(Zr[int(np.argmax(vr))]); S['random_search'].append(dict(seed=seed,calls=768,sec=sec4,J=Jv4,Nu=Nv4))
    print(seed,{k:round(S[k][-1]['J'],2) for k in S},flush=True)
out['strategies']=S; out['traces']={str(k):v for k,v in traces.items()}
out['maxrss_MB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e3
json.dump(out,open('e5_cost.json','w'),default=float)
