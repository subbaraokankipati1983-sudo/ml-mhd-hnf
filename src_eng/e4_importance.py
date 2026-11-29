"""E4: parameter-importance analysis. (i) hold-out permutation importance of the GBT surrogates, (ii) Monte-Carlo Shapley values,
(iii) SOLVER-BASED total-order Sobol indices (Jansen, N=256 base samples, 2560 solver calls), (iv) Spearman rank correlation on the dataset."""
from eng_common import *
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from scipy.stats import qmc, spearmanr
import json, time
a=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src','lhs_raw.npy')); ok=a[:,-1]==1
kr=np.array([props(p/2,p/2)['kr'] for p in a[:,7]]); ok=ok&(a[:,5]*a[:,6]<kr)
Dm=a[ok]; X=Dm[:,:8]; Y=dict(Cf=Dm[:,8],Cn=Dm[:,9],Nu=Dm[:,10],Sh=Dm[:,11])
fwd=lambda y,t: np.arcsinh(y) if t in('Nu','Sh') else y
inv=lambda z,t: np.sinh(z) if t in('Nu','Sh') else z
gbt=lambda: GradientBoostingRegressor(n_estimators=600,max_depth=4,learning_rate=0.04,subsample=0.9,random_state=0)
out={'n':int(len(X))}
rng=np.random.default_rng(5)
# (i) hold-out permutation importance (drop in R^2 on the original scale), 5-fold x 10 permutations
perm={}
for t in ['Nu','Sh','Cf']:
    imp=np.zeros((5,8)); 
    for k,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=3).split(X)):
        m=gbt().fit(X[tr],fwd(Y[t][tr],t)); base=r2_score(Y[t][te],inv(m.predict(X[te]),t))
        for j in range(8):
            d=[]
            for r in range(10):
                Xp=X[te].copy(); Xp[:,j]=rng.permutation(Xp[:,j]); d.append(base-r2_score(Y[t][te],inv(m.predict(Xp),t)))
            imp[k,j]=np.mean(d)
    perm[t]=dict(mean=imp.mean(0).tolist(),sd=imp.std(0).tolist())
    print('perm',t,np.round(imp.mean(0),3),flush=True)
out['perm']=perm
# (ii) Monte-Carlo Shapley values (interventional, background = 100 training rows) for Nu and Sh
shap={}
for t in ['Nu','Sh']:
    m=gbt().fit(X,fwd(Y[t],t)); f=lambda Z: inv(m.predict(Z),t)
    idx=rng.choice(len(X),150,replace=False); bg=X[rng.choice(len(X),100,replace=False)]
    phi=np.zeros((len(idx),8))
    for ii,i in enumerate(idx):
        x=X[i]
        for rep in range(40):
            perm_=rng.permutation(8); z=bg[rng.integers(0,100)].copy()
            Z=[z.copy()]
            for j in perm_:
                z=z.copy(); z[j]=x[j]; Z.append(z)
            P=f(np.array(Z)); 
            for pos,j in enumerate(perm_): phi[ii,j]+=(P[pos+1]-P[pos])/40
    shap[t]=dict(mean_abs=np.abs(phi).mean(0).tolist())
    print('shap',t,np.round(np.abs(phi).mean(0),3),flush=True)
out['shap']=shap
# (iv) Spearman on the dataset (solver values)
out['spearman']={t:[float(spearmanr(X[:,j],Y[t])[0]) for j in range(8)] for t in ['Nu','Sh','Cf']}
# (iii) solver-based Sobol, optimization box
N=256; S=qmc.Sobol(d=16,scramble=True,seed=11).random(N); lo=OPT[:,0]; hi=OPT[:,1]
A=lo+S[:,:8]*(hi-lo); B=lo+S[:,8:]*(hi-lo)
def ev(x):
    r=run(x,tol=1e-6) or run(x,tol=1e-6,einf=14,nodes=800)
    return [r['Nu'],r['Sh'],r['Cf']] if r else [np.nan]*3
t0=time.time(); fA=np.array([ev(x) for x in A]); fB=np.array([ev(x) for x in B])
fAB=[]
for j in range(8):
    ABj=A.copy(); ABj[:,j]=B[:,j]; fAB.append(np.array([ev(x) for x in ABj])); print('sobol col',j,round(time.time()-t0),flush=True)
fAB=np.array(fAB)   # 8 x N x 3
out['sobol_sec']=time.time()-t0; out['sobol_nfail']=int(np.isnan(fA).any(1).sum()+np.isnan(fB).any(1).sum()+np.isnan(fAB).any(2).sum())
def jansen(fa,fb,fab,B=500):
    ok=np.isfinite(fa)&np.isfinite(fb)&np.isfinite(fab).all(0)
    fa,fb,fab=fa[ok],fb[ok],fab[:,ok]; var=np.var(np.concatenate([fa,fb]),ddof=1)
    st=lambda idx: [0.5*np.mean((fa[idx]-fab[j][idx])**2)/np.var(np.concatenate([fa[idx],fb[idx]]),ddof=1) for j in range(8)]
    ST=st(np.arange(len(fa))); bs=np.array([st(rng.integers(0,len(fa),len(fa))) for _ in range(B)])
    return dict(ST=[float(v) for v in ST],lo=np.percentile(bs,2.5,axis=0).tolist(),hi=np.percentile(bs,97.5,axis=0).tolist())
out['sobol']={t:jansen(fA[:,k],fB[:,k],fAB[:,:,k]) for k,t in enumerate(['Nu','Sh','Cf'])}
for t in out['sobol']: print('sobol',t,np.round(out['sobol'][t]['ST'],3))
json.dump(out,open('e4_importance.json','w'))
