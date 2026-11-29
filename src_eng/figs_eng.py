import json, sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,'.')
from eng_common import DER
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6})
OUT='../figures_eng/'; os.makedirs(OUT,exist_ok=True)
def save(n): plt.savefig(OUT+n+'.pdf',bbox_inches='tight'); plt.savefig(OUT+n+'.png',dpi=500,bbox_inches='tight'); plt.close()
e1=json.load(open('e1_case.json')); e2=json.load(open('e2_uncertainty.json')); e3=json.load(open('e3_robust.json'))
e4=json.load(open('e4_importance.json')); e5=json.load(open('e5_cost.json'))
N=['Ha','K','S','$f_w$','D','Sr','Du','$\\phi$']
# ---- Fig 13: case study
sc=e1['scan']; fw=[s['fw'] for s in sc]; nu0=[s['Nu0'] for s in sc]; nu1=[s['Nu1'] for s in sc]
fig,ax=plt.subplots(figsize=(4.6,3.2))
ax.plot(fw,nu0,'k-',lw=1.2,label='$\\phi=0$, Ha$=0$'); ax.plot(fw,nu1,'b--',lw=1.0,label='$\\phi=0.06$, Ha$=1$')
ax.axhline(DER['Nu_req'],color='r',lw=0.9); ax.text(0.55,DER['Nu_req']+0.3,'required Nu$_{req}$=%.1f (480 kW/m$^2$)'%DER['Nu_req'],color='r',fontsize=7)
ax.axvline(DER['fw_dpmax'],color='g',lw=0.9,ls=':'); ax.text(DER['fw_dpmax']-0.05,12.5,'80 kPa budget',color='g',rotation=90,ha='right',fontsize=7)
b=e1['baseline']['Nu']; ax.plot([1.5],[b],'bs',ms=5); ax.annotate('baseline\n(65% of flux)',(1.5,b),(0.7,15),fontsize=7,arrowprops=dict(arrowstyle='-',lw=0.5))
d=np.mean([r['x'][0] for r in e1['de_runs']]); ax.plot([d],[DER['Nu_req']],'ko',ms=5); ax.annotate('constrained optimum\n$f_w$=%.2f'%d,(d,DER['Nu_req']),(1.7,21),fontsize=7,arrowprops=dict(arrowstyle='-',lw=0.5))
ax.set_xlabel('suction parameter $f_w$'); ax.set_ylabel('Nu$_x$/Re$_x^{1/2}$'); ax.set_xlim(0.5,3.2)
a2=ax.secondary_yaxis('right',functions=(lambda y:y*DER['q_per_Nu']/1e3,lambda q:q*1e3/DER['q_per_Nu'])); a2.set_ylabel('wall heat flux (kW/m$^2$)')
ax.legend(frameon=False,fontsize=7,loc='lower right',bbox_to_anchor=(0.9,0.0)); save('Figure_13')
# ---- Fig 14: importance
fig,axs=plt.subplots(1,3,figsize=(7.2,2.5)); x=np.arange(8); w=0.27
for ax,t in zip(axs,['Nu','Sh','Cf']):
    p=np.clip(np.array(e4['perm'][t]['mean']),0,None); p=p/p.sum(); so=np.array(e4['sobol'][t]['ST']); so=so/so.sum()
    ax.bar(x-w,p,w,label='permutation (surrogate)',color='#9fc5e8'); ax.bar(x,so,w,label='Sobol $S_T$ (solver)',color='#6aa84f')
    if t in e4['shap']:
        s=np.array(e4['shap'][t]['mean_abs']); ax.bar(x+w,s/s.sum(),w,label='Shapley (surrogate)',color='#f6b26b')
    ax.set_xticks(x); ax.set_xticklabels(N,fontsize=6.5); ax.set_title({'Nu':'Nu$_x$','Sh':'Sh$_x$','Cf':'$C_f$'}[t],fontsize=8); ax.set_ylim(0,1)
axs[0].set_ylabel('normalised importance'); axs[0].legend(frameon=False,fontsize=6); save('Figure_14')
# ---- Fig 15: Monte Carlo
fig,axs=plt.subplots(1,3,figsize=(7.2,2.4))
for ax,k,tt in zip(axs,['dor_tol','dor_op','opt_op'],['(a) design, $\\pm5\\%$ tolerance','(b) design, closure uncertainty','(c) 8-variable optimum, case B']):
    y=np.array(e2[k]['Nu_samples']); ax.hist(y,bins=30,color='#9fc5e8',ec='k',lw=0.3)
    if k!='opt_op': ax.axvline(DER['Nu_req'],color='r',lw=1)
    ax.set_title(tt,fontsize=7); ax.set_xlabel('Nu$_x$/Re$_x^{1/2}$')
    ax.text(0.97,0.95,'n=%d\nmean %.1f\nCV %.1f%%'%(e2[k]['conv'],y.mean(),100*e2[k]['Nu']['cv']),transform=ax.transAxes,ha='right',va='top',fontsize=6.5)
axs[0].set_ylabel('count'); save('Figure_15')
# ---- Fig 17: cost/convergence
fig,axs=plt.subplots(1,2,figsize=(7.2,2.6))
for s,tr in e5['traces'].items():
    c=np.array(tr); axs[0].plot(c[:,0],c[:,1],'o-',ms=2,lw=0.8,label='seed '+s)
axs[0].set_xlabel('solver calls'); axs[0].set_ylabel('best $J$ in population'); axs[0].legend(frameon=False,fontsize=7); axs[0].set_title('(a) solver-in-the-loop DE',fontsize=8)
S=e5['strategies']; names=[('solver_de','solver DE'),('surrogate_de','surrogate DE'),('screen_rank','screen+re-rank'),('random_search','random')]
for i,(k,l) in enumerate(names):
    axs[1].plot([i]*5,[q['J'] for q in S[k]],'ko',ms=3)
    if 'J_pred' in S[k][0]: axs[1].plot([i+0.25]*5,[q['J_pred'] for q in S[k]],'r^',ms=3,label='surrogate prediction' if i==1 else None)
axs[1].set_xticks(range(4)); axs[1].set_xticklabels([n[1] for n in names],fontsize=6.5); axs[1].set_ylabel('solver-verified $J$ (dots)'); axs[1].set_title('(b) verified objective, 5 seeds',fontsize=8); axs[1].legend(frameon=False,fontsize=6.5)
save('Figure_17')
print('ok')
