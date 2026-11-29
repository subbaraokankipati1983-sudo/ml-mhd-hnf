import json,sys,os,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,'.')
from eng_common import DER, power_suction
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6})
e3=json.load(open('e3_robust.json')); Nq=e3['Nu_req']; grid=np.array(e3['grid']); P=np.array([np.mean(np.array(e3['dist'][str(g)])>=Nq) for g in grid])
v=json.load(open('e3b_verify.json'))
fig,axs=plt.subplots(1,2,figsize=(7.2,2.7))
axs[0].plot(grid,100*P,'ko-',ms=3,lw=0.8,label='300 design scenarios'); axs[0].plot([float(k) for k in v],[100*x['P'] for x in v.values()],'rs',ms=5,mfc='none',label='independent 1000-sample check')
axs[0].set_xlabel('suction parameter $f_w$'); axs[0].set_ylabel('P(Nu$_x\\geq$Nu$_{req}$) (%)'); axs[0].legend(frameon=False,fontsize=7,loc='lower right'); axs[0].set_title('(a) probability of meeting the flux',fontsize=8)
levels=[0.5,0.8,0.9,0.95,0.99]; fwr=[np.interp(r,P,grid) for r in levels]; pw=[power_suction(f) for f in fwr]
axs[1].plot([100*r for r in levels],[100*(p/pw[0]-1) for p in pw],'ko-',ms=3,lw=0.8); axs[1].set_xlabel('required reliability (%)'); axs[1].set_ylabel('extra suction power (%)'); axs[1].set_title('(b) price of reliability',fontsize=8)
for r,f,p in zip(levels,fwr,pw): axs[1].annotate('$f_w$=%.2f'%f,(100*r,100*(p/pw[0]-1)),textcoords='offset points',xytext=(-6,6),fontsize=6.5,ha='right')
plt.savefig('../figures_eng/Figure_16.pdf',bbox_inches='tight'); plt.savefig('../figures_eng/Figure_16.png',dpi=500,bbox_inches='tight')
print({r:(round(f,3),round(p,1),round(p/pw[0]*100-100,1)) for r,f,p in zip(levels,fwr,pw)}); print(v)
