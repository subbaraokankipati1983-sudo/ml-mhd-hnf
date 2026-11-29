import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'serif','font.size':8})
fig,ax=plt.subplots(figsize=(7.2,4.3)); ax.set_xlim(0,100); ax.set_ylim(0,60); ax.axis('off')
B=[("1  Physical system","porous-wall cooling of a moving\nsheet; hybrid-nanofluid coolant;\napplied magnetic field",'#e8eef7'),
("2  Mathematical model","micropolar MHD flow, Soret-Dufour\ncoupling, dispersion, reaction",'#e8eef7'),
("3  Similarity transformation","exact reduction to a 9th-order\nboundary-value problem",'#e8eef7'),
("4  Numerical solver","collocation + Chebyshev check;\nadmissibility test Du Sr < k_hnf/k_f",'#d9ead3'),
("5  Machine learning","GBT surrogate: screening,\nimportance; never the final value",'#fff2cc'),
("6  Differential evolution","solver re-solves every candidate;\nconstraints: T-limit, dp, shear, margin",'#d9ead3'),
("7  Optimal engineering design","f_w, phi, Ha at a stated reliability\nlevel, with guideline ranges",'#f4cccc')]
w=21.5; h=15; xs=[2+i*(w+3.3) for i in range(4)]
pos=[(xs[i],38) for i in range(4)]+[(xs[3-j],12) for j in range(3)]   # snake
pos[4]=(xs[3],14); pos[5]=(xs[2],14); pos[6]=(xs[1],14)
for (t,s,c),(x,y) in zip(B,pos):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.2",fc=c,ec='#333',lw=0.8))
    ax.text(x+w/2,y+h-3.6,t,ha='center',va='center',fontsize=5.4,fontweight='bold'); ax.text(x+w/2,y+5.2,s,ha="center",va="center",fontsize=4.8)
def arr(p,q,**k): ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=8,lw=0.9,color='#333',**k))
for i in range(3): arr((pos[i][0]+w+0.4,pos[i][1]+h/2),(pos[i+1][0]-0.4,pos[i+1][1]+h/2))
arr((pos[3][0]+w/2,pos[3][1]-0.4),(pos[4][0]+w/2,pos[4][1]+h+0.4))
arr((pos[4][0]-0.4,pos[4][1]+h/2),(pos[5][0]+w+0.4,pos[5][1]+h/2)); arr((pos[5][0]-0.4,pos[5][1]+h/2),(pos[6][0]+w+0.4,pos[6][1]+h/2))
ax.add_patch(FancyArrowPatch((pos[5][0]+w*0.3,pos[5][1]+h+0.4),(pos[3][0]+w*0.2,pos[3][1]-0.4),connectionstyle="arc3,rad=0.0",arrowstyle='-|>',mutation_scale=8,lw=0.9,color='#38761d',linestyle='--'))
ax.text(pos[3][0]-1,33.6,'solver in the loop',fontsize=5.8,color='#38761d',ha='right',rotation=0)
ax.add_patch(FancyBboxPatch((2,1.5),96,6.5,boxstyle="round,pad=0.2,rounding_size=0.8",fc='#f3f3f3',ec='#777',lw=0.6))
ax.text(50,4.7,'Engineer supplies: required heat flux, allowed wall excess temperature, suction pressure budget,\nshear limit, reliability level and the uncertainty of the operating parameters',ha='center',va='center',fontsize=5.8)
for x in [pos[6][0]+w/2]: arr((x,8.3),(x,pos[6][1]-0.4))
import os; os.makedirs('../figures_eng',exist_ok=True)
plt.savefig('../figures_eng/Figure_12.pdf',bbox_inches='tight'); plt.savefig('../figures_eng/Figure_12.png',dpi=500,bbox_inches='tight')
