"""Independent check: build physical fields from the similarity solution and substitute into the ORIGINAL PDEs (2)-(5).
x- and t-derivatives and second y-derivatives are finite differences of the physical fields; units nu_f = b = 1."""
import sys, numpy as np
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src'))
import model
from model import props, make_rhs, solve
def check(par, T_scal=(2.0,1.5), C_scal=(0.0,1.0), label=''):
    r1,m=T_scal; cx,ce=C_scal                      # T-Tinf = x^r1 (1-at)^-m theta ; C-Cinf = x^cx (1-at)^-ce chi
    d=dict(Pr=6.2,Sc=0.6,Kr=0.5,r1=r1,m=m,n=0.5,kfactor=True,A0micro=True,closure='velocity',nu_disp=True); d.update(par)
    out=solve(d,einf=12,nodes=800,tol=1e-10); assert out is not None
    P=out['P']; A0,A1,A2,A3,kr=P['A0'],P['A1'],P['A2'],P['A3'],P['kr']
    Ha,Kv,S,D,Pr,Sc,Kr,Sr,Du=(d[k] for k in ('Ha','K','S','D','Pr','Sc','Kr','Sr','Du'))
    b=1.0; nu=1.0; al=S*b; sol=out['sol']; rhs=make_rhs(P,{**d,'kfactor':True,'A0micro':True,'closure':'velocity','nu_disp':True})
    st=lambda eta: sol.sol(eta)
    def eta(y,t): return y*np.sqrt(b/(nu*(1-al*t)))
    def fields(x,y,t):
        z=st(eta(y,t)); f,fp,fpp,h,hp,th,thp,ch,chp=z; s=np.sqrt(b/(nu*(1-al*t))); g=1-al*t
        u=b*x/g*fp; v=-np.sqrt(nu*b/g)*f; N=b*x/g*s*h
        T=x**r1*g**(-m)*th; C=x**cx*g**(-ce)*ch
        uy=b*x/g*fpp*s; Ny=b*x/g*s*hp*s; Ty=x**r1*g**(-m)*thp*s; Cy=x**cx*g**(-ce)*chp*s
        fe=fp
        return dict(u=u,v=v,N=N,T=T,C=C,uy=uy,Ny=Ny,Ty=Ty,Cy=Cy,fp=fe)
    res={}
    for (x,t,eta0) in [(0.7,0.0,0.4),(1.3,1.2,1.0),(2.0,2.5,1.8)]:
        g=1-al*t; y=eta0*np.sqrt(nu*g/b); H=1e-3
        F=lambda xx,yy,tt: fields(xx,yy,tt)
        c=F(x,y,t); dx=lambda k:(F(x+H,y,t)[k]-F(x-H,y,t)[k])/(2*H); dt=lambda k:(F(x,y,t+H)[k]-F(x,y,t-H)[k])/(2*H)
        dy=lambda k:(F(x,y+H,t)[k]-F(x,y-H,t)[k])/(2*H)
        # second y-derivatives from FD of analytic first derivatives
        uyy=(F(x,y+H,t)['uy']-F(x,y-H,t)['uy'])/(2*H); Nyy=(F(x,y+H,t)['Ny']-F(x,y-H,t)['Ny'])/(2*H)
        Tyy=(F(x,y+H,t)['Ty']-F(x,y-H,t)['Ty'])/(2*H); Cyy=(F(x,y+H,t)['Cy']-F(x,y-H,t)['Cy'])/(2*H)
        Gy=lambda xx,yy,tt:(1+D*F(xx,yy,tt)['fp'])*F(xx,yy,tt)['Ty']; kdTyy=(Gy(x,y+H,t)-Gy(x,y-H,t))/(2*H)
        u,v=c['u'],c['v']
        # (1) continuity
        r_cont=dx('u')+dy('v'); sc_cont=abs(dx('u'))
        # (2) momentum
        B2=Ha*A3/A0*b/g
        L=dt('u')+u*dx('u')+v*c['uy']; Rr=nu*(A1+Kv)/A0*uyy+nu*Kv/A0*c['Ny']-B2*u
        terms2=[L,nu*(A1+Kv)/A0*uyy,nu*Kv/A0*c['Ny'],B2*u]
        # (3) micro-rotation
        Lm=dt('N')+u*dx('N')+v*c['Ny']; Rm=nu*(1+Kv/2)/A0*Nyy-Kv*b/(A0*g)*(2*c['N']+c['uy'])
        terms3=[Lm,nu*(1+Kv/2)/A0*Nyy,Kv*b/(A0*g)*2*c['N'],Kv*b/(A0*g)*c['uy']]
        # (4) energy
        Le=dt('T')+u*dx('T')+v*c['Ty']; Re=(nu/Pr)*kr/A2*kdTyy+Du*nu/(Pr*A2)*Cyy; terms4=[Le,(nu/Pr)*kr/A2*kdTyy,Du*nu/(Pr*A2)*Cyy]
        # (5) concentration
        kr_t=Kr*b/g; Lc=dt('C')+u*dx('C')+v*c['Cy']; Rc=nu/Sc*Cyy+Sr*nu/Sc*Tyy-kr_t*c['C']
        terms5=[Lc,nu/Sc*Cyy,Sr*nu/Sc*Tyy,kr_t*c['C']]
        rel=lambda L_,R_,ts: abs(L_-R_)/max(abs(q) for q in ts)
        res[(x,t,eta0)]=dict(cont=r_cont/sc_cont,mom=rel(L,Rr,terms2),micro=rel(Lm,Rm,terms3),energy=rel(Le,Re,terms4),conc=rel(Lc,Rc,terms5))
    return res
def A4k(P,kr): return kr
if __name__=='__main__':
    par=dict(Ha=1,K=0.5,S=0.2,fw=1.5,D=1.0,Sr=0.5,Du=0.3,phi=0.06)
    for lab,Ts,Cs in [('as stated: T~x^2 t^-1.5, C~t^-1 uniform in x',(2.0,1.5),(0.0,1.0)),('C time-independent',(2.0,1.5),(0.0,0.0))]:
        print('==',lab)
        for k,v in check(par,Ts,Cs).items(): print(k,{a:f'{b:.1e}' for a,b in v.items()})
    print('== cross terms off (Sr=Du=0): isolates the other equations')
    p0=dict(par,Sr=0.0,Du=0.0)
    for k,v in check(p0,(2.0,1.5),(0.0,1.0)).items(): print(k,{a:f'{b:.1e}' for a,b in v.items()})
