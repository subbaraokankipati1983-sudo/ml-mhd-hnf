"""Exact-solution check with wall suction (Gupta & Gupta 1977): f''(0) = -a, a=(fw+sqrt(fw^2+4))/2 for Ha=K=S=phi=D=Sr=Du=0."""
import numpy as np
from eng_common import NAMES, run
for fw in [0.0,0.5,1.0,1.5,2.5,4.0]:
    x=dict(Ha=0,K=0,S=0,fw=fw,D=0,Sr=0,Du=0,phi=0); r=run([x[k] for k in NAMES],tol=1e-9,einf=14,nodes=800)
    a=(fw+np.sqrt(fw**2+4))/2; print(f"fw={fw}: solver Cf={r['Cf']:.8f}  exact={-a:.8f}  |diff|={abs(r['Cf']+a):.1e}")
