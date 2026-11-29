"""Shared definitions for the engineering design study (case study, constraints, uncertainty)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import *   # NAMES, run, props, J, SAMP, OPT, MODEL
import numpy as np

# ---- illustrative dimensional case: porous-wall (suction) cooling of a continuously moving hot sheet ----
CASE = dict(
    nu_f=8.93e-7, mu_f=8.9e-4, k_f=0.613, rho_f=997.1, cp_f=4179.0,   # water, 25 C
    b=1.0,         # stretching (strain) rate, 1/s     U_w(x)=b x
    L=0.20,        # station of interest, m            U_w(L)=0.20 m/s
    dT=40.0,       # local wall-to-coolant temperature excess at the station, K
    q_req=4.8e5,   # required local wall heat flux, W/m^2  (48 W/cm^2)
    t_p=3.0e-3,    # porous-wall thickness, m
    K_p=1.0e-13,   # porous-wall permeability, m^2
    dp_max=8.0e4,  # allowable suction pressure drop across the porous wall, Pa
    tau_max=2.0,   # allowable wall shear stress on the sheet surface, Pa
)
def derived(c=CASE):
    c = dict(c)
    c['U_L'] = c['b']*c['L']
    c['Re_L'] = c['U_L']*c['L']/c['nu_f']
    c['q_per_Nu'] = c['k_f']*c['dT']/c['L']*np.sqrt(c['Re_L'])         # W/m^2 per unit reduced Nu
    c['Nu_req'] = c['q_req']/c['q_per_Nu']
    c['vw_per_fw'] = np.sqrt(c['nu_f']*c['b'])                          # m/s per unit f_w
    c['dp_per_fw'] = c['mu_f']*c['vw_per_fw']*c['t_p']/c['K_p']          # Pa per unit f_w (Darcy)
    c['fw_dpmax'] = c['dp_max']/c['dp_per_fw']
    c['tau_per_Cf'] = c['mu_f']*c['b']*c['L']*np.sqrt(c['b']/c['nu_f'])  # Pa per unit |C_f| (C_f carries A1)
    return c
DER = derived()

def power_suction(fw):          # W/m^2, suction pump power per unit wall area, dp*v_w
    return DER['dp_per_fw']*fw * DER['vw_per_fw']*fw
def power_drag(Cf):             # W/m^2, shear power on the moving sheet, tau_w*U_w(L)
    return DER['tau_per_Cf']*abs(Cf) * DER['U_L']
def heat_flux(Nu): return DER['q_per_Nu']*Nu

# operating (non-controllable) parameters, nominal values used in the case study
NOM = dict(K=0.5, S=0.2, D=0.5, Sr=0.5, Du=0.3)
# design (controllable) variables: suction f_w, loading phi, Ha (applied field)
DESIGN = ['fw','phi','Ha']
def xfull(d, op=None):
    p = dict(NOM); p.update(op or {}); p.update(d)
    return [p[k] for k in NAMES]
def evaluate(d, op=None, tol=1e-6, **kw):
    return run(xfull(d, op), tol=tol, **kw)
def adm_ratio(x):
    d = dict(zip(NAMES, x)); return d['Du']*d['Sr']/props(d['phi']/2, d['phi']/2)['kr']
