"""Check the archived engineering-study results (e1..e5 JSON) against the numbers quoted in the manuscript.
Run from this directory after run_all (or on the archived JSON files):  python3 verify_engineering_results.py"""
import json, numpy as np
ok_all=True
def chk(name,val,target,tol):
    global ok_all
    ok=abs(val-target)<=tol; ok_all&=ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {val:.4g} (paper {target}, tol {tol})")
e1=json.load(open('e1_case.json')); e2=json.load(open('e2_uncertainty.json')); e3=json.load(open('e3_robust.json'))
e3b=json.load(open('e3b_verify.json')); e4=json.load(open('e4_importance.json')); e5=json.load(open('e5_cost.json'))
chk('Nu_req',e1['Nu_req'],18.49,0.02)
chk('baseline Nu',e1['baseline']['Nu'],12.01,0.02); chk('baseline heat flux kW/m2',e1['baseline']['q']/1e3,312,2)
fw=[r['x'][0] for r in e1['de_runs']]; chk('constrained f_w min',min(fw),2.550,0.01); chk('constrained f_w max',max(fw),2.557,0.01)
chk('suction power min W/m2',min(r['P'] for r in e1['de_runs']),155.2,0.3); chk('suction power max W/m2',max(r['P'] for r in e1['de_runs']),155.9,0.3)
chk('P_meet case A',e2['dor_tol']['P_meet'],0.504,0.005); chk('P_meet case B',e2['dor_op']['P_meet'],0.526,0.005)
chk('CV case A %',100*e2['dor_tol']['Nu']['cv'],2.5,0.1); chk('CV case B %',100*e2['dor_op']['Nu']['cv'],3.0,0.1)
chk('opt case B CV %',100*e2['opt_op']['Nu']['cv'],27.5,0.2); chk('opt case B converged',e2['opt_op']['conv'],925,0)
chk('verify f_w=2.55',e3b['2.55']['P'],0.534,0.005); chk('verify f_w=2.70',e3b['2.7']['P'],0.961,0.005); chk('verify f_w=2.80',e3b['2.8']['P'],1.0,0.001)
N=['Ha','K','S','fw','D','Sr','Du','phi']; st=dict(zip(N,e4['sobol']['Nu']['ST']))
chk('Sobol S_T(f_w) for Nu',st['fw'],0.91,0.01); chk('Sobol S_T(Sr) for Sh',dict(zip(N,e4['sobol']['Sh']['ST']))['Sr'],0.85,0.01)
S=e5['strategies']; m=lambda k:np.mean([q['J'] for q in S[k]])
chk('J solver DE',m('solver_de'),41.9,0.1); chk('J surrogate DE',m('surrogate_de'),43.4,0.1); chk('J screen',m('screen_rank'),33.1,0.1); chk('J random',m('random_search'),26.0,0.1)
chk('surrogate over-prediction %',100*(np.mean([q['J_pred'] for q in S['surrogate_de']])/m('surrogate_de')-1),26,1)

# ---- audit-response results (E6)
import glob
V={}
for f in sorted(glob.glob('e6A_*.json')): V.update(json.load(open(f)))
chk('variant adopted: f_w for Nu_req',V['adopted closure']['fw_req'],2.55,0.01)
chk('variant D=0: f_w for Nu_req',V['no dispersion (D=0)']['fw_req'],2.45,0.01)
chk('variant shear-based: f_w for Nu_req',V['shear-based dispersion']['fw_req'],2.58,0.01)
chk('variant molecular-only: Nu at 2.55',V['molecular-only wall flux']['Nu']['2.55'],12.35,0.02)
chk('variant r1=m=0: f_w for Nu_req',V['exactly self-similar scalings (r1=m=0)']['fw_req'],2.72,0.01)
chk('variant r1=m=0: P at f_w=2.80',V['exactly self-similar scalings (r1=m=0)']['P']['2.8'],0.78,0.01)
sh=json.load(open('e6B_shapley.json')); tot=sh['opt']-sh['base']
chk('Shapley share of suction %',100*sh['shapley']['suction f_w']/tot,32.2,0.3); chk('Shapley share Du+Sr %',100*(sh['shapley']['Dufour Du']+sh['shapley']['Soret Sr'])/tot,44.6,0.5)
cl=json.load(open('e6D_classify.json')); chk('non-converged samples with DuSr/A4>=1',cl['ge1_that_fail'],75,0); chk('samples below bound that failed',cl['lt1_that_fail'],0,0)
bud=[json.load(open(f))[-1] for f in sorted(glob.glob('e6C_[0-9].json'))]
chk('larger budget Nu min',min(r['Nu'] for r in bud),48.73,0.05); chk('larger budget Nu max',max(r['Nu'] for r in bud),49.02,0.05)
sh2=json.load(open('e6E_shear.json')); chk('total wall shear baseline Pa',sh2['baseline']['tau_total'],0.588,0.002)

# ---- second application (E7)
e7d=json.load(open('e7D.json')); e7v=json.load(open('e7V.json')); e7r=json.load(open('e7R.json'))
chk('second case: required f_w',e7d['fw_req'],2.3226,0.002)
chk('second case: baseline fraction of requirement',e7d['baseline']['j']/e7d['J_REQ'],0.664,0.005)
chk('second case: P at f_w=2.32',e7v['2.32']['P'],0.491,0.005); chk('second case: P at f_w=2.45',e7v['2.45']['P'],0.990,0.005); chk('second case: P at f_w=2.50',e7v['2.5']['P'],1.0,0.001)
chk('second case: rank correlation j vs f_w',e7v['2.32']['rho']['fw'],0.9925,0.005); chk('second case: CV of j (%)',100*e7v['2.32']['cv'],2.77,0.1)
chk('second case: |Sh - Sc fw| max (Sc=10..100, fw=1..3)',max(abs(a[3]) for a in e7d['asym']),0.94,0.1)
print('ALL PASS' if ok_all else 'SOME CHECKS FAILED'); raise SystemExit(0 if ok_all else 1)
