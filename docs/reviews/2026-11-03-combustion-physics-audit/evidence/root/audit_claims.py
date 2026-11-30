"""Read-only manuscript audit. Writes only beside this standalone audit script."""
from pathlib import Path
import sys, json
import numpy as np

ROOT = Path('/Users/janshao/NSM_related')
ISO = ROOT / 'new_paper_calculations/26-10-27/isothermal'
sys.path[:0] = [str(ROOT), str(ISO), str(ISO / 'xi_fit')]
import _iso_common as common
import _iso_xi as xi_cache
from RMFsolver import phase_velocity as pv
from RMFsolver import RMFparameter as para
import xi_gt1_profiles as xi_report

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k,v in o.items()}
    if isinstance(o, (tuple,list)): return [clean(v) for v in o]
    if isinstance(o, np.ndarray): return clean(o.tolist())
    if isinstance(o, np.generic): return o.item()
    return o

out = {}
for panel in ('highT','lowT'):
    data = common.load(ISO / panel / f'isothermal-{panel}-numerical.npy')
    records = [r for r in data['records'].flat if r and r.get('accepted')]
    affinity = np.array([r['muB_0minus']-r['muB_0plus']-r['muK_0plus'] for r in records])
    bulk = np.array([r['muB_0minus']-r['muB_0plus']-r['a_0plus']*r['muK_0plus'] for r in records])
    moderate = [r for r in records if r['T']>=1 and r['a_0plus']<=0.9]
    examples = []
    for temp in (1.,10.,50.):
        eligible = [r for r in moderate if abs(np.log(r['T']/temp))<0.1]
        if eligible:
            r = max(eligible,key=lambda r:r['speed_m_s'])
            examples.append({k:r[k] for k in ('x','T','a_0plus','speed_m_s')})
    out[panel] = dict(accepted=len(records), interface_affinity_negative=int(np.sum(affinity<0)),
                      affinity_MeV_min_max=[affinity.min(),affinity.max()],
                      bulk_gibbs_closure_abs_max_MeV=max(abs(bulk)),
                      moderate_composition_fast_examples=examples)

points = xi_report.points()
example = xi_report.example(points)
out['xi_report'] = dict(count=len(points), fitted_above_one=sum(p['xi_fitted']>1 for p in points),
                       actual_above_one=sum(p['xi_actual']>1 for p in points),
                       peak_above_interface=sum(p['peak']>1.001 for p in points),
                       max_actual=max(p['xi_actual'] for p in points), example=example)

numeric = common.load(ISO/'highT/isothermal-highT-numerical.npy')
chosen = [tuple(example['index']), tuple(max(points,key=lambda p:p['xi_actual'])['index'])]
out['warm_profile_integrals'] = []
for index in chosen:
    record = numeric['records'][index]
    r = pv.solve_front_isothermal_slow(record['T'],record['x']*common.N0_MEV3,
          common.PHYSICS['B_one_forth'],return_profile=True,**common.NUMERICAL)
    if not r['success']:
        out['warm_profile_integrals'].append(dict(index=index,success=False,message=r['message']))
        continue
    mb,mk,T = np.asarray(r['muB']),np.asarray(r['muK']),record['T']
    # Derivatives of the full neutral EOS along P=constant, using P_muB=nB and P_muK=nK.
    d = 1e-3
    nB, nK = np.asarray(r['nB']),np.asarray(r['nK'])
    nb_fn, nk_fn = np.vectorize(pv.nB_QM), np.vectorize(pv.nK_QM)
    dnb_dmb = (nb_fn(mb+d,mk,common.PHYSICS['B_one_forth'],T)-nb_fn(mb-d,mk,common.PHYSICS['B_one_forth'],T))/(2*d)
    dnb_dmk = (nb_fn(mb,mk+d,common.PHYSICS['B_one_forth'],T)-nb_fn(mb,mk-d,common.PHYSICS['B_one_forth'],T))/(2*d)
    dnk_dmb = (nk_fn(mb+d,mk,common.PHYSICS['B_one_forth'],T)-nk_fn(mb-d,mk,common.PHYSICS['B_one_forth'],T))/(2*d)
    dnk_dmk = (nk_fn(mb,mk+d,common.PHYSICS['B_one_forth'],T)-nk_fn(mb,mk-d,common.PHYSICS['B_one_forth'],T))/(2*d)
    dnb_dnk = (dnb_dmk-dnb_dmb*nK/nB)/(dnk_dmk-dnk_dmb*nK/nB)
    a = np.asarray(r['a']); D = np.asarray(r['D_K']); Gamma=np.asarray(r['Gamma_K'])
    g_flux = (r['jK']-r['jB']*a)/nB
    g = g_flux*(1-a*dnb_dnk)
    I1_literal = -np.trapezoid(g,a)
    I2_literal = -np.trapezoid(D*Gamma,a)/nB[0]
    I1_saved_definition = np.trapezoid(g_flux**2/D,r['x'])
    I2_saved_definition = np.trapezoid(Gamma*g_flux,r['x'])/nB[0]
    out['warm_profile_integrals'].append(dict(index=index,success=True,T=T,speed_m_s=r['u_0minus']*common.C_M_S,
        a_0plus=r['a_0plus'],density_ratio=r['nB_inf']/r['nB_0plus'],muB_ratio=r['muB_inf']/r['muB_0plus'],
        g_0plus_over_jump_flux=g[0]/g_flux[0],literal_xi=2*I1_literal/(g[0]*a[0])-1,
        peak_g_over_G=max(g/g[0]),I2_literal=I2_literal,I2_saved_definition=I2_saved_definition,
        I2_saved_over_literal=I2_saved_definition/I2_literal,
        I1_saved_over_literal=I1_saved_definition/I1_literal,record_I2_num=record['I2_num']))

fresh = []
for closure,bag,Tplus in [('isothermal',common.PHYSICS['B_one_forth'],None),
                          ('adiabatic',common.PHYSICS['B_one_forth'],0.1)]:
    kw=dict(return_profile=False)
    if closure=='isothermal':
        r=pv.solve_front_isothermal_slow(10.,3*common.N0_MEV3,bag,initial_guess_mode='auto',**kw)
    else:
        r=pv.solve_front_adiabatic_slow(10.,3*common.N0_MEV3,bag,T_0plus=Tplus,**kw)
    row=dict(closure=closure,success=r['success'],message=r['message'])
    if r['success']:
        row.update({k:r[k] for k in ('a_0plus','T_0plus','muB_0minus','muB_0plus','muK_0plus','h_0minus','nB_0minus')})
        row['speed_m_s']=r['u_0minus']*common.C_M_S
        if closure=='isothermal':
            row['entropy_flux_jump_per_jB']=(r['muB_0minus']-r['muB_0plus']-r['muK_0plus'])/10.
        else:
            H=r['h_0minus']/r['nB_0minus']
            row['entropy_flux_jump_per_jB']=(H-r['muB_0plus']-r['muK_0plus'])/r['T_0plus']-(H-r['muB_0minus'])/10.
    fresh.append(row)
out['fresh_entropy_checks']=fresh
destination=Path(__file__).with_name('claims.json')
destination.write_text(json.dumps(clean(out),indent=2))
print(json.dumps(clean(out),indent=2))
