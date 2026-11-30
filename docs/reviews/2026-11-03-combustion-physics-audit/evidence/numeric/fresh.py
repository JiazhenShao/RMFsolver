import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[name]='1'
import json, signal, time, warnings, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import numpy as np
ROOT=Path('/Users/janshao/NSM_related')
BASE=ROOT/'new_paper_calculations/26-10-27/isothermal'
OUT=Path('/private/tmp/nsm-audit-2026-11-03/numeric')
sys.path.insert(0,str(BASE))
from RMFsolver import phase_velocity as pv, constants as const
import _iso_evaluate as evaluate
import _iso_common as common
from scipy.special import gamma,zeta

def rate(muB,muK,T):
    pref=16/(5*np.pi**5)*const.G_Fermi**2*np.sin(const.Cabibbo_angle_rad)**2*np.cos(const.Cabibbo_angle_rad)**2
    return pref*(muB/3)**5*muK*(muK**2+4*np.pi**2*T**2)

def diffusion(muB,T):
    alpha=.4
    qD=np.sqrt(6*alpha/np.pi)*(muB/3)
    h=gamma(8/3)*zeta(5/3)*(2*np.pi)**(2/3)/6
    return 1/(24*alpha**2/np.pi*(h*T**(5/3)/qD**(2/3)+np.pi**3*T**2/(12*qD)))

def timeout(*unused):raise TimeoutError('audit 120s deadline')

def work(task):
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,120)
    started=time.monotonic();row=dict(task)
    options=dict(common.NUMERICAL,return_profile=True,**task.get('options',{}))
    try:
        with warnings.catch_warnings(record=True) as caught:
            result=pv.solve_front_isothermal_slow(task['T'],task['density']*common.N0_MEV3,common.PHYSICS['B_one_forth'],**options)
        row['warnings']=sorted({str(w.message) for w in caught})
        row['acceptance_rejection']=evaluate.numerical_acceptance(result,options['tol_bvp'])
        for key in ('success','status','message','solution_method','initial_guess_used','bvp_nodes','bvp_max_rms_residual','shooting_flux_change','shooting_mismatch','closure_error_max','conservation_errors','boundary_residuals','constitutive_residual_norm','reaction_residual_norm','diffusion_integral_residual_norm','rate_approximation','alpha_s','a_0plus','path_nodes','compact_scale'):
            value=result.get(key);row[key]=value.tolist() if isinstance(value,np.ndarray) else value
        row['speed_m_s']=result.get('u_0minus',np.nan)*const.c_SI
        if task.get('saved_speed'):row['saved_relative_difference']=row['speed_m_s']/task['saved_speed']-1
        if result.get('success'):
            selected=np.unique(np.linspace(0,len(result['x'])-1,75,dtype=int))
            direct=[pv._slow_quark_state(result['muB'][k],result['muK'][k],task['T'],common.PHYSICS['B_one_forth'],0) for k in selected]
            checks={key:float(np.max(np.abs(np.array([v[key] for v in direct])-result[key][selected]))/max(np.max(np.abs(result[key][selected])),1e-300)) for key in ('nB','nK','P','a')}
            checks['pressure_conservation']=float(max(abs(v['P']/result['P_0minus']-1) for v in direct))
            for key,values in [('Gamma_K',rate(result['muB'],result['muK'],task['T'])),('D_K',diffusion(result['muB'],task['T']))]:
                nonzero=np.abs(result[key])>0
                checks[key+'_relative']=float(np.max(np.abs(values[nonzero]/result[key][nonzero]-1)))
                checks[key+'_zero_consistency']=bool(np.all(values[~nonzero]==0))
            checks['constitutive_direct']=float(np.max(abs(result['D_K']*result['dnK_dx']-result['jB']*result['a']+result['jK']))/np.max(abs(result['jK'])))
            row['direct_checks']=checks
            row['tail_m']=result['compact_scale']*const.MeV_m
            xhalf=float(np.interp(result['a_0plus']/2,result['a'][::-1],result['x'][::-1]))
            row['composition_half_width_m']=xhalf*const.MeV_m
            h=1e-3
            nKderiv=(pv.nK_QM(result['muB_inf'],h,common.PHYSICS['B_one_forth'],task['T'])-pv.nK_QM(result['muB_inf'],-h,common.PHYSICS['B_one_forth'],task['T']))/(2*h)
            rate_slope=rate(result['muB_inf'],1e-6,task['T'])/1e-6/nKderiv
            Dinf=float(diffusion(result['muB_inf'],task['T']))
            row['advection_over_diffusive_tail']=result['u_inf']/np.sqrt(Dinf*rate_slope)
            row['diffusive_only_tail_m']=np.sqrt(Dinf/rate_slope)*const.MeV_m
            row['full_profile_core_nodes']=int(np.sum(result['a']>.01*result['a_0plus']))
            if task.get('panel'):
                ij=task['index'];saved=np.load(BASE/task['panel']/f"isothermal-{task['panel']}-numerical-profiles"/f'{ij[0]}_{ij[1]}.npz')
                row['saved_first_interval_m']=float(saved['x'][1]*const.MeV_m)
                row['saved_a1_fraction']=float(saved['a'][1]/saved['a'][0])
                row['saved_core_nodes']=int(np.sum(saved['a']>.01*saved['a'][0]))
            np.savez_compressed(OUT/(task['id']+'-profile.npz'),**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    except Exception as exc:row.update(exception=repr(exc),success=False)
    finally:signal.setitimer(signal.ITIMER_REAL,0)
    row['seconds']=time.monotonic()-started
    return row

def tasks():
    runs=[]
    selected={'highT':[(13,5),(19,19),(66,27)],'lowT':[(0,8),(0,14),(0,26),(1,20),(5,26),(26,24),(39,23)]}
    for panel,indices in selected.items():
        p=np.load(BASE/panel/f'isothermal-{panel}-numerical.npy',allow_pickle=True).item()
        for ij in indices:
            r=p['records'][ij]
            options={k:r[k+'_used'] for k in ('n_mesh','path_rtol')}
            options.update(r.get('repair_variant',{}))
            runs.append(dict(id=f'{panel}-{ij[0]}-{ij[1]}',panel=panel,index=ij,T=r['T'],density=r['x'],saved_speed=r['speed_m_s'],options=options))
    runs.append(dict(id='note-cold-3p5',T=.01,density=3.5))
    for key in ('highT-19-19','lowT-0-26','lowT-5-26'):
        original=next(t for t in runs if t['id']==key)
        runs.append(dict(original,id=key+'-tight',options=dict(n_mesh=600,path_rtol=1e-8,tol_bvp=2e-5,tail_eps=1e-9)))
    return runs

if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(work,t) for t in tasks()]):
            row=future.result();rows.append(row)
            (OUT/'fresh.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps({k:row.get(k) for k in ('id','success','solution_method','speed_m_s','saved_relative_difference','acceptance_rejection','exception','seconds')}),flush=True)
