"""Independent, bounded review of the implemented cold isothermal solver.

Run from the repository root with the isolated SciPy runtime on PYTHONPATH.
Only this directory's audit artifacts are written; solver sources and original
diagnosis artifacts are read-only. Dense-rate experiments patch a copied path
in process memory and are deliberately not production solver changes.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
import multiprocessing
from pathlib import Path
import signal
import time
import traceback
import warnings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


class Deadline(BaseException):
    pass


def alarm(*unused):
    raise Deadline('120-second audit evaluation limit')


def evaluate(task):
    import numpy as np
    from scipy.interpolate import CubicSpline
    from unittest.mock import patch
    from RMFsolver import phase_velocity as pv, constants
    start = time.perf_counter()
    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, 120)
    options = dict(initial_guess_mode='auto', return_profile=True, interface_closure='gibbs',
                   return_continuation=True, **task.get('options', {}))
    temperature, density = task['T'], task['density']
    bag, n0 = 189.1565957288247, .16 * constants.MeV_fm**3
    row = dict(task)
    try:
        with warnings.catch_warnings(record=True) as caught:
            if task.get('continuation_from'):
                source = task['continuation_from']
                prior = pv.solve_front_isothermal_slow(source[0], source[1]*n0, bag,
                    initial_guess_mode='auto', return_continuation=True, interface_closure="gibbs")
                if not prior['success']:
                    raise RuntimeError('Audit continuation source failed: '+prior['message'])
                options['continuation_guess'] = prior['continuation_state']
                row['source_nodes'] = len(prior['continuation_state']['s'])
            if task.get('dense_rate'):
                upstream = pv._isothermal_upstream_nuclear_state(temperature, density*n0,
                    pv.para.paraQMCRMF3, 'PNM')
                ceiling = pv._solve_a_0plus_max(upstream['muB_0minus'], upstream['P_0minus'],
                    temperature, bag)
                path = copy.deepcopy(pv._slow_front_path('isothermal', upstream['P_0minus'],
                    upstream['h_0minus']/(density*n0), temperature, bag, 0.,
                    ceiling['a_0plus_max'], None, options.get('path_rtol', 1e-6)))
                coordinate = np.unique(np.r_[0., np.geomspace(1e-8, .02, 97),
                                              np.linspace(.02, 1., 513)])
                values = [path.isobar(w*path.interface['muK'], temperature) for w in coordinate]
                rates = np.array([pv._exact_kaon_transport_rate(s['muB'], s['muK'], temperature)
                                  ['Gamma_K'] for s in values])
                z = (path.primitive(coordinate)-path.primitive(0))/path.r_scale
                dense = CubicSpline(z, rates,
                    bc_type=((1, path.equilibrium_rate_slope()*path.r_scale), 'not-a-knot'))
                row['rate_nodes'] = len(z)
                at = np.geomspace(1e-7, .001, 30)
                original = []
                replacement = []
                for w in at:
                    state = path.isobar(w*path.interface['muK'], temperature)
                    rate = pv._exact_kaon_transport_rate(state['muB'], state['muK'], temperature)['Gamma_K']
                    location = (path.primitive(w)-path.primitive(0))/path.r_scale
                    original.append(abs(float(path.rate(location))/rate-1))
                    replacement.append(abs(float(dense(location))/rate-1))
                row['small_imbalance_rate_error_original'] = max(original)
                row['small_imbalance_rate_error_dense'] = max(replacement)
                path.rate = dense
                path.drate_dr = path.equilibrium_rate_slope()
                with patch.object(pv, '_slow_front_path', return_value=path):
                    result = pv.solve_front_isothermal_slow(temperature, density*n0, bag, **options)
            elif task.get('forced_fallback'):
                with patch.object(pv, 'solve_bvp', side_effect=ValueError('audit forced collocation failure')):
                    result = pv.solve_front_isothermal_slow(temperature, density*n0, bag, **options)
            else:
                result = pv.solve_front_isothermal_slow(temperature, density*n0, bag, **options)
        row['warnings'] = sorted({str(w.message) for w in caught})
        row['solver_success'] = bool(result['success'])
        for key in ('success','status','message','solution_method','initial_guess_used',
                    'tail_rate_slope','shooting_flux_change','shooting_mismatch',
                    'bvp_nodes','bvp_max_rms_residual','closure_error_max',
                    'constitutive_residual_norm','reaction_residual_norm',
                    'diffusion_integral_residual_norm','a_monotone_nonincreasing',
                    'conservation_errors','path_nodes','a_0plus'):
            row[key] = result.get(key)
        row['speed_m_s'] = result.get('u_0minus',np.nan)*constants.c_SI
        if result['success']:
            row['max_boundary_residual'] = float(max(abs(result['boundary_residuals'])))
            assert max(result['conservation_errors'].values()) <= 1e-8
            assert result['closure_error_max'] <= 1e-8
            assert row['max_boundary_residual'] <= 1e-7
            for key in ('constitutive_residual_norm','reaction_residual_norm','diffusion_integral_residual_norm'):
                assert np.isfinite(result[key]) and result[key] <= max(5*result['tol_bvp'],1e-7)
            assert result['hydrodynamic_model']=='nonrelativistic_isobaric'
            assert result['rate_approximation']=='madsen_muB_over_3' and result['alpha_s']==.4
            assert result['tail_rate_slope']=='direct'
            if result['solution_method']=='collocation':
                assert result['bvp_status']==0 and result['bvp_max_rms_residual']<=result['tol_bvp']
            else:
                assert result['solution_method']=='shooting' and np.isnan(result['bvp_max_rms_residual'])
                assert result['shooting_flux_change']<=1e-6 and abs(result['shooting_mismatch'])<=1e-8
            selected=np.unique(np.linspace(0,len(result['T'])-1,19,dtype=int))
            for i in selected:
                rate=pv._exact_kaon_transport_rate(result['muB'][i],result['muK'][i],temperature)['Gamma_K']
                invD=pv._microphysics_from_quark_state_energy(result['muB'][i],temperature)['invD']
                assert np.isclose(rate,result['Gamma_K'][i],rtol=1e-12,atol=0)
                assert np.isclose(invD,result['invD_K'][i],rtol=1e-12,atol=0)
            row['direct_profile_checks_passed']=True
    except Deadline as exc:
        row.update(success=False,status='audit_timeout',message=str(exc))
    except Exception as exc:
        row.update(success=False,status='audit_exception',message=repr(exc),traceback=traceback.format_exc())
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    row['seconds']=time.perf_counter()-start
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('map','checks'),required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.group=='map':
        before=json.loads((HERE.parent/'failure_map.json').read_text())
        tasks=[dict(id=f'map-{i}',T=r['T'],density=r['nB'],prior_success=r['ok'],prior_speed=r['u'])
               for i,r in enumerate(before)]
    else:
        tasks=[dict(id=f'coverage-{i}',T=T,density=d) for i,(T,d) in enumerate(
            ((.01,3.001),(.01,5.),(.01,5.1),(.01,5.2),(50.,2.8)))]
        for T,d in ((.01,3.05),(.01,3.5),(.01,4.8),(.03,4.8),(.1,4.8)):
            stem=f'{T:g}-{d:g}'
            tasks += [dict(id=stem+'-dense-rate',T=T,density=d,dense_rate=True),
                      dict(id=stem+'-forced',T=T,density=d,forced_fallback=True)]
        for name,change in (('mesh',dict(n_mesh=600)),('tolerance',dict(tol_bvp=1e-5)),
                            ('tail',dict(tail_eps=1e-9)),('table',dict(path_rtol=1e-8)),
                            ('compact',dict(kappa_factor=2.))):
            tasks.append(dict(id='refine-'+name,T=.01,density=4.8,options=change))
        tasks += [dict(id='continue-same',T=.01,density=3.5,continuation_from=(.01,3.5)),
                  dict(id='continue-near',T=.01,density=3.505,continuation_from=(.01,3.5)),
                  dict(id='near-fresh',T=.01,density=3.505),
                  dict(id='nan-rms-mesh',T=.1,density=4.8,options=dict(n_mesh=600)),
                  dict(id='nan-rms-node-budget',T=.1,density=4.8,options=dict(max_nodes=10000))]
    report=dict(group=args.group,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT/'RMFsolver').glob('*.py'))},rows=[])
    path=HERE/(args.group+'.json');start=time.perf_counter()
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(evaluate,task) for task in tasks]
        for future in as_completed(futures):
            row=future.result();report['rows'].append(row)
            report['seconds']=time.perf_counter()-start
            temporary=path.with_suffix('.tmp')
            temporary.write_text(json.dumps(report,indent=2,default=float)+'\n');temporary.replace(path)
            print(json.dumps({k:row.get(k) for k in ('id','T','density','success','status','solution_method','speed_m_s','seconds')}),flush=True)
    print(f"Accepted {sum(r['success'] for r in report['rows'])}/{len(tasks)}; {report['seconds']:.1f} seconds",flush=True)


if __name__=='__main__':
    main()
