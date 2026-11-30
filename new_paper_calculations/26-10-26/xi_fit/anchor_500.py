"""Trace xi=-0.40 analytical contours, anchoring the displayed 500 m/s curve.

Use existing xi=-0.46 crossings only to bracket fresh direct analytical calls.
Physical boundaries are xi-independent. No temperature floor or failed-state
interpolation is used. Save separately from all preceding scan artifacts.
"""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import copy
import hashlib
import json
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE.parent/'shared'))
from cold_scan import point_on_ray,ray_limit,atomic_save,interpolation_error
SOURCE=HERE.parent/'local/adiabatic-T0plus0-xi-minus0p46-second-order.npy'
OUTPUT=HERE/'adiabatic-T0plus0-xi-minus0p40-500-anchor.npy'
XI=-.40
LEVELS=(50.,100.,200.,500.,1000.,2000.,5000.)

def trace(task):
    from RMFsolver import phase_velocity as pv
    theta,source,physics=task
    def deadline(*args):
        raise TimeoutError('Ray exceeded 120 seconds')
    signal.signal(signal.SIGALRM,deadline)
    signal.setitimer(signal.ITIMER_REAL,120)
    started=time.monotonic()
    cache={}
    original_seeds=pv._PNM_BRANCH_SEEDS
    recoveries=[]
    def evaluate(rho):
        if rho not in cache:
            point=point_on_ray(theta,rho)
            def solve():
                return pv.analytic_velocity_adiabatic_slow(point['T_0minus_MeV'],
                    point['nB_0minus_over_n0']*physics['n0_MeV3'],physics['B14_MeV'],
                    T_0plus=0.,xi=XI)
            result=solve()
            if not result['success'] and 'no two physical seeds agreed' in result.get('message',''):
                pv._PNM_BRANCH_SEEDS=original_seeds+((35.,25.,-3.),(40.,30.,-3.))
                recoveries.append(point)
                result=solve()
            if not result['success']:
                raise RuntimeError((point,result['message']))
            assert result['T_0plus']==0 and np.isposinf(result['D_K_0plus'])
            assert max(result['conservation_errors'].values())<=1e-8
            assert max(abs(x) for x in result['quadratic_endpoint_residuals'].values())<=1e-10
            cache[rho]=result
        return cache[rho]
    try:
        row=copy.deepcopy(source)
        row.update(contours={},records=[],boundary_records=[],failures=[])
        ceiling=source['boundaries'].get('composition_ceiling')
        upper_limit=min(ray_limit(theta),ceiling['rho_bracket'][0] if ceiling else np.inf)
        for level in LEVELS:
            lower=float(source['contours'][level]['point']['rho'])
            assert evaluate(lower)['velocity_m_s']<level
            width=.005
            upper=min(lower+width,upper_limit)
            while evaluate(upper)['velocity_m_s']<level and upper<upper_limit:
                width*=2
                upper=min(lower+width,upper_limit)
            if evaluate(upper)['velocity_m_s']<level:
                row['contours'][level]=dict(status='outside_window')
                continue
            root=brentq(lambda rho:evaluate(rho)['velocity_m_s']-level,lower,upper,xtol=1e-11)
            result=evaluate(root)
            bracket=(root-1e-8,root+1e-8)
            assert evaluate(bracket[0])['velocity_m_s']<level<evaluate(bracket[1])['velocity_m_s']
            error=abs(result['velocity_m_s']/level-1)
            assert error<1e-6
            row['contours'][level]=dict(status='resolved',point=point_on_ray(theta,root),
                speed=result['velocity_m_s'],relative_speed_error=error,rho_bracket=bracket,
                result=result)
        row.update(direct_evaluations=len(cache),runtime_s=time.monotonic()-started,
                   upstream_seed_recoveries=recoveries)
        return theta,row
    finally:
        pv._PNM_BRANCH_SEEDS=original_seeds
        signal.setitimer(signal.ITIMER_REAL,0)

def main():
    start=time.monotonic()
    source=np.load(SOURCE,allow_pickle=True).item()
    assert source['complete']
    physics=dict(source['identity']['physics'],xi=XI)
    data=dict(identity=dict(format='xi_calibrated_contours_v1',physics=physics,
            phase_velocity_sha256=hashlib.sha256((ROOT/'RMFsolver/phase_velocity.py').read_bytes()).hexdigest(),
            source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            calibration_target_m_s=500.,reference_T_0plus_MeV=.1),
        methods={'analytic':{}},complete=False,calibration=source['calibration'],levels_m_s=LEVELS,
        boundary_provenance='Copied from xi=-0.46; thermodynamic domain is independent of xi.',
        source_manifest=str(SOURCE.relative_to(ROOT)))
    tasks=[(theta,ray,physics) for theta,ray in source['methods']['analytic'].items()]
    with ProcessPoolExecutor(4) as pool:
        futures=[pool.submit(trace,task) for task in tasks]
        for future in as_completed(futures):
            theta,row=future.result()
            data['methods']['analytic'][theta]=row
            atomic_save(OUTPUT,data)
            print(f"{len(data['methods']['analytic'])}/{len(tasks)} rays",flush=True)
    checks=[]
    rays=data['methods']['analytic']
    for old in source['angular_checks']:
        if not old['resolved']:
            continue
        a,b=old['lower'],old['upper']
        error,transition=interpolation_error(rays[a],rays[(a+b)/2],rays[b])
        assert error<=.0025 and not transition,(error,transition)
        checks.append(dict(lower=a,upper=b,error=error))
    assert checks
    data.update(complete=True,angular_checks=checks,runtime_s=time.monotonic()-start,
        coverage={'analytic':dict(rays=len(rays),failures=0,unresolved=0,unresolved_boundaries=0,
          supported_levels=[level for level in LEVELS if any(ray['contours'][level]['status']=='resolved' for ray in rays.values())],
          outside_window_levels=[level for level in LEVELS if all(ray['contours'][level]['status']=='outside_window' for ray in rays.values())])})
    atomic_save(OUTPUT,data)
    print(json.dumps(data['coverage']), 'seconds',data['runtime_s'],flush=True)

if __name__=='__main__':
    main()
