"""One-time coverage extension and direct checks; all evaluations are persisted."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
from pathlib import Path
import hashlib
import json
import signal
import sys
import time
import numpy as np
from xi_cache import HERE,ROOT,LEVELS,load,current_source_hashes
from build_xi_cache import main as rebuild,atomic_save,REFINEMENTS

def direct(task):
    from RMFsolver import phase_velocity as pv
    theta,rho,physics=task
    def deadline(*args):raise TimeoutError('EOS evaluation exceeded 120 seconds')
    signal.signal(signal.SIGALRM,deadline);signal.setitimer(signal.ITIMER_REAL,120)
    point=dict(theta_rad=float(theta),rho=float(rho),nB_0minus_over_n0=float(1+4.5*rho*np.cos(theta)),
               T_0minus_MeV=0. if theta==0 else float(120*rho*np.sin(theta)))
    original=pv._PNM_BRANCH_SEEDS
    try:
        def solve():return pv.analytic_velocity_adiabatic_slow(point['T_0minus_MeV'],
            point['nB_0minus_over_n0']*physics['n0_MeV3'],physics['B14_MeV'],T_0plus=0.,xi=0.)
        q=solve();recovered=False
        if not q['success'] and 'no two physical seeds agreed' in q.get('message',''):
            pv._PNM_BRANCH_SEEDS=original+((35.,25.,-3.),(40.,30.,-3.));q=solve();recovered=True
        if not q['success']:raise RuntimeError((point,q['message']))
        return dict(point=point,result=q,physics=physics,seed_recovery=recovered,
                    source_hashes=current_source_hashes())
    finally:
        pv._PNM_BRANCH_SEEDS=original;signal.setitimer(signal.ITIMER_REAL,0)

def calculate(tasks):
    REFINEMENTS.mkdir(exist_ok=True)
    rows=[];missing=[]
    hashes=current_source_hashes()
    for task in tasks:
        theta,rho,physics=task
        key=hashlib.sha256(f"{theta:.15g}:{rho:.15g}".encode()).hexdigest()[:24]
        path=REFINEMENTS/(key+'.npy')
        if path.exists():
            saved=np.load(path,allow_pickle=True).item()
            assert saved['source_hashes']==hashes and saved['physics']==physics
            rows.append(saved)
        else:missing.append(task)
    print(f'{len(rows)} saved direct checks reused; {len(missing)} new EOS calls',flush=True)
    with ProcessPoolExecutor(4) as pool:
        futures=[pool.submit(direct,t) for t in missing]
        for i,future in enumerate(as_completed(futures)):
            row=future.result();p=row['point']
            key=hashlib.sha256(f"{p['theta_rad']:.15g}:{p['rho']:.15g}".encode()).hexdigest()[:24]
            atomic_save(REFINEMENTS/(key+'.npy'),row);rows.append(row)
            if (i+1)%100==0:print(f'{i+1}/{len(tasks)} direct cache checks',flush=True)
    return rows

def main(xis=(.07,.74)):
    started=time.monotonic();history=[]
    m=load();physics=m.data['physics']
    # Extra upper-domain points guarantee brackets over the physical xi range.
    jobs=[]
    for ray,raw in zip(m.rays,m.data['rays']):
        if not np.all(np.isfinite([ray.crossing(5000.,x) for x in (-.99,.99)])):
            theta=ray.theta
            bound=raw['boundaries'].get('composition_ceiling')
            limit=min(1/max(np.cos(theta),1e-16),115/(120*max(np.sin(theta),1e-16)))
            if bound:limit=min(limit,bound['rho_bracket'][0])
            jobs.append((theta,float(limit),physics))
    if jobs:
        print('Extending',len(jobs),'upper-domain brackets',flush=True)
        calculate(jobs);rebuild()
    for iteration in range(5):
        m=load();jobs=[];predictions={}
        for xi in xis:
            roots=m.contours(xi)
            assert np.all(np.isfinite(roots))
            for i,ray in enumerate(m.rays):
                for k,level in enumerate(LEVELS):
                    rho=float(roots[i,k]);key=(round(ray.theta,13),round(rho,12))
                    predictions.setdefault(key,[]).append((xi,level))
                    jobs.append((ray.theta,rho,physics))
        rows=calculate(jobs);errors=[]
        for row in rows:
            p,q=row['point'],row['result']
            for xi,level in predictions[(round(p['theta_rad'],13),round(p['rho'],12))]:
                actual=q['velocity_m_s']/np.sqrt(1+xi*q['a_0plus'])
                errors.append(abs(actual/level-1))
        result=dict(iteration=iteration,direct_checks=len(errors),max_relative_speed_error=float(max(errors)),
                    p95_relative_speed_error=float(np.percentile(errors,95)))
        history.append(result);print(result,flush=True)
        if max(errors)<1e-3:
            # Preserve exactly the model just independently checked. New states
            # are durable refinements for the next explicit rebuild.
            break
        rebuild()
    else:raise RuntimeError('Cache did not reach 1e-3 direct root accuracy')
    report=dict(passed=True,xis=list(xis),history=history,seconds=time.monotonic()-started,
        cache_sha256=hashlib.sha256((HERE/'reusable_xi_cache.npy').read_bytes()).hexdigest(),
        direct_refinements=len(list(REFINEMENTS.glob('*.npy'))),
        scope='Direct checks certify the listed xi roots; other xi values are cached interpolation estimates.')
    (HERE/'xi_cache_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xi',type=float,nargs='+',default=[.07,.74])
    args=parser.parse_args()
    if any(not -.99<=x<=.99 for x in args.xi):parser.error('Use -0.99 <= xi <= 0.99')
    main(tuple(args.xi))
