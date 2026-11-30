"""Fit an overlap level or redraw arbitrary xi values without running an EOS."""
import time
STARTED=time.perf_counter()
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
from xi_cache import HERE,DEFAULT_CACHE,LEVELS,load,numerical_targets

def calculate(model,xi):
    start=time.perf_counter();roots=model.contours(xi);rays={}
    for i,(ray,raw) in enumerate(zip(model.rays,model.data['rays'])):
        contours={}
        for k,level in enumerate(LEVELS):
            r=roots[i,k]
            if np.isfinite(r):
                point=dict(theta_rad=ray.theta,rho=float(r),
                    nB_0minus_over_n0=float(1+4.5*r*np.cos(ray.theta)),
                    T_0minus_MeV=0. if ray.theta==0 else float(120*r*np.sin(ray.theta)))
                contours[level]=dict(status='resolved',point=point,speed=ray.speed(r,xi))
            else:contours[level]=dict(status='not_bracketed')
        rays[ray.theta]=dict(theta_rad=ray.theta,contours=contours,boundaries=raw['boundaries'])
    return dict(complete=bool(np.all(np.isfinite(roots))),xi=float(xi),methods={'analytic':rays},
        evaluation='xi rescaling exact at saved states; PCHIP interpolation in upstream coordinates',
        levels_m_s=LEVELS,physics=dict(model.data['physics'],xi=float(xi)),
        source_cache=str(DEFAULT_CACHE),source_cache_sha256=hashlib.sha256(DEFAULT_CACHE.read_bytes()).hexdigest(),
        evaluation_seconds=time.perf_counter()-start)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--xi',type=float,nargs='+')
    group.add_argument('--anchor',type=float,nargs='+',help='Fit overlap to these numerical levels (m/s)')
    parser.add_argument('--digits',type=int,default=2,help='Round fitted xi to this many decimals')
    parser.add_argument('--output-directory',type=Path,default=HERE)
    args=parser.parse_args()
    if args.digits<0 or args.digits>8:parser.error('Use 0 to 8 decimal places')
    model=load();theta,targets=numerical_targets()
    indices=[min(range(len(model.rays)),key=lambda i:abs(model.rays[i].theta-t)) for t in theta]
    assert all(abs(model.rays[i].theta-t)<1e-12 for i,t in zip(indices,theta))
    requested=[]
    if args.xi is not None:
        requested=[(float(x),None,None) for x in args.xi]
    else:
        for anchor in args.anchor or (100.,200.):
            if anchor not in LEVELS:parser.error('Anchor must be one of '+str(LEVELS))
            fit=model.fit(anchor,targets[:,LEVELS.index(anchor)],indices=indices)
            requested.append((round(fit['xi'],args.digits),anchor,fit))
    summaries=[]
    for xi,anchor,fit in requested:
        if not -.99<=xi<=.99:parser.error('This cache workflow supports -0.99 <= xi <= 0.99')
        result=calculate(model,xi)
        radial=model.contours(xi,indices=indices)-targets
        result.update(anchor_m_s=anchor,fit=fit,
            per_level={str(int(level)):dict(mean_signed_offset=float(np.mean(radial[:,k])),
                rms_offset=float(np.sqrt(np.mean(radial[:,k]**2)))) for k,level in enumerate(LEVELS)})
        validation=HERE/'xi_cache_validation.json'
        if validation.exists():
            report=json.loads(validation.read_text())
            result['directly_validated']=bool(report['passed'] and result['source_cache_sha256']==report['cache_sha256']
                and any(abs(xi-v)<1e-14 for v in report['xis']))
        else:result['directly_validated']=False
        stem=(f'cached-anchor-{anchor:g}' if anchor is not None else
              'cached-xi-'+f'{xi:+.8g}'.replace('+','plus').replace('-','minus').replace('.','p'))
        args.output_directory.mkdir(parents=True,exist_ok=True)
        output=args.output_directory/(stem+'.npy')
        with output.with_suffix('.tmp').open('wb') as stream:np.save(stream,result,allow_pickle=True)
        output.with_suffix('.tmp').replace(output)
        summary={k:result[k] for k in ('xi','anchor_m_s','fit','complete','evaluation_seconds','directly_validated','per_level')}
        summary['output']=str(output);summaries.append(summary)
    report=dict(results=summaries,total_seconds_including_imports=time.perf_counter()-STARTED,
                eos_calls=0,cache=str(DEFAULT_CACHE),cache_bytes=DEFAULT_CACHE.stat().st_size)
    (args.output_directory/'last_cached_tuning.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return 0 if all(r['complete'] for r in summaries) else 2

if __name__=='__main__':raise SystemExit(main())
