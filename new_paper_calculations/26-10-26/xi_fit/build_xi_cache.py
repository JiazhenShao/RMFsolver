"""Build a xi-independent cache from validated saved analytical evaluations."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from xi_cache import HERE,ROOT,DEFAULT_CACHE,physical_identity,current_source_hashes

REFINEMENTS=HERE/'cache_refinements'

def atomic_save(path,payload):
    temporary=Path(path).with_suffix('.tmp')
    with temporary.open('wb') as stream:np.save(stream,payload,allow_pickle=True)
    temporary.replace(path)

def main():
    started=time.monotonic()
    source_hashes=current_source_hashes()
    paths=[HERE.parent/'local'/('adiabatic-T0plus0-xi-minus'+tag+'-second-order.npy') for tag in ('0p85','0p46')]
    inputs={};samples={};domains={};physics=None;source_counts={}
    def add(point,result,provenance,status='accepted'):
        theta=float(point['theta_rad']);rho=float(point['rho'])
        key=(round(theta,13),round(rho,11))
        if status=='accepted':
            assert result['success'] and result['eos_approximation']=='quadratic_pressure_second_order_density'
            assert result['T_0plus']==0 and np.isposinf(result['D_K_0plus']) and result['invD_K_0plus']==0
            assert max(result['conservation_errors'].values())<=1e-8
            assert max(abs(v) for v in result['quadratic_endpoint_residuals'].values())<=1e-10
            a=result['a_0plus'];S=result['velocity_m_s']*np.sqrt(1+result['xi']*a)
            independent=np.sqrt(2*result['I2']/(result['lambda_n']**2*(1-a)))*299792458.
            assert np.isclose(S,independent,rtol=1e-12)
            row=dict(theta=theta,rho=rho,a=a,log_speed_factor=float(np.log(S)),
                log_transport_factor=float(np.log(np.sqrt(2*result['I2'])/result['lambda_n']*299792458.)),valid=True,
                I2=result['I2'],lambda_n=result['lambda_n'],T_inf=result['T_inf'],provenance=provenance)
        else:
            row=dict(theta=theta,rho=rho,a=np.nan,log_speed_factor=np.nan,log_transport_factor=np.nan,valid=False,
                I2=np.nan,lambda_n=np.nan,T_inf=np.nan,provenance=provenance)
        if key not in samples or row['valid']:
            if key in samples and samples[key]['valid'] and row['valid']:
                assert abs(row['a']-samples[key]['a'])<1e-7
                assert abs(row['log_speed_factor']-samples[key]['log_speed_factor'])<1e-6
            samples[key]=row
        source_counts[status]=source_counts.get(status,0)+1
    for path in paths:
        d=np.load(path,allow_pickle=True).item();assert d['complete']
        assert all(d['identity']['code_sha256'][name]==digest for name,digest in source_hashes.items())
        settings=physical_identity(d['identity']['physics'])
        if physics is None:physics=settings
        assert settings==physics
        inputs[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        for theta,ray in d['methods']['analytic'].items():domains[round(theta,13)]=ray['boundaries']
        for file in path.with_name(d['record_directory']).glob('analytic-*.npy'):
            row=np.load(file,allow_pickle=True).item()
            assert row['identity']==d['identity']
            add(row['point'],row.get('result',{}),str(file.relative_to(ROOT)),row['status'])
    path=HERE/'adiabatic-T0plus0-xi-minus0p40-500-anchor.npy'
    d=np.load(path,allow_pickle=True).item()
    assert d['complete'] and d['identity']['phase_velocity_sha256']==source_hashes['RMFsolver/phase_velocity.py']
    inputs[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for ray in d['methods']['analytic'].values():
        for c in ray['contours'].values():
            if c['status']=='resolved':add(c['point'],c['result'],str(path.relative_to(ROOT)))
    if REFINEMENTS.exists():
        for file in REFINEMENTS.glob('*.npy'):
            row=np.load(file,allow_pickle=True).item()
            assert row['source_hashes']==source_hashes and row['physics']==physics
            add(row['point'],row['result'],str(file.relative_to(ROOT)))
    rays=[]
    for theta in sorted({key[0] for key in samples}):
        rows=sorted((v for (t,r),v in samples.items() if t==theta),key=lambda r:r['rho'])
        ray={name:np.array([r[name] for r in rows]) for name in ('rho','a','log_speed_factor','log_transport_factor','valid','I2','lambda_n','T_inf')}
        ray.update(theta=rows[0]['theta'],boundaries=domains[theta],provenance=[r['provenance'] for r in rows])
        rays.append(ray)
    payload=dict(format='adiabatic_xi_cache_v1',physics=physics,source_hashes=source_hashes,
        source_manifests=inputs,rays=rays,source_counts=source_counts,
        boundary_note='Excluded/failed speed samples split interpolants; no extrapolation.',
        rescaling='u_m_s(xi)=exp(log_transport_factor)/sqrt((1-a_0plus)*(1+xi*a_0plus))',
        build_seconds=time.monotonic()-started)
    atomic_save(DEFAULT_CACHE,payload)
    print(json.dumps(dict(cache=str(DEFAULT_CACHE.relative_to(ROOT)),rays=len(rays),
        unique_samples=len(samples),valid_samples=sum(r['valid'] for r in samples.values()),
        source_counts=source_counts,build_seconds=payload['build_seconds']),indent=2))

if __name__=='__main__':main()
