"""Fast xi tuning: this module never imports an EOS or front solver.

At every saved state u_m_s(xi) = exp(log_transport_factor)/sqrt((1-a)*(1+xi*a)).
Only interpolation in upstream coordinates is approximate; xi rescaling is
exact. Failed/excluded samples split interpolation segments.
"""
from pathlib import Path
import hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq,minimize_scalar

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DEFAULT_CACHE=HERE/'reusable_xi_cache.npy'
LEVELS=(50.,100.,200.,500.,1000.,2000.,5000.)

def physical_identity(settings):
    return {k:v for k,v in settings.items() if k!='xi'}

def current_source_hashes():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'RMFsolver').glob('*.py'))}

class Ray:
    def __init__(self,data):
        self.theta=float(data['theta'])
        r=np.asarray(data['rho'],float);a=np.asarray(data['a'],float)
        transport='log_transport_factor' in data
        log=np.asarray(data['log_transport_factor' if transport else 'log_speed_factor'],float)
        valid=np.asarray(data['valid'],bool)
        assert np.all(np.diff(r)>0)
        self.segments=[]
        indices=np.flatnonzero(valid&np.isfinite(a)&np.isfinite(log))
        for group in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1):
            if len(group)<2:continue
            x=r[group]
            self.segments.append((x,PchipInterpolator(x,a[group],extrapolate=False),
                                  PchipInterpolator(x,log[group],extrapolate=False),transport))

    def speed(self,rho,xi):
        if not np.isfinite(xi):raise ValueError('xi must be finite')
        for x,a,log,transport in self.segments:
            if x[0]<=rho<=x[-1]:
                fraction=float(a(rho))
                denominator=(1+xi*fraction)*((1-fraction) if transport else 1.)
                if denominator<=0:raise ValueError('Nonpositive speed denominator')
                return float(np.exp(log(rho))/np.sqrt(denominator))
        return np.nan

    def crossing(self,level,xi):
        if not np.isfinite(level) or level<=0:raise ValueError('Positive level required')
        roots=[]
        for x,a,log,transport in self.segments:
            fraction=a(x)
            denominator=(1+xi*fraction)*((1-fraction) if transport else 1.)
            if np.any(denominator<=0):raise ValueError('Nonpositive speed denominator')
            u=np.exp(log(x))/np.sqrt(denominator)
            for i in np.flatnonzero((u[:-1]<=level)&(u[1:]>=level)):
                roots.append(brentq(lambda r:self.speed(r,xi)-level,x[i],x[i+1],xtol=1e-12))
        if not roots:return np.nan
        if max(roots)-min(roots)>1e-8:raise ValueError('Multiple contour crossings')
        return float(roots[0])

class Model:
    def __init__(self,data):
        self.data=data
        self.rays=[Ray(r) for r in data['rays']]

    def contours(self,xi,levels=LEVELS,indices=None):
        if indices is None:indices=range(len(self.rays))
        return np.array([[self.rays[i].crossing(level,xi) for level in levels] for i in indices])

    def fit(self,level,targets,bounds=(-.99,.99),indices=None):
        targets=np.asarray(targets,float)
        def cost(xi):
            roots=self.contours(xi,[level],indices)[:,0]
            if roots.shape!=targets.shape or not np.all(np.isfinite(roots)):
                raise ValueError('Cache does not bracket the target on every requested ray')
            return float(np.mean((roots-targets)**2))
        result=minimize_scalar(cost,bounds=bounds,method='bounded',options={'xatol':1e-8})
        return dict(xi=float(result.x),rms=float(np.sqrt(result.fun)),success=bool(result.success),
                    near_bound=bool(min(abs(result.x-bounds[0]),abs(result.x-bounds[1]))<1e-5))

def load(path=DEFAULT_CACHE,*,source_hashes=None,physics=None):
    data=np.load(path,allow_pickle=True).item()
    if data.get('format')!='adiabatic_xi_cache_v1':raise ValueError('Unsupported cache format')
    if source_hashes is None:source_hashes=current_source_hashes()
    if data['source_hashes']!=source_hashes:raise ValueError('EOS/solver source changed; rebuild the cache')
    if physics is not None and physical_identity(physics)!=data['physics']:
        raise ValueError('Physical settings changed; use a compatible cache')
    return Model(data)

def numerical_targets():
    """Exactly the piecewise-linear speeds used by the notebook contours."""
    path=ROOT/'new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy'
    d=np.load(path,allow_pickle=True).item()
    ext=np.load(HERE.parent/'nonrel-contour-extension.npy',allow_pickle=True).item()
    n,T,u=[np.asarray(d[k])[...,0] for k in ('nB_0minus_over_n0_grid','T_0minus_MeV_grid','numerical_outward_u_0minus_m_s_grid')]
    theta=np.asarray(d['contour_theta_axis_rad'],float)
    targets=[]
    for i,angle in enumerate(theta):
        row=ext['rays'][i];p=row['inner']
        rr=np.r_[np.hypot((p['nB_0minus_over_n0']-1)/4.5,p['T_0minus_MeV']/120),np.hypot((n[i]-1)/4.5,T[i]/120)]
        uu=np.r_[p['speed'],u[i]]
        values=[]
        for level in LEVELS:
            if level==5000:
                points=[row[k] for k in ('lower','upper')]
                r=[np.hypot((p['nB_0minus_over_n0']-1)/4.5,p['T_0minus_MeV']/120) for p in points]
                v=[p['speed'] for p in points]
            else:r,v=rr,uu
            if not v[0]<level<v[-1]:raise ValueError('Numerical level is not bracketed')
            values.append(float(np.interp(level,v,r)))
        targets.append(values)
    return theta,np.array(targets)
