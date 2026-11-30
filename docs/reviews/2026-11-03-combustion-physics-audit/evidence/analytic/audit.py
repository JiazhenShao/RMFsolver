"""Read-only independent analytical correspondence audit; outputs stay in /private/tmp."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma, zeta
from RMFsolver import constants as const
from RMFsolver import phase_velocity as pv

ROOT = Path('/Users/janshao/NSM_related')
OUT = Path('/private/tmp/nsm-audit-2026-11-03/analytic')
N0 = .16 * const.MeV_fm**3
BAG = 189.1565957288247
C = 299792458.
ALPHA = .4
HD = gamma(8/3)*zeta(5/3)*(2*np.pi)**(2/3)/6

def weak(mu):
    return 128/(3**8*5*np.pi**3)*const.G_Fermi**2*np.sin(const.Cabibbo_angle_rad)**2*np.cos(const.Cabibbo_angle_rad)**2*mu**5

def diffusion(mu, T):
    qd=mu*np.sqrt(2*ALPHA/(3*np.pi))
    return np.pi*qd**(2/3)/(24*ALPHA**2*HD*T**(5/3))

def speed(I2, lam, a, xi):
    return C*np.sqrt(2*I2/(lam**2*(1-a)*(1+xi*a)))

def taylor(mu_up, mu_ref, T):
    return 3*np.sqrt((mu_up/mu_ref-1)*(mu_ref**2+3*np.pi**2*T**2)/(mu_ref**2+9*np.pi**2*T**2))

def quantile(values):
    values=np.asarray(values)
    return dict(zip(('min','median','p95','max'), map(float,np.nanpercentile(values,[0,50,95,100]))))

report={'constants':dict(n0=N0, h_D=HD, alpha_s=ALPHA, c=C), 'isothermal':{},'adiabatic':[]}
report['constants']['iso_unrounded_m_s']=C*np.sqrt(diffusion(1200,10)*weak(1200)/2)*ALPHA**(5/6)
report['constants']['adb_unrounded_m_s']=C*np.sqrt(2*9*np.pi**(7/3)*weak(1200)/(8*np.sqrt(2)*HD*ALPHA**(5/3)*1200)*24/7)*ALPHA**(5/6)
for panel in ('lowT','highT'):
    p=ROOT/f'new_paper_calculations/26-10-27/isothermal/{panel}/isothermal-{panel}-analytic.npy'
    d=np.load(p,allow_pickle=True).item()
    records=[r for r in d['records'].flat if r and r.get('accepted')]
    formula_errors=[]; ceiling_errors=[]; taylor_errors=[]; density_drifts=[]; mu_drifts=[]; taylor_above_one=0
    for r in records:
        a,mu,T=r['a_0plus'],r['muB_0plus'],r['T']
        I2=diffusion(mu,T)*weak(mu)*a*a*(a*a+162*np.pi**2*T*T/mu**2)/4
        formula_errors.append(speed(I2,r['lambda_n'],a,r['xi_used'])/r['speed_m_s']-1)
        ceiling_errors.append(mu+a*r['muK_0plus']-r['muB_0minus'])
        at=taylor(r['muB_0minus'],r['muB_inf'],T)
        taylor_errors.append(at/a-1)
        taylor_above_one+=int(at>=1)
        density_drifts.append(r['nB_inf']/r['nB_0plus']-1)
        mu_drifts.append(r['muB_inf']/mu-1)
    numerical=np.load(p.with_name(f'isothermal-{panel}-numerical.npy'),allow_pickle=True).item()
    sampled=[]
    for target in (.15,.5,.9):
        r=min(records,key=lambda rr:abs(rr['a_0plus']-target))
        direct=pv.analytic_velocity_isothermal_slow(r['T'],r['x']*N0,BAG,xi=0)
        item={k:r[k] for k in ('x','T','a_0plus','muB_0minus','muB_0plus','muB_inf','nB_0plus','nB_inf','I2','lambda_n')}
        item.update(cached_xi0=speed(r['I2'],r['lambda_n'],r['a_0plus'],0), direct_xi0=direct['velocity_m_s'],direct_success=direct['success'],direct_message=direct['message'], taylor_a_inf=taylor(r['muB_0minus'],r['muB_inf'],r['T']), taylor_a_0plus=taylor(r['muB_0minus'],r['muB_0plus'],r['T']))
        sampled.append(item)
    a=np.array([[r['a_0plus'] if r and r.get('accepted') else np.nan for r in row] for row in d['records']])
    xi0=d['speed_m_s']*np.sqrt(1-.85*a)
    ratio=xi0/numerical['speed_m_s'];valid=np.isfinite(ratio)&(numerical['speed_m_s']>0)
    report['isothermal'][panel]=dict(accepted=len(records),formula_max_rel_error=float(np.max(np.abs(formula_errors))),exact_ceiling_max_MeV_residual=float(np.max(np.abs(ceiling_errors))),taylor_error=quantile(taylor_errors),taylor_above_one=taylor_above_one,density_drift=quantile(density_drifts),mu_drift=quantile(mu_drifts),xi0_over_numerical=quantile(ratio[valid]),matched_points=int(valid.sum()),samples=sampled)
    print(panel,report['isothermal'][panel],flush=True)

cache=np.load(ROOT/'new_paper_calculations/26-10-26/xi_fit/reusable_xi_cache.npy',allow_pickle=True).item()
cache_factor_errors=[]
for ray in cache['rays']:
    mask=np.asarray(ray['valid'])
    direct_log=np.log(C*np.sqrt(2*np.asarray(ray['I2'])[mask])/np.asarray(ray['lambda_n'])[mask])
    cache_factor_errors.extend(np.asarray(ray['log_transport_factor'])[mask]-direct_log)
report['adiabatic_cache_log_factor_max_abs_error']=float(np.max(np.abs(cache_factor_errors)))
for index, target in ((0,.15),(30,.5),(60,.9)):
    ray=cache['rays'][index]
    valid_indices=np.flatnonzero(ray['valid'])
    j=min(valid_indices,key=lambda j:abs(ray['a'][j]-target))
    rho,theta=ray['rho'][j],ray['theta']
    x,T=1+4.5*rho*np.cos(theta),120*rho*np.sin(theta)
    direct=pv.analytic_velocity_adiabatic_slow(T,x*N0,BAG,T_0plus=0,xi=0)
    semi=pv.semi_analytic_velocity_adiabatic_slow(T,x*N0,BAG,T_0plus=0,xi=0)
    mu,A,Tinf=direct['muB_inf'],direct['A_adb'],direct['T_inf']
    integral=3*A*A*diffusion(mu,Tinf)*weak(mu)*quad(lambda t:A*A*(1-t**6)+81*np.pi**2*Tinf*Tinf/mu**2*t**6,0,1,epsabs=1e-14,epsrel=1e-13)[0]
    cached=np.exp(ray['log_transport_factor'][j])/np.sqrt(1-ray['a'][j])
    item=dict(x=x,T=T,a_0plus=A,full_analytic_xi0=direct['velocity_m_s'],cached_xi0=cached,cache_relative_error=cached/direct['velocity_m_s']-1,independent_integral_relative_error=integral/direct['I2']-1,second_order_density_relative_difference=direct['nB_inf_second_order_relative_difference'],semi_success=semi['success'],semi_message=semi['message'],semi_xi0=semi['velocity_m_s'],semi_a_0plus=semi.get('a_0plus'),analytic_over_semi=direct['velocity_m_s']/semi['velocity_m_s'],quadratic_endpoint_residuals=direct['quadratic_endpoint_residuals'])
    H=direct['h_0minus']/direct['nB_0minus']
    pressure_factor=108*np.pi**2*(direct['P_0minus']+BAG**4)
    roots=np.roots([1,0,0,-2*pressure_factor/H**4,pressure_factor/H**4])
    physical_roots=[float(root.real*H) for root in roots if abs(root.imag)<1e-12 and 0<root.real*H<pressure_factor**.25]
    unexpanded_mu=max(physical_roots)
    item['unexpanded_quadratic_ratio_ceiling']=1.5*np.sqrt(pressure_factor-unexpanded_mu**4)/unexpanded_mu**2
    report['adiabatic'].append(item);print('adiabatic',item,flush=True)
OUT.joinpath('results.json').write_text(json.dumps(report,indent=2,allow_nan=True)+'\n')
