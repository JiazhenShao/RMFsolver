import hashlib,json,subprocess,time,sys,ast
from pathlib import Path
import numpy as np
from fresh import ROOT,OUT,pv,rate,diffusion

BASE=ROOT/'new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy'
EXT=ROOT/'new_paper_calculations/26-10-26/nonrel-contour-extension.npy'
b=np.load(BASE,allow_pickle=True).item();e=np.load(EXT,allow_pickle=True).item()
groups={'base':[(r,b['radial_shell_profiles'][r['point_index']]) for r in b['radial_shell_records']],
        'extension':[(r['result'],r['result']) for ray in e['rays'].values() for r in ray['accepted']]}
report={}
limits={'closure_error_max':1e-8,'bvp_max_rms_residual':1e-4,'constitutive_residual_norm':5e-4,'reaction_residual_norm':5e-4,'diffusion_integral_residual_norm':5e-4}
for name,rows in groups.items():
    result={'count':len(rows),'success_count':sum(bool(r['success']) for r,p in rows),'bvp_status_zero':sum(r['bvp_status']==0 for r,p in rows),'metrics':{},'profile_checks':{}}
    for key,limit in limits.items():
        vals=np.array([r[key] for r,p in rows]);result['metrics'][key]={'max':float(max(abs(vals))),'nonfinite':int((~np.isfinite(vals)).sum()),'violations':int((abs(vals)>limit).sum())}
    for key in ('baryon_flux','pressure','enthalpy_flux'):
        vals=np.array([r['conservation_errors'][key] for r,p in rows]);result['metrics'][key]={'max':float(max(abs(vals))),'nonfinite':int((~np.isfinite(vals)).sum()),'violations':int((abs(vals)>1e-8).sum())}
    vals=np.array([np.max(abs(r['boundary_residuals'])) for r,p in rows]);result['metrics']['boundary']={'max':float(max(vals)),'nonfinite':int((~np.isfinite(vals)).sum()),'violations':int((vals>1e-7).sum())}
    maxima={k:0. for k in ('Gamma_relative','D_relative','density_fraction_span','baryon_flux','enthalpy_flux','pressure_fraction_span','constitutive_direct')}
    nodes=0;bad_finite=0;bad_metadata=0
    for r,p in rows:
        nodes+=len(p['x'])
        bad_finite+=int(any(not np.isfinite(p[k]).all() for k in ('x','a','T','muB','muK','nB','nK','Gamma_K','D_K','u','h','P','dnK_dx')))
        bad_metadata+=int(r.get('rate_approximation')!='madsen_muB_over_3' or r.get('alpha_s')!=.4 or r.get('ms')!=0)
        direct_rate=rate(p['muB'],p['muK'],p['T']);mask=p['Gamma_K']!=0
        maxima['Gamma_relative']=max(maxima['Gamma_relative'],float(np.max(abs(direct_rate[mask]/p['Gamma_K'][mask]-1))))
        maxima['D_relative']=max(maxima['D_relative'],float(np.max(abs(diffusion(p['muB'],p['T'])/p['D_K']-1))))
        maxima['density_fraction_span']=max(maxima['density_fraction_span'],float(np.ptp(p['nB'])/p['nB'][0]))
        maxima['baryon_flux']=max(maxima['baryon_flux'],float(np.max(abs(p['nB']*p['u']/r['jB']-1))))
        maxima['enthalpy_flux']=max(maxima['enthalpy_flux'],float(np.max(abs(p['h']*p['u']/(p['h'][0]*p['u'][0])-1))))
        maxima['pressure_fraction_span']=max(maxima['pressure_fraction_span'],float(np.ptp(p['P'])/p['P'][0]))
        maxima['constitutive_direct']=max(maxima['constitutive_direct'],float(np.max(abs(p['D_K']*p['dnK_dx']-r['jB']*p['a']+p['jK']))/np.max(abs(p['jK']))))
    result['profile_checks']=dict(maxima,total_profile_nodes=nodes,nonfinite_profiles=bad_finite,wrong_microphysics_metadata=bad_metadata)
    result['speed_range_m_s']=[float(min(r['u_0minus'] for r,p in rows)*299792458),float(max(r['u_0minus'] for r,p in rows)*299792458)]
    report[name]=result
report['extension_base_hash_match']=e['identity']['base_sha256']==hashlib.sha256(BASE.read_bytes()).hexdigest()
report['bracketed_5000_rays']=sum(ray['lower']['speed']<5000<ray['upper']['speed'] for ray in e['rays'].values())
report['source_hash_comparison']={name:dict(saved=value,live=hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),same=value==hashlib.sha256((ROOT/name).read_bytes()).hexdigest()) for name,value in b['run_identity']['code_sha256'].items()}
saved=b['run_identity']['code_sha256']['RMFsolver/phase_velocity.py']
history=[];matching_source=None
for commit in ('5b5ae549','8dad7fbc','7a3df347','a5c4f3d9','7729ee58'):
    blob=subprocess.check_output(['git','show',commit+':RMFsolver/phase_velocity.py'],cwd=ROOT)
    digest=hashlib.sha256(blob).hexdigest();history.append(dict(commit=commit,sha256=digest,matches_saved=digest==saved))
    if digest==saved:matching_source=blob
report['history']=history
if matching_source:
    (OUT/'adiabatic-source-at-production.py').write_bytes(matching_source)
    old={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(matching_source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    new={n.name:ast.dump(n,include_attributes=False) for n in ast.parse((ROOT/'RMFsolver/phase_velocity.py').read_bytes()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    report['live_function_comparison']={name:old.get(name)==new.get(name) for name in ('_exact_kaon_transport_rate','_microphysics_from_quark_state_energy','_slow_quark_state','_slow_isobar_state','_SlowFrontPath','_slow_front_path','_slow_tail_decay','_solve_front_slow','solve_front_adiabatic_slow')}
# Direct fresh EOS checks across six profiles, independent of stored verification files.
selected=groups['base'][::180]+groups['extension'][::70]
eosmax={k:0. for k in ('nB','nK','P','h')}
for r,p in selected:
    for i in np.linspace(0,len(p['x'])-1,31,dtype=int):
        st=pv._slow_quark_state(p['muB'][i],p['muK'][i],p['T'][i],b['calibration']['B14_MeV'],0)
        for key in eosmax:eosmax[key]=max(eosmax[key],abs(st[key]-p[key][i])/max(abs(p[key][i]),1e-300))
report['selected_direct_EOS_max_relative']=eosmax
# A first-shell point needs no profile continuation, allowing the same original scalar guess.
r=next(r for r,p in groups['base'] if r['theta_index']==15 and r['radial_index']==0)
assert not r['continuation_profile_used']
settings={k:b['run_identity']['settings'][k] for k in ('tail_eps','n_mesh','tol_bvp','max_nodes','path_rtol','kappa_factor')}
settings['path_rtol']=r['path_rtol'];start=time.monotonic()
fresh=pv.solve_front_adiabatic_slow(r['T_0minus_MeV'],r['nB_0minus_MeV3'],b['calibration']['B14_MeV'],T_0plus=.1,jB_guess=r['jB_guess'],return_profile=True,**settings)
report['fresh_matched']={k:fresh.get(k) for k in ('success','status','message','jB','u_0minus','bvp_max_rms_residual','closure_error_max','constitutive_residual_norm','reaction_residual_norm','diffusion_integral_residual_norm','conservation_errors')}
report['fresh_matched'].update(source_grid_index=r['source_grid_index'],jB_guess=r['jB_guess'],T=r['T_0minus_MeV'],density=r['nB_0minus_over_n0'],saved_jB=r['jB'],relative_flux_change=fresh.get('jB',np.nan)/r['jB']-1,seconds=time.monotonic()-start)
(OUT/'adiabatic-extension.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
