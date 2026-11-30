"""Fresh same-state adiabatic numerical cold-limit checks; no project writes."""
import json
from pathlib import Path
import signal
import time
import numpy as np
from RMFsolver import phase_velocity as pv
from RMFsolver import constants as const

OUT=Path('/private/tmp/nsm-audit-2026-11-03/analytic/cold_limit.json')
SETTINGS=dict(ms=0.,NM_type='PNM',tail_eps=1e-8,n_mesh=300,tol_bvp=1e-4,max_nodes=50000,path_rtol=1e-6,return_profile=False)
def timeout(*args): raise TimeoutError('Audit per-call wall limit 90 s')
signal.signal(signal.SIGALRM,timeout)
report=dict(settings=SETTINGS,bag=189.1565957288247,n0=.16*const.MeV_fm**3,rows=[])
for T,x in [(10.,3.),(45.6,3.25),(70.6735943750199,1.434488038438507)]:
 for Tplus in [.1,.01,0.]:
  row=dict(T_0minus=T,density_over_n0=x,T_0plus=Tplus)
  start=time.monotonic();signal.alarm(90)
  try:
   result=pv.solve_front_adiabatic_slow(T,x*report['n0'],report['bag'],T_0plus=Tplus,**SETTINGS)
   wanted=('success','front_exists','status','message','u_0minus','jB','a_0plus','n_nodes','bvp_n_nodes','bvp_status','bvp_max_rms_residual','bc_residual_norm','normalized_boundary_residual','bvp_bc_residual_norm','conservation_errors','path_nodes','path_error','normalized_ode_residual','conservation_residuals','D_K_0plus','invD_K_0plus','solver_method','shooting_current_validation','current_equation_residuals','bvp_iterations','current_validation','integral_identity_residual','reconstruction_errors')
   row.update({k:result[k] for k in wanted if k in result})
   row['speed_m_s']=result.get('u_0minus',float('nan'))*const.c_km*1000
   row['boundary_residual_max_abs']=float(np.max(np.abs(result.get('boundary_residuals',[np.nan]))))
   row['diagnostic_keys']=[k for k in result if any(word in k for word in ('error','residual','validation','method','norm','node','bvp'))]
   for k in row['diagnostic_keys']:
    v=result[k]
    if isinstance(v,(float,int,str,bool,type(None),dict)):
     row[k]=v
  except Exception as exc:
   row.update(success=False,message=str(exc))
  finally:signal.alarm(0)
  row['elapsed_s']=time.monotonic()-start
  report['rows'].append(row)
  OUT.write_text(json.dumps(report,indent=2,allow_nan=True)+'\n')
  print(json.dumps(row,allow_nan=True),flush=True)
