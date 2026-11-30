"""Check six actual plotted xi=0 adiabatic cached contour coordinates."""
import json
from pathlib import Path
import numpy as np
from RMFsolver import phase_velocity as pv

SOURCE=Path('/Users/janshao/NSM_related/new_paper_calculations/26-10-26/xi_fit/cached-xi-plus0.npy')
d=np.load(SOURCE,allow_pickle=True).item()
rays=list(d['methods']['analytic'].values())
rows=[]
for index in (10,30):
 for level in (100.,500.,5000.):
  rec=rays[index]['contours'][level]
  point=rec['point']
  result=pv.analytic_velocity_adiabatic_slow(point['T_0minus_MeV'],point['nB_0minus_over_n0']*d['physics']['n0_MeV3'],d['physics']['B14_MeV'],T_0plus=0.,xi=0.)
  row=dict(ray_index=index,level_m_s=level,point=point,cached_speed=rec['speed'],success=result['success'],message=result['message'],direct_speed=result['velocity_m_s'],relative_to_level=result['velocity_m_s']/level-1)
  rows.append(row);print(json.dumps(row),flush=True)
report=dict(source=str(SOURCE),xi=d['xi'],rows=rows,max_absolute_relative_residual=max(abs(r['relative_to_level']) for r in rows))
Path('/private/tmp/nsm-audit-2026-11-03/analytic/published_crossings.json').write_text(json.dumps(report,indent=2)+'\n')
