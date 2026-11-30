import json
from unittest.mock import patch
import numpy as np
from fresh import pv,common,OUT

real=pv.CubicHermiteSpline
observed={}
def capture(x,y,dydx,**kwargs):
    spline=real(x,y,dydx,**kwargs)
    s=np.unique(np.r_[x,(x[:-1]+x[1:])/2])
    values=spline(s)[0]
    observed.update(sample_count=len(s),minimum=float(np.min(values)),maximum=float(np.max(values)),largest_increase=float(np.max(np.diff(values))),interface_value=float(values[0]),min_index=int(np.argmin(values)),max_index=int(np.argmax(values)))
    return spline
with patch.object(pv,'CubicHermiteSpline',side_effect=capture):
    r=pv.solve_front_isothermal_slow(.01,5.068136008603933*common.N0_MEV3,common.PHYSICS['B_one_forth'],initial_guess_mode='auto',path_rtol=1e-8)
observed.update(success=r['success'],message=r['message'],boundary_residuals=r['boundary_residuals'].tolist(),shooting_flux_change=r.get('shooting_flux_change'),shooting_mismatch=r.get('shooting_mismatch'))
(OUT/'monotone-probe.json').write_text(json.dumps(observed,indent=2)+'\n')
print(json.dumps(observed))
