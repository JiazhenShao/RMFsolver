"""Reproduce the saved panel-fit values, reporting metric/sample qualifications.

Read-only with respect to every production artifact. Writes beside this script.
"""
from pathlib import Path
import sys
import json
import numpy as np

base=Path('/Users/janshao/NSM_related/new_paper_calculations/26-10-27/isothermal')
sys.path[:0]=[str(base),str(base/'xi_fit')]
import fit_xi
import _iso_xi

saved=json.loads((base/'xi_fit/xi_fit.json').read_text())
out={}
for name,levels in fit_xi.PANELS.items():
    cache,num=fit_xi.load_panel(name)
    fitted=fit_xi._minimize(fit_xi.contour_misfit({name:(cache,num)},fit_xi.PANELS))[0]
    values={}
    for xi in (-.85,-.57,0.,.74,fitted):
        offsets=_iso_xi.contour_offsets(cache,num,xi,levels)
        true_density=4.5*offsets
        if name=='highT':
            true_density=true_density*np.cos(num['mesh']['theta'])[None,:]
        values[str(xi)]=dict(count=int(np.isfinite(offsets).sum()),
            scaled_radial_rms=float(4.5*np.sqrt(np.nanmean(offsets**2))),
            density_coordinate_rms=float(np.sqrt(np.nanmean(true_density**2))))
    out[name]=dict(saved_xi=saved['fits'][name]['contour']['xi'],refitted_xi=fitted,summary=values)
Path(__file__).with_name('xi-fit-check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
