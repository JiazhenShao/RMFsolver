"""Audit and display the 500 m/s xi calibration without changing older cells."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import numpy as np
import nbformat

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
from add_xi_fit_cells import OVERLAY
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.pylabtools import select_figure_formats
from IPython.utils.capture import capture_output
from matplotlib_inline.backend_inline import flush_figures

DATA=HERE/'adiabatic-T0plus0-xi-minus0p40-500-anchor.npy'
TAG='xi-500-anchor'

def main():
    data=np.load(DATA,allow_pickle=True).item()
    assert data['complete'] and data['identity']['physics']['xi']==-.4
    base=np.load(ROOT/'new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy',allow_pickle=True).item()
    extension=np.load(ROOT/'new_paper_calculations/26-10-26/nonrel-contour-extension.npy',allow_pickle=True).item()
    theta=np.asarray(base['contour_theta_axis_rad'],float)
    n,T,u=[np.asarray(base[k])[...,0] for k in ('nB_0minus_over_n0_grid','T_0minus_MeV_grid','numerical_outward_u_0minus_m_s_grid')]
    levels=data['levels_m_s']
    errors=np.empty((len(theta),len(levels)))
    for i,angle in enumerate(theta):
        t=min(data['methods']['analytic'],key=lambda x:abs(x-angle))
        assert abs(t-angle)<1e-12
        ray=data['methods']['analytic'][t]
        ext=extension['rays'][i]
        rho=np.r_[np.hypot((ext['inner']['nB_0minus_over_n0']-1)/4.5,ext['inner']['T_0minus_MeV']/120),
                  np.hypot((n[i]-1)/4.5,T[i]/120)]
        speeds=np.r_[ext['inner']['speed'],u[i]]
        for k,level in enumerate(levels):
            if level==5000:
                refs=[ext[end] for end in ('lower','upper')]
                rr=[np.hypot((p['nB_0minus_over_n0']-1)/4.5,p['T_0minus_MeV']/120) for p in refs]
                vv=[p['speed'] for p in refs]
            else:
                rr,vv=rho,speeds
            assert np.all(np.diff(rr)>0) and vv[0]<level<vv[-1]
            numerical=float(np.interp(level,vv,rr))
            errors[i,k]=ray['contours'][level]['point']['rho']-numerical
    report=dict(xi=-.4,target_m_s=500.,analytical_T_0plus=0.,numerical_T_0plus=.1,
        numerical_target='Piecewise-linear speed interpolation used by the displayed Matplotlib contour.',
        per_level={str(int(level)):dict(mean_signed_radial_difference=float(np.mean(errors[:,k])),
            rms_radial_difference=float(np.sqrt(np.mean(errors[:,k]**2))),
            max_abs_radial_difference=float(np.max(abs(errors[:,k]))),
            analytical_inside_count=int(sum(errors[:,k]<0)),analytical_outside_count=int(sum(errors[:,k]>0)))
            for k,level in enumerate(levels)},
        max_500_density_difference=float(np.max(abs(4.5*errors[:,3]*np.cos(theta)))),
        max_500_temperature_difference_MeV=float(np.max(abs(120*errors[:,3]*np.sin(theta)))),
        max_level_residual=max(c['relative_speed_error'] for r in data['methods']['analytic'].values() for c in r['contours'].values()),
        max_angular_error=max(c['error'] for c in data['angular_checks']),
        coverage=data['coverage'],runtime_s=data['runtime_s'])
    assert report['per_level']['200']['mean_signed_radial_difference']<0
    assert report['per_level']['1000']['mean_signed_radial_difference']>0
    (HERE/'anchor_500_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

    path=ROOT/'26-10-26.ipynb'
    backup=HERE/'26-10-26.before-500-anchor.ipynb'
    if not backup.exists():
        shutil.copy2(path,backup)
    notebook=nbformat.read(path,as_version=4)
    old=[c for c in notebook.cells if TAG not in c.metadata.get('tags',[])]
    new=[nbformat.v4.new_markdown_cell(r'''## Full analytical calibrated to the $500\,\mathrm{m\,s^{-1}}$ contour

Here the **dotted** curves use $\xi=-0.40$; the solid curves are the numerical reference.
The calibration targets the $500\,\mathrm{m\,s^{-1}}$ contour rather than minimizing the average error across all seven levels.
The lower-speed analytical contours remain slightly inside the numerical ones, while the $1000$–$2000\,\mathrm{m\,s^{-1}}$ curves move outside.
The $500\,\mathrm{m\,s^{-1}}$ curves nearly overlap over most of the window; one constant cannot remove all shape differences.
Analytical $T(0^+)=0$ and numerical $T(0^+)=0.1\,\mathrm{MeV}$ remain unchanged.

The data use fresh direct analytical root solves at all seven levels on 61 rays, seeded by the earlier $\xi=-0.46$ crossings.
The older figures retain their explicitly labeled parameters.
Data, code and per-level signed offsets: `new_paper_calculations/26-10-26/xi_fit/anchor_500*`.'''),
        nbformat.v4.new_code_cell('''XI_FIT = -0.40
XI_FIT_PATH = ROOT / "new_paper_calculations/26-10-26/xi_fit/adiabatic-T0plus0-xi-minus0p40-500-anchor.npy"
cold_xi = np.load(XI_FIT_PATH, allow_pickle=True).item()
assert cold_xi["complete"] and cold_xi["identity"]["physics"]["xi"] == XI_FIT
assert cold_xi["calibration"] == nonrel["calibration"]
print("500 m/s calibration:", cold_xi["coverage"])''')]
    plot=OVERLAY.replace('FIT_LINE_STYLE = "--"','FIT_LINE_STYLE = ":"').replace('SHOW_REFERENCE_XI = True','SHOW_REFERENCE_XI = False')
    plot=plot.replace('BACKGROUND_COLOR = "white"','''BACKGROUND_COLOR = "white"
LAYOUT = "constrained"
FIT_ALPHA = 1.
LEVEL_LABEL_FORMAT = "g"
LEGEND_FRAME_ON = False
METHOD_LEGEND_COLOR = "0.15"
TICKS_TOP = True
TICKS_RIGHT = True''')
    plot=plot.replace('layout="constrained"','layout=LAYOUT').replace('FIT_LINE_STYLE, 1.)','FIT_LINE_STYLE, FIT_ALPHA)')
    plot=plot.replace('format(level, "g")','format(level, LEVEL_LABEL_FORMAT)').replace('frameon=False','frameon=LEGEND_FRAME_ON')
    plot=plot.replace('color="0.15"','color=METHOD_LEGEND_COLOR').replace('top=True, right=True','top=TICKS_TOP, right=TICKS_RIGHT')
    plot=plot.replace('adiabatic-cold-analytical-xi-minus0p46-vs-numerical','adiabatic-cold-analytical-xi-minus0p40-500-anchor-vs-numerical')
    plot=plot.replace('TITLE = r"Adiabatic $u(0^-)$ [$\\mathrm{m\\,s^{-1}}$]"',
                      'TITLE = r"Adiabatic $u(0^-)$ [$\\mathrm{m\\,s^{-1}}$], $500\\,\\mathrm{m\\,s^{-1}}$ calibration"')
    new.append(nbformat.v4.new_code_cell(plot))
    for cell in new:
        cell.metadata['tags']=[TAG]
    shell=InteractiveShell.instance()
    select_figure_formats(shell,{'png'})
    shell.execution_count=1+max(c.get('execution_count') or 0 for c in old)
    for index in (1,8):
        with capture_output(stdout=True,stderr=True,display=True):
            result=shell.run_cell(old[index].source,store_history=False)
        if result.error_before_exec or result.error_in_exec:
            raise result.error_before_exec or result.error_in_exec
    for cell in new:
        if cell.cell_type!='code':continue
        with capture_output(stdout=True,stderr=True,display=True) as captured:
            result=shell.run_cell(cell.source,store_history=True)
            flush_figures()
        if result.error_before_exec or result.error_in_exec:
            raise result.error_before_exec or result.error_in_exec
        cell.outputs=[]
        for name,value in (('stdout',captured.stdout),('stderr',captured.stderr)):
            if value:cell.outputs.append(nbformat.v4.new_output('stream',name=name,text=value))
        cell.outputs.extend(nbformat.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in captured.outputs)
        cell.execution_count=shell.execution_count-1
    notebook.cells=old+new
    nbformat.validate(notebook)
    nbformat.write(notebook,path)
    assert nbformat.read(path,as_version=4).cells[:len(old)]==old
    print('Appended and executed 500 m/s calibration; previous cells preserved.')

if __name__=='__main__':
    main()
