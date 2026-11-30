import collections, hashlib, json
from pathlib import Path
import numpy as np
from RMFsolver import constants

ROOT = Path('/Users/janshao/NSM_related')
BASE = ROOT/'new_paper_calculations/26-10-27/isothermal'
OUT = Path('/private/tmp/nsm-audit-2026-11-03/numeric')
summary = {}
for panel in ('highT', 'lowT'):
    payload = np.load(BASE/panel/f'isothermal-{panel}-numerical.npy', allow_pickle=True).item()
    accepted = [(ij, rec) for ij, rec in np.ndenumerate(payload['records']) if rec and rec.get('accepted')]
    item = {'counts': dict(collections.Counter(payload['status'].flat)), 'methods': dict(collections.Counter(r['solution_method'] for _,r in accepted)), 'sources': {name: {'saved': value, 'live': hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), 'same': hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value} for name,value in payload['identity']['sources'].items()}}
    item['record_keys'] = sorted(accepted[0][1])
    item['missing_diagnostics'] = {k: sum(k not in r for _, r in accepted) for k in ('constitutive_residual_norm','reaction_residual_norm','diffusion_integral_residual_norm','boundary_residuals','rate_approximation','alpha_s')}
    item['stored_validation'] = {}
    for key in ('closure_error_max','conservation_max'):
        vals = np.array([r[key] for _,r in accepted]); item['stored_validation'][key] = {'nonfinite': int((~np.isfinite(vals)).sum()), 'max': float(vals.max())}
    for method in ('collocation','shooting'):
        subset = [(ij,r) for ij,r in accepted if r['solution_method']==method]
        metrics = ('bvp_max_rms_residual',) if method=='collocation' else ('shooting_flux_change','shooting_mismatch')
        for key in metrics:
            vals=np.array([r[key] for _,r in subset]); item['stored_validation'][key]={'nonfinite': int((~np.isfinite(vals)).sum()), 'max_abs': float(np.max(abs(vals))) if len(vals) else None}
    item['speed_max'] = dict(zip(('index','record'), max(accepted, key=lambda pair:pair[1]['speed_m_s'])))
    item['speed_max']['fraction_c'] = item['speed_max']['record']['speed_m_s']/constants.c_SI
    item['tail_max'] = dict(zip(('index','record'), max(accepted, key=lambda pair:1/pair[1]['lambda_inf'])))
    item['tail_max']['meters'] = constants.MeV_m/item['tail_max']['record']['lambda_inf']
    item['profile_stats'] = {'missing':0,'nonfinite':0,'nonmonotone_x':0,'nonmonotone_a':0,'fraction_drop_99pct_first_interval':0,'fraction_drop_50pct_first_interval':0,'minimum_core_nodes':256}
    for ij,r in accepted:
        path=BASE/panel/f'isothermal-{panel}-numerical-profiles'/(f'{ij[0]}_{ij[1]}.npz')
        if not path.exists(): item['profile_stats']['missing']+=1;continue
        with np.load(path) as p:
            item['profile_stats']['nonfinite']+=int(any(not np.isfinite(p[k]).all() for k in p.files))
            item['profile_stats']['nonmonotone_x']+=int(np.any(np.diff(p['x'])<=0))
            item['profile_stats']['nonmonotone_a']+=int(np.max(np.diff(p['a']))>1e-8)
            ratio=p['a'][1]/p['a'][0]
            item['profile_stats']['fraction_drop_99pct_first_interval']+=int(ratio<.01)
            item['profile_stats']['fraction_drop_50pct_first_interval']+=int(ratio<.5)
            core=int(np.sum(p['a']>.01*p['a'][0]))
            item['profile_stats']['minimum_core_nodes']=min(item['profile_stats']['minimum_core_nodes'],core)
    # Curated candidates and nearest saved speeds.
    targets = [(20,100),(50,1000),(90,5000)] if panel=='highT' else [(.01,3000),(.01,50000),(.01,1e6),(.1,3e5),(1,10000),(10,1000)]
    item['representatives']=[]
    for T,v in targets:
        ij,r=min(accepted,key=lambda pair: abs(np.log(pair[1]['T']/T))+abs(np.log(pair[1]['speed_m_s']/v)))
        item['representatives'].append({'index':ij,'record':r})
    item['shooting_examples'] = [{'index':ij,'record':r} for ij,r in accepted if r['solution_method']=='shooting'][:3]
    summary[panel]=item
(OUT/'inventory.json').write_text(json.dumps(summary, indent=2,default=lambda x: int(x) if isinstance(x,np.integer) else x)+'\n')
for panel,item in summary.items():
    print(panel,json.dumps({k:item[k] for k in ('counts','methods','sources','missing_diagnostics','stored_validation','profile_stats')},default=int))
    for key in ('speed_max','tail_max'):
        value=item[key];r=value['record'];print(key,value['index'],{k:r[k] for k in ('x','T','a_0plus','speed_m_s','lambda_inf')},value.get('meters',value.get('fraction_c')))
    print('representatives',[(s['index'],s['record']['x'],s['record']['T'],s['record']['speed_m_s']) for s in item['representatives']])
    print('shooting_examples',[(s['index'],s['record']['x'],s['record']['T'],s['record']['speed_m_s']) for s in item['shooting_examples']])
