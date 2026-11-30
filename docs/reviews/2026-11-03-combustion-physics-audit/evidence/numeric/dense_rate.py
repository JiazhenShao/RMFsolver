import copy,json
from unittest.mock import patch
import numpy as np
from scipy.interpolate import CubicSpline
from fresh import pv,common,OUT,work

T=.01; density=3.5
up=pv._isothermal_upstream_nuclear_state(T,density*common.N0_MEV3,pv.para.paraQMCRMF3,'PNM')
ceiling=pv._solve_a_0plus_max(up['muB_0minus'],up['P_0minus'],T,common.PHYSICS['B_one_forth'])
path=copy.deepcopy(pv._slow_front_path('isothermal',up['P_0minus'],up['h_0minus']/(density*common.N0_MEV3),T,common.PHYSICS['B_one_forth'],0,ceiling['a_0plus_max'],None,1e-6))
coordinate=np.unique(np.r_[0,np.geomspace(1e-8,.02,97),np.linspace(.02,1,513)])
states=[path.isobar(w*path.interface['muK'],T) for w in coordinate]
rates=np.array([pv._exact_kaon_transport_rate(s['muB'],s['muK'],T)['Gamma_K'] for s in states])
z=(path.primitive(coordinate)-path.primitive(0))/path.r_scale
dense=CubicSpline(z,rates,bc_type=((1,path.equilibrium_rate_slope()*path.r_scale),'not-a-knot'))
tail=[]
for w in np.geomspace(1e-7,.001,30):
    state=path.isobar(w*path.interface['muK'],T)
    direct=pv._exact_kaon_transport_rate(state['muB'],state['muK'],T)['Gamma_K']
    at=(path.primitive(w)-path.primitive(0))/path.r_scale
    tail.append(dict(muK=state['muK'],table_relative_error=float(path.rate(at)/direct-1),dense_relative_error=float(dense(at)/direct-1)))
path.rate=dense
path.drate_dr=path.equilibrium_rate_slope()
with patch.object(pv,'_slow_front_path',return_value=path):
    result=work(dict(id='cold-dense-rate',T=T,density=density,saved_speed=46578.83380768195))
result['rate_nodes']=len(z);result['tail_checks']=tail
(OUT/'dense-rate.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('id','success','solution_method','saved_relative_difference','acceptance_rejection','seconds')}))
print('worst table tail error',max(abs(v['table_relative_error']) for v in tail),'dense',max(abs(v['dense_relative_error']) for v in tail))
