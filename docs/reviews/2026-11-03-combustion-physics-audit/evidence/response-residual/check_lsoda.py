"""Differentiate captured LSODA dense polynomials before final Hermite resampling."""
import json
import numpy as np
from audit_residuals import Curve, OUTPUT, OFF_NODE_FRACTIONS, FD_STEP, direct_invD, direct_rate, const


def check(identity):
    curve=Curve(identity)
    data=curve.arrays
    grid=data['shot_grid']
    widths=np.diff(grid)
    interval=np.repeat(np.arange(len(widths)),3)
    fractions=np.tile(OFF_NODE_FRACTIONS,len(widths))
    coefficients=data['shot_coefficients']
    def fields(at):
        argument=((grid[interval]-data['shot_t'][interval])+at*widths[interval])/data['shot_h'][interval]
        values=coefficients[interval,:,-1].copy()
        for degree in range(coefficients.shape[2]-2,-1,-1):
            values=values*argument[:,None]+coefficients[interval,:,degree]
        values[:,1]*=float(data['shot_current_scale'])/curve.meta['current_scale']
        return curve.fields(values.T)
    def derivative(step):
        center=fields(fractions)
        derivative=np.zeros((2,len(interval)))
        for offset,weight in zip(range(-3,4),np.array([-1,9,-45,0,45,-9,1])/60):
            if weight:
                sample=fields(fractions+offset*step)
                derivative+=weight*np.array([sample['nK']-center['nK'],sample['jK']-center['jK']])
        return -derivative/(step*widths[interval])
    center=fields(fractions)
    deriv=derivative(FD_STEP)
    uncertainty=np.abs(deriv-derivative(FD_STEP/2))
    rhs=np.array([direct_invD(center['muB'],center['T'])*(curve.meta['jB']*center['a']-center['jK']),
                  -direct_rate(center['muB'],center['muK'],center['T'])])
    scales=np.max(np.abs(rhs),axis=1)
    local=np.maximum(np.maximum(np.abs(rhs),np.abs(deriv)),1e-14*scales[:,None])
    residual=deriv-rhs
    core=center['a']>=.01*curve.meta['a_0plus']
    weak=center['muK']<=2*np.pi*curve.meta['T']
    output=dict(id=identity,samples=len(interval),method='raw captured LSODA polynomial, seven-point FD',
        global_max=np.max(np.abs(residual)/scales[:,None],axis=1).tolist(),
        core_local_max=np.max(np.abs(residual[:,core])/local[:,core],axis=1).tolist(),
        weak_tail_local_max=np.max(np.abs(residual[:,weak])/local[:,weak],axis=1).tolist(),
        fd_uncertainty_global=np.max(uncertainty/scales[:,None],axis=1).tolist(),
        fd_uncertainty_core_local=np.max(uncertainty[:,core]/local[:,core],axis=1).tolist(),
        positive_density_derivatives=int(np.sum(deriv[0]>0)))
    x=(float(data['shot_reach'])-grid[interval])-fractions*widths[interval]
    np.savez_compressed(OUTPUT/(identity+'-raw-lsoda.npz'),x_m=x*const.MeV_m,
          global_n=np.abs(residual[0])/scales[0],global_j=np.abs(residual[1])/scales[1],
          local_n=np.abs(residual[0])/local[0],local_j=np.abs(residual[1])/local[1],core=core,weak_tail=weak)
    return output


if __name__=='__main__':
    rows=[check(identity) for identity in ('lowT-1-20','lowT-5-26')]
    (OUTPUT/'raw-lsoda-summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
