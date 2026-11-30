"""Read-only off-node physical-ODE audit of eight accepted cold isothermal fronts.

Only OUTPUT and /private/tmp are written. The capture patches retain numerical
curves without changing any RHS, boundary condition, rate or solver setting.
The audit never uses returned dnK_dx or solver-reported physical residuals.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.interpolate import PPoly
from scipy.special import gamma, zeta

ROOT = Path('/Users/janshao/NSM_related')
OUTPUT = ROOT / 'docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-residual'
BASE = ROOT / 'new_paper_calculations/26-10-27/isothermal'
sys.path.insert(0, str(BASE))
import _iso_common as common
import _iso_evaluate as evaluate
from RMFsolver import phase_velocity as pv, constants as const

# Audit sampling and numerical-differentiation parameters.
OFF_NODE_FRACTIONS = np.array([0.211324865405187, 0.5, 0.788675134594813])
FD_STEP = 0.04
CORE_COMPOSITION_FRACTION = 0.01
WEAK_TAIL_THRESHOLD = 2 * np.pi
LOCAL_DENOMINATOR_FLOOR = 1e-14
SELECTED = [(0, 8), (0, 14), (0, 26), (1, 20), (5, 26), (26, 24), (39, 23)]


def direct_eos(muB, muK, temperature, bag):
    """Independent neutral massless bag EOS; no production EOS calls.

    Vectorized Newton solves 2*n_u-n_d-n_s=0. nK is expanded before
    subtraction, avoiding catastrophic cancellation as muK tends to zero.
    """
    muB, muK, temperature = np.broadcast_arrays(muB, muK, temperature)
    charge_mu = np.zeros_like(muB)
    for _ in range(16):
        mu_u = muB / 3 + 2 * charge_mu / 3
        center = muB / 3 - charge_mu / 3
        residual = (2 * (mu_u**3 - center**3) - 1.5 * center * muK**2
                    + 2 * np.pi**2 * temperature**2 * (mu_u - center))
        derivative = (4 * mu_u**2 + 2 * center**2 + 0.5 * muK**2
                      + 2 * np.pi**2 * temperature**2)
        charge_mu -= residual / derivative
    mu_u = muB / 3 + 2 * charge_mu / 3
    center = muB / 3 - charge_mu / 3
    mu_d, mu_s = center + muK / 2, center - muK / 2
    nB = ((mu_u**3 + 2 * center**3 + 1.5 * center * muK**2) / (3 * np.pi**2)
          + muB * temperature**2 / 3)
    nK = ((3 * center**2 * muK + muK**3 / 4) / (2 * np.pi**2)
          + muK * temperature**2 / 2)
    pressure = sum(mu**4 / (4 * np.pi**2) + mu**2 * temperature**2 / 2
                   + 7 * np.pi**2 * temperature**4 / 60 for mu in (mu_u, mu_d, mu_s))
    pressure += 8 * np.pi**2 * temperature**4 / 45 - bag**4
    charge = (2 * (mu_u**3 / np.pi**2 + mu_u * temperature**2)
              - (mu_d**3 + mu_s**3) / np.pi**2 - (mu_d + mu_s) * temperature**2)
    return dict(nB=nB, nK=nK, P=pressure, h=4 * (pressure + bag**4),
                a=nK/nB, charge=charge)


def direct_rate(muB, muK, temperature):
    coefficient = (16 / (5 * np.pi**5) * const.G_Fermi**2
                   * np.sin(const.Cabibbo_angle_rad)**2 * np.cos(const.Cabibbo_angle_rad)**2)
    return coefficient * (muB / 3)**5 * muK * (muK**2 + 4 * np.pi**2 * temperature**2)


def direct_invD(muB, temperature):
    alpha_s = 0.4
    debye = np.sqrt(6 * alpha_s / np.pi) * muB / 3
    landau = gamma(8/3) * zeta(5/3) * (2*np.pi)**(2/3) / 6
    return 24 * alpha_s**2 / np.pi * (landau * temperature**(5/3) / debye**(2/3)
                                     + np.pi**3 * temperature**2 / (12 * debye))


def tasks():
    payload = np.load(BASE/'lowT/isothermal-lowT-numerical.npy', allow_pickle=True).item()
    for index in SELECTED:
        record = payload['records'][index]
        options = {key: record[key + '_used'] for key in ('n_mesh', 'path_rtol')}
        options.update(record.get('repair_variant', {}))
        yield dict(id=f'lowT-{index[0]}-{index[1]}', index=list(index), T=record['T'],
                   density=record['x'], options=options, saved_speed=record['speed_m_s'])
    yield dict(id='note-cold-3p5', T=0.01, density=3.5, options={},
               saved_speed=46578.83380768195)


def capture(task):
    original_bvp, original_hermite, original_path = pv.solve_bvp, pv.CubicHermiteSpline, pv._slow_front_path
    original_shoot = pv._slow_front_shoot
    captured = dict(bvp=[], hermite=[], path=[], shoot=[])
    def bvp(*args, **kwargs):
        result = original_bvp(*args, **kwargs)
        captured['bvp'].append(result)
        return result
    def hermite(*args, **kwargs):
        result = original_hermite(*args, **kwargs)
        captured['hermite'].append(result)
        return result
    def path(*args, **kwargs):
        result = original_path(*args, **kwargs)
        captured['path'].append(result)
        return result
    def shoot(*args, **kwargs):
        result = original_shoot(*args, **kwargs)
        if kwargs.get('dense') and result[1] is not None:
            captured['shoot'].append(result[1])
        return result
    options = dict(common.NUMERICAL, return_profile=True, **task['options'])
    started = time.monotonic()
    with patch.object(pv, 'solve_bvp', bvp), patch.object(pv, 'CubicHermiteSpline', hermite), \
            patch.object(pv, '_slow_front_path', path), patch.object(pv, '_slow_front_shoot', shoot), \
            warnings.catch_warnings(record=True) as caught:
        result = pv.solve_front_isothermal_slow(task['T'], task['density']*common.N0_MEV3,
                                               common.PHYSICS['B_one_forth'], **options)
    assert result['success'], (task['id'], result['message'])
    assert evaluate.numerical_acceptance(result, options['tol_bvp']) == ''
    thermo_path = captured['path'][-1]
    curve = captured['bvp'][-1].sol if result['solution_method'] == 'collocation' else captured['hermite'][-1]
    current_scale = np.sqrt(2 * thermo_path.r_scale
                           * (thermo_path.rate.antiderivative()(1)-thermo_path.rate.antiderivative()(0)))
    meta = dict(task, method=result['solution_method'], success=result['success'],
                speed_m_s=result['u_0minus']*const.c_SI,
                saved_speed_relative_difference=result['u_0minus']*const.c_SI/task['saved_speed']-1,
                jB=result['jB'], compact_scale=result['compact_scale'],
                current_scale=current_scale, r_scale=thermo_path.r_scale,
                a_inf=thermo_path.inf['a'], a_0plus=result['a_0plus'],
                pressure_upstream=result['P_0minus'], options=options,
                seconds=time.monotonic()-started, warnings=sorted({str(w.message) for w in caught}))
    arrays = dict(curve_x=curve.x, curve_c=curve.c)
    for name in ('primitive', 'thermo', 'w_from_r', 'rate', 'fraction'):
        spline = getattr(thermo_path, name)
        arrays[name+'_x'], arrays[name+'_c'] = spline.x, spline.c
    if captured['shoot']:
        shot = captured['shoot'][-1]
        pieces = shot.sol.interpolants
        max_order = max(piece.yh.shape[1] for piece in pieces)
        coefficients = np.zeros((len(pieces), 2, max_order))
        for index, piece in enumerate(pieces):
            coefficients[index, :, :piece.yh.shape[1]] = piece.yh
        arrays.update(shot_coefficients=coefficients,
                      shot_t=np.array([piece.t for piece in pieces]),
                      shot_t_old=np.array([piece.t_old for piece in pieces]),
                      shot_h=np.array([piece.h for piece in pieces]),
                      shot_grid=shot.sol.ts, shot_reach=shot.t_events[0][0],
                      shot_current_scale=result['jB']*(result['a_0minus']-thermo_path.inf['a']))
    for key in ('s_coord', 'x', 'nB', 'nK', 'P', 'h', 'a', 'u', 'T', 'muB', 'muK', 'jK', 'Gamma_K', 'invD_K'):
        arrays['returned_'+key] = result[key]
    np.savez_compressed(OUTPUT/(task['id']+'-curve.npz'), **arrays)
    (OUTPUT/(task['id']+'-capture.json')).write_text(json.dumps(meta, indent=2)+'\n')
    print(json.dumps({key:meta[key] for key in ('id','method','speed_m_s','saved_speed_relative_difference','seconds')}), flush=True)


class Curve:
    def __init__(self, identity):
        self.meta = json.loads((OUTPUT/(identity+'-capture.json')).read_text())
        self.arrays = np.load(OUTPUT/(identity+'-curve.npz'))
        for name in ('primitive', 'thermo', 'w_from_r', 'rate', 'fraction'):
            setattr(self, name, PPoly(self.arrays[name+'_c'], self.arrays[name+'_x'], axis=0))
        self.coefficients = self.arrays['curve_c']
        self.knots = self.arrays['curve_x']
        self.widths = np.diff(self.knots)

    def local_values(self, intervals, fractions):
        # Horner evaluation in local interval coordinates avoids losing low bits
        # when finite-differencing s near 1. No RHS is used here.
        local = fractions * self.widths[intervals]
        coefficients = self.coefficients[:, intervals, :]
        values = coefficients[0]
        for coefficient in coefficients[1:]:
            values = values * local[:, None] + coefficient
        return values.T

    def fields(self, values):
        # Match the accepted profile's explicit clipping of roundoff excursions.
        # The raw polynomial's domain/monotonicity is audited separately below.
        integral_fraction = np.clip(values[0],0,1)
        parameter = self.w_from_r(integral_fraction)
        target = integral_fraction*self.meta['r_scale']
        # Solve the stored diffusion integral to floating-point precision so
        # the production inversion's early-exit tolerance cannot pollute FD.
        for _ in range(6):
            parameter -= (self.primitive(parameter)-self.primitive(0)-target)/self.primitive(parameter, 1)
        chemical = self.thermo(parameter).T[:3]
        direct = direct_eos(*chemical, common.PHYSICS['B_one_forth'])
        direct.update(muB=chemical[0], muK=chemical[1], T=chemical[2],
                      jK=self.meta['jB']*self.meta['a_inf']+self.meta['current_scale']*values[1])
        return direct

    def derivative(self, intervals, fractions, step, order):
        offsets = np.arange(-2, 3) if order == 5 else np.arange(-3, 4)
        weights = np.array([1, -8, 0, 8, -1])/12 if order == 5 else np.array([-1, 9, -45, 0, 45, -9, 1])/60
        center = self.fields(self.local_values(intervals, fractions))
        derivatives = np.zeros((2, len(intervals)))
        for offset, weight in zip(offsets, weights):
            if weight == 0:
                continue
            fields = self.fields(self.local_values(intervals, fractions+offset*step))
            # Subtract the center first: same stencil, less cancellation.
            derivatives += weight*np.array([fields['nK']-center['nK'], fields['jK']-center['jK']])
        s = self.knots[intervals]+fractions*self.widths[intervals]
        dx_dq = self.meta['compact_scale']*self.widths[intervals]/(1-s)
        return derivatives / (step*dx_dq)


def maximum(values, mask=None):
    return float(np.max(np.abs(values if mask is None else values[mask]))) if mask is None or np.any(mask) else None


def analyze(identity):
    curve = Curve(identity)
    meta, arrays = curve.meta, curve.arrays
    intervals = np.repeat(np.arange(len(curve.widths)), len(OFF_NODE_FRACTIONS))
    fractions = np.tile(OFF_NODE_FRACTIONS, len(curve.widths))
    values = curve.local_values(intervals, fractions)
    fields = curve.fields(values)
    s = curve.knots[intervals]+fractions*curve.widths[intervals]
    x = -meta['compact_scale']*np.log1p(-s)
    derivatives = curve.derivative(intervals, fractions, FD_STEP, 7)
    fd5 = curve.derivative(intervals, fractions, FD_STEP, 5)
    half7 = curve.derivative(intervals, fractions, FD_STEP/2, 7)
    direct_gamma = direct_rate(fields['muB'], fields['muK'], fields['T'])
    inverse_diffusion = direct_invD(fields['muB'], fields['T'])
    rhs_n = inverse_diffusion*(meta['jB']*fields['a']-fields['jK'])
    rhs_j = -direct_gamma
    residual = derivatives-np.array([rhs_n, rhs_j])
    scales = np.max(np.abs(np.array([rhs_n, rhs_j])), axis=1)
    local_scale = np.maximum(np.maximum(np.abs(derivatives), np.abs([rhs_n, rhs_j])),
                             LOCAL_DENOMINATOR_FLOOR*scales[:, None])
    global_residual = np.abs(residual)/scales[:, None]
    local_residual = np.abs(residual)/local_scale
    derivative_uncertainty = np.maximum(np.abs(half7-derivatives), np.abs(fd5-derivatives))
    core = fields['a'] >= CORE_COMPOSITION_FRACTION*meta['a_0plus']
    weak_tail = fields['muK'] <= WEAK_TAIL_THRESHOLD*meta['T']
    regions = dict(all=np.ones(len(s), dtype=bool), core=core,
                   intermediate=(~core & ~weak_tail), weak_tail=weak_tail)
    summaries = {}
    for name, mask in regions.items():
        summaries[name] = dict(sample_count=int(mask.sum()),
            density_global=maximum(global_residual[0],mask), reaction_global=maximum(global_residual[1],mask),
            density_local=maximum(local_residual[0],mask), reaction_local=maximum(local_residual[1],mask),
            density_fd_uncertainty_global=maximum(derivative_uncertainty[0]/scales[0],mask),
            reaction_fd_uncertainty_global=maximum(derivative_uncertainty[1]/scales[1],mask),
            density_fd_uncertainty_local=maximum(derivative_uncertainty[0]/local_scale[0],mask),
            reaction_fd_uncertainty_local=maximum(derivative_uncertainty[1]/local_scale[1],mask))
        if np.any(mask):
            summaries[name]['density_local_p50_p95_p99'] = np.quantile(local_residual[0,mask],[.5,.95,.99]).tolist()
            summaries[name]['reaction_local_p50_p95_p99'] = np.quantile(local_residual[1,mask],[.5,.95,.99]).tolist()
    direct_returned = direct_eos(arrays['returned_muB'], arrays['returned_muK'], arrays['returned_T'],
                                 common.PHYSICS['B_one_forth'])
    eos_comparison = {key: maximum(direct_returned[key]-arrays['returned_'+key])/
                     maximum(arrays['returned_'+key]) for key in ('nB','nK','P','h','a')}
    eos_comparison['nK_local_above_1e-8_fraction'] = maximum(
        (direct_returned['nK']-arrays['returned_nK'])/np.maximum(np.abs(direct_returned['nK']),1e-8*direct_returned['nK'][0]))
    returned_gamma = direct_rate(arrays['returned_muB'],arrays['returned_muK'],arrays['returned_T'])
    returned_invD = direct_invD(arrays['returned_muB'],arrays['returned_T'])
    eos_comparison['Gamma_relative'] = maximum(returned_gamma/arrays['returned_Gamma_K']-1)
    eos_comparison['invD_relative'] = maximum(returned_invD/arrays['returned_invD_K']-1)
    rate_table = curve.rate(values[0])
    fraction_table = curve.fraction(values[0])
    terms_n = inverse_diffusion*(np.abs(meta['jB']*fields['a'])+np.abs(fields['jK']))
    termscale_n = np.abs(residual[0])/np.maximum(terms_n,np.abs(derivatives[0]))
    worst = {}
    for name, relative in [('density_local',local_residual[0]),('reaction_local',local_residual[1]),
                           ('density_global',global_residual[0]),('reaction_global',global_residual[1])]:
        k=int(np.argmax(relative))
        worst[name]=dict(index=k,x_m=x[k]*const.MeV_m,a_fraction=fields['a'][k]/meta['a_0plus'],
             muK_over_2piT=fields['muK'][k]/(2*np.pi*meta['T']),
             interval_width_m=meta['compact_scale']*const.MeV_m*
                 np.log((1-curve.knots[intervals[k]])/(1-curve.knots[intervals[k]+1])),
             derivative_n=float(derivatives[0,k]),rhs_n=float(rhs_n[k]),
             derivative_j=float(derivatives[1,k]),rhs_j=float(rhs_j[k]),
             density_term_normalized=float(termscale_n[k]),
             fraction_table_relative=float(fraction_table[k]/fields['a'][k]-1),
             rate_table_relative=float(rate_table[k]/direct_gamma[k]-1))
    # Compare actual returned values with the same captured curve mapped by
    # the audit's fully converged inverse; this quantifies the inversion change.
    pp=PPoly(curve.coefficients,curve.knots)
    reconstructed=curve.fields(pp(arrays['returned_s_coord']).T)
    profile_reconstruction={key:maximum(reconstructed[key]-arrays['returned_'+key])/
                            maximum(arrays['returned_'+key]) for key in ('nK','muK','muB','jK')}
    rhs_table_n=inverse_diffusion*(meta['jB']*fraction_table-fields['jK'])
    conservation = dict(pressure=maximum(fields['P']/meta['pressure_upstream']-1),
                        temperature=maximum(fields['T']/meta['T']-1),
                        baryon_flux_returned=maximum(arrays['returned_u']*direct_returned['nB']/meta['jB']-1),
                        neutrality=maximum(fields['charge']/fields['nB']))
    # This analytic derivative of captured J_K is an extra independent check
    # against FD, not the primary ODE derivative and not a RHS evaluation.
    dc = curve.coefficients[:-1]*np.arange(3,0,-1)[:,None,None]
    delta = fractions*curve.widths[intervals]
    dpoly = ((dc[0,intervals]*delta[:,None]+dc[1,intervals])*delta[:,None]+dc[2,intervals])
    dj_analytic = dpoly[:,1]*meta['current_scale']*(1-s)/meta['compact_scale']
    summary = dict(meta, samples=len(s), intervals=len(curve.widths),
                   region_definitions=dict(core='a/a_0plus >= 0.01', weak_tail='muK <= 2*pi*T',
                       local_denominator='max(abs(independent derivative), abs(direct RHS), 1e-14 * max(abs(direct RHS)))'),
                   residuals=summaries, eos_and_microphysics=eos_comparison, conservation=conservation,
                   derivative_current_vs_polynomial_global=maximum((derivatives[1]-dj_analytic)/scales[1]),
                   rate_table_vs_direct_global=maximum((rate_table-direct_gamma)/scales[1]),
                   rate_table_vs_direct_local=maximum((rate_table[direct_gamma>0]-direct_gamma[direct_gamma>0])/direct_gamma[direct_gamma>0]),
                   fraction_table_vs_direct_local=maximum((fraction_table[fields['a']>0]-fields['a'][fields['a']>0])/fields['a'][fields['a']>0]),
                   raw_polynomial_domain=dict(minimum_r_fraction=float(np.min(values[0])),
                        maximum_r_fraction=float(np.max(values[0])),negative_r_samples=int(np.sum(values[0]<0)),
                        above_interface_samples=int(np.sum(values[0]>1)),
                        maximum_sampled_nK_increase_over_interface=float(np.max(np.diff(fields['nK']))/arrays['returned_nK'][0]),
                        maximum_composition_fraction_with_positive_derivative=(float(np.max(fields['a'][derivatives[0]>0]))/meta['a_0plus'] if np.any(derivatives[0]>0) else None)),
                   worst_points=worst, returned_profile_reconstruction_global=profile_reconstruction,
                   density_term_normalized_max=maximum(termscale_n),
                   density_local_with_table_fraction_max=maximum((derivatives[0]-rhs_table_n)/
                         np.maximum(np.maximum(np.abs(derivatives[0]),np.abs(rhs_table_n)),LOCAL_DENOMINATOR_FLOOR*scales[0])),
                   sign_counts=dict(density_derivative_positive=int(np.sum(derivatives[0]>0)),
                                    density_rhs_positive=int(np.sum(rhs_n>0)),
                                    current_derivative_positive=int(np.sum(derivatives[1]>0))),
                   derivative_uncertainty_methods='seven-point step 0.04 interval versus seven-point half-step and five-point same-step',
                   derivative_primary='seven-point centered differences of independently evaluated nK and captured J_K, off nodes')
    np.savez_compressed(OUTPUT/(identity+'-residuals.npz'), x_m=x*const.MeV_m,
        nK=fields['nK'], a=fields['a'], muK=fields['muK'], jK=fields['jK'],
        dnK_dx=derivatives[0], dJK_dx=derivatives[1], rhs_n=rhs_n, rhs_j=rhs_j,
        residual_n=residual[0], residual_j=residual[1],
        global_n=global_residual[0], global_j=global_residual[1],
        local_n=local_residual[0], local_j=local_residual[1],
        uncertainty_global_n=derivative_uncertainty[0]/scales[0],
        uncertainty_global_j=derivative_uncertainty[1]/scales[1],
        uncertainty_local_n=derivative_uncertainty[0]/local_scale[0],
        uncertainty_local_j=derivative_uncertainty[1]/local_scale[1],
        density_term_normalized=termscale_n, core=core, weak_tail=weak_tail,
        gamma_direct=direct_gamma, gamma_table=rate_table)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-captures', action='store_true')
    parser.add_argument('--only')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    selected = [task for task in tasks() if args.only is None or task['id']==args.only]
    rows=[]
    for task in selected:
        if not args.reuse_captures:
            capture(task)
        row=analyze(task['id'])
        rows.append(row)
        print(json.dumps(dict(id=task['id'], residuals=row['residuals'], conservation=row['conservation'])),flush=True)
        (OUTPUT/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    provenance=dict(source_sha256=hashlib.sha256((ROOT/'RMFsolver/phase_velocity.py').read_bytes()).hexdigest(),
                    samples=sum(row['samples'] for row in rows), profiles=len(rows),
                    constants=dict(MeV_m=const.MeV_m, G_Fermi=const.G_Fermi,
                                   Cabibbo_angle_rad=const.Cabibbo_angle_rad),
                    fd_step=FD_STEP, off_node_fractions=OFF_NODE_FRACTIONS.tolist())
    (OUTPUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')


if __name__=='__main__':
    main()
