"""Continuum-limit check of the toy front: refine dx and dt together (same model as ouyed_toy_front.py)."""
import numpy as np
D, T_B, THR = 0.1, 2.7e-10, (0.1/300.0)**3

def run(dx, dt_frac, n_cells=4000, t_end_tb=40.0):
    dt = min(0.2*dx*dx/D, T_B*dt_frac)
    phi = np.zeros(n_cells); phi[:20] = 1.0
    nsteps = int(t_end_tb*T_B/dt); rec = max(1, nsteps//300)
    ts, xs = [], []
    for k in range(nsteps):
        lap = np.empty_like(phi)
        lap[1:-1] = phi[2:]-2*phi[1:-1]+phi[:-2]; lap[0] = phi[1]-phi[0]; lap[-1] = phi[-2]-phi[-1]
        src = np.where(phi > THR, (3.0/T_B)*np.cbrt(phi)**2*(1.0-phi), 0.0)
        phi = np.clip(phi + dt*(D*lap/dx**2 + src), 0.0, 1.0)
        if k % rec == 0:
            i = np.nonzero(phi > 0.5)[0]; ts.append(k*dt); xs.append((i[-1]+0.5)*dx)
            if i[-1] > 0.8*n_cells: break
    ts, xs = np.array(ts), np.array(xs); h = len(ts)//2
    return np.polyfit(ts[h:], xs[h:], 1)[0]/100, len(ts)

for dx in [4e-6, 2e-6, 1e-6, 5e-7]:
    for f in [1/50, 1/500, 1/5000]:
        v, n = run(dx, f)
        print(f"dx={dx:.0e} cm  dt<=t_b*{f:.0e}:  v = {v:8.0f} m/s  ({n} samples)", flush=True)
