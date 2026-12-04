"""Resolved leading edge of the toy front: track the phi=1e-6 level with dx, dt far below the cutoff scales.
Cutoff growth rate r = 3/(t_b*THR^(1/3)); pulled-front estimate v = 2*sqrt(D*r)."""
import numpy as np
D, T_B = 0.1, 2.7e-10
for pcut in [0.1, 1.0]:
    THR = (pcut/300.0)**3
    r = 3.0/(T_B*THR**(1/3)); l = np.sqrt(D/r)
    print(f"p_cut={pcut} MeV: r={r:.2e}/s  sqrt(D/r)={l:.1e} cm  2sqrt(Dr)={2*np.sqrt(D*r)/100:.2e} m/s", flush=True)
    for dxf in [0.5, 0.25]:
        dx = dxf*l; dt = 0.2*dx*dx/D; n = 6000
        phi = np.zeros(n); phi[:20] = 1.0
        ts, xs = [], []
        nsteps = int(0.6*n*dx/(2*np.sqrt(D*r))/dt)
        for k in range(nsteps):
            lap = np.empty_like(phi)
            lap[1:-1] = phi[2:]-2*phi[1:-1]+phi[:-2]; lap[0] = 0.0; lap[-1] = phi[-2]-phi[-1]
            src = np.where(phi > THR, (3.0/T_B)*np.cbrt(phi)**2*(1.0-phi), 0.0)
            phi = np.clip(phi + dt*(D*lap/dx**2 + src), 0.0, 1.0); phi[:20] = 1.0
            if k % max(1, nsteps//200) == 0:
                i = np.nonzero(phi > 1e-6)[0]; ts.append(k*dt); xs.append(i[-1]*dx)
        ts, xs = np.array(ts), np.array(xs); h = len(ts)//2
        print(f"   dx={dxf}*sqrt(D/r): leading-edge v = {np.polyfit(ts[h:], xs[h:], 1)[0]/100:.2e} m/s", flush=True)
