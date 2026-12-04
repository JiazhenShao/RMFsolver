"""Toy 1D reaction-diffusion front with the Niebergal-Ouyed-Jaikumar (2010) rate structure.

phi = n_s / n_s(final).  Their nonleptonic rate Gamma_5 ~ p_F(s)^2 ~ n_s^(2/3) at fixed
Delta mu (cold fuel, Delta mu^3 term), so  dphi/dt = (3/t_b) phi^(2/3) (1 - phi),
switched off below the s-quark Fermi-momentum cutoff p_Fs >~ 0.1 MeV
(phi_thr = (0.1/300)^3).  t_b = time to burn from ~0 to 1.
D = 0.1 cm^2/s (their Eq. 8 at T = 10 MeV).  Explicit diffusion, forward Euler,
dt = min(0.2 dx^2 / D, t_b/50); the no-cutoff demo adds their 0.3 dx/c advective CFL.
Measures the front speed vs grid spacing dx.
"""
import sys
import numpy as np

C_LIGHT = 2.998e10  # cm/s
D = 0.1             # cm^2/s
T_B = 2.7e-10       # s, burn time estimated from their Eq. (17) at mu ~ 300-400 MeV
PHI_THR = (0.1 / 300.0) ** 3


def run(dx, n_cells=400, t_end_tb=60.0, cutoff=True, light_cfl=False, level=0.5):
    dt = min(0.2 * dx * dx / D, T_B / 50.0)
    if light_cfl:
        dt = min(dt, 0.3 * dx / C_LIGHT)
    phi = np.zeros(n_cells)
    phi[:5] = 1.0  # SQM seed
    t, t_end = 0.0, t_end_tb * T_B
    times, fronts = [], []
    nsteps = int(t_end / dt)
    rec_every = max(1, nsteps // 400)
    for k in range(nsteps):
        lap = np.empty_like(phi)
        lap[1:-1] = phi[2:] - 2 * phi[1:-1] + phi[:-2]
        lap[0] = phi[1] - phi[0]
        lap[-1] = phi[-2] - phi[-1]
        src = (3.0 / T_B) * np.cbrt(phi) ** 2 * (1.0 - phi)
        if cutoff:
            src = np.where(phi > PHI_THR, src, 0.0)
        phi = np.clip(phi + dt * (D * lap / dx**2 + src), 0.0, 1.0)
        t += dt
        if k % rec_every == 0:
            idx = np.nonzero(phi > level)[0]
            fronts.append((idx[-1] + 0.5) * dx if idx.size else 0.0)
            times.append(t)
            if idx.size and idx[-1] > 0.8 * n_cells:
                break
    times, fronts = np.array(times), np.array(fronts)
    half = len(times) // 2
    v = np.polyfit(times[half:], fronts[half:], 1)[0]
    return v, dt


if __name__ == "__main__":
    l_phys = np.sqrt(D * T_B)
    print(f"physical RD length sqrt(D t_b) = {l_phys:.2e} cm ; sqrt(D/t_b) = {np.sqrt(D/T_B)/100:.0f} m/s")
    for dx in [0.05, 0.0125, 1e-3, 1e-4, 1e-5, 4e-6, 2e-6, 1e-6, 5e-7]:
        n = 400 if dx > 1e-4 else 6000
        v, dt = run(dx, n_cells=n)
        print(f"dx = {dx:8.1e} cm  (dx/l = {dx/l_phys:8.1e})  v = {v/100:10.3e} m/s = {v/C_LIGHT:8.1e} c", flush=True)
    v, dt = run(0.05, n_cells=400, t_end_tb=0.2, cutoff=False, light_cfl=True, level=1e-6)
    print(f"no cutoff, dx = 0.05 cm: phi=1e-6 edge moves at {v/C_LIGHT:.2f} c  (one cell per step = {0.05/dt/C_LIGHT:.2f} c)")
