# Symbolic checks of the audit's identities

The following exact Wolfram Language input was evaluated with the Wolfram app during this audit. It checks algebra, not the physical applicability of a first-order entropy current at an interface.

```wolfram
ClearAll[t,s,u,q,muB,muK,nB,nK,nuK,jB,e,
         muB0minus,muB0plus,muK0plus,a0plus];
{
 FullSimplify[
  t*(s*u+q/t-muK*nuK/t)
   -((t*s+muB*nB+muK*nK)*u+q
      -muB*nB*u-muK*(nK*u+nuK))],
 FullSimplify[
  ((e-muB0plus*jB-muK0plus*jB)/t
     -(e-muB0minus*jB)/t)/jB
    /. muB0minus->muB0plus+a0plus*muK0plus],
 Simplify[D[nK[x]/nB[x],x]]
}
```

Returned:

```text
{0,
 ((-1+a0plus)*muK0plus)/t,
 (-(nK[x]*nB'[x])+nB[x]*nK'[x])/nB[x]^2}
```

Here `nuK` is the diffusive part of the K current, `e` is the conserved total energy current in the second expression (not the energy density), and `q` is its nonadvective energy contribution. The first result verifies the identity for the entropy current. The second verifies the negative isothermal jump after imposing the code's bulk-Gibbs ceiling. The third verifies the density-gradient term missing from the saved profile-integral definition.

An independent review challenged the entropy argument. Upstream pure neutron matter has only one independent particle composition, but the chemical potential conjugate to the transported neutron is still the upstream neutron chemical potential; the lack of separately defined upstream baryon and K chemical potentials does not remove the jump. A charge current vanishes in the neutral setup. A rescue requires an explicitly different endpoint/energy/entropy closure, not just the assertion that the microscopic interface is out of equilibrium.

The primary reference for the first-order charge-diffusion contribution is [Monnai and Hirano, Appendix A](https://arxiv.org/pdf/1003.3087). Applying that contribution to the particular manuscript interface is the audit's conditional inference. The full analytical-integral verification inputs are in [the analytical audit](../analytic/REPORT.md).
