# Algebra checked with Wolfram, November 5, 2026

The calculator symbols in this literal input are local placeholders. They do not change the manuscript notation.

```wolfram
{
 FullSimplify[Integrate[2 c t/(b t^(5/3)), {t, 0, temp}],
              Assumptions -> c>0 && b>0 && temp>0],
 Simplify[D[q[r,j]-j(1-a[r]),r] /.
          Derivative[1,0][q][r,j] -> gamma[r]/q[r,j]-j a'[r]],
 Simplify[-(gamma/q)/(qj-(1-a))],
 FullSimplify[-(gamma/q)/(qj-(1-a))>0,
              Assumptions -> gamma>0 && q>0 && qj<0 && 0<a<1]
}
```

Returned:

```text
{6*c*temp^(1/3)/b,
 gamma[r]/q[r,j],
 -(gamma/(q*(-1+a+qj))),
 True}
```

The first result verifies the integrable cold-endpoint scaling when the density drop is proportional to temperature squared and inverse diffusion is proportional to temperature to the power five thirds. The second checks cancellation of the two advective terms in the derivative of the interface mismatch. The last two verify the implicit flux derivative and its positive sign under the stated conditions. The comparison argument establishing the sign of the flux sensitivity, and the restriction to the physical massless branch, are explained in [the limit report](findings.md); they are not inferred from this algebra check alone.
