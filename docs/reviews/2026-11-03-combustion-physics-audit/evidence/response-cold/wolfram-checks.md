# Wolfram verification, 2026-11-03

The context-discovery tool returned an internal server error. The Wolfram Language evaluator was available and returned the following algebraic checks successfully. Symbols below are disposable calculator placeholders, not proposed changes to the manuscript notation.

## Integrable endpoint and tail derivative

Input:

```wolfram
Assuming[c>0 && d>0 && T>0 && t>0,
 {Integrate[(1/d)*t^(-5/3)*(2*c*t), {t,0,T}],
  FullSimplify[D[(Sqrt[(j*a)^2+4*b]-j*a)/2,j],
   Assumptions -> {a>0,b>0,j>0}]}]
```

Returned:

```text
{6*c*T^(1/3)/d,
 a*(-1 + a*j/Sqrt[4*b+a^2*j^2])/2}
```

The first result verifies the leading integral if the density drop is `c*T^2` and inverse diffusion is `d*T^(5/3)`. The second verifies the strictly negative flux derivative of the positive tail eigenvalue when `a=da/dr at infinity` and `b=dGamma_K/dr at infinity` are positive. The evaluator also emitted its harmless undefined-global-symbol warning for `T`, while returning both expressions.

## Fixed-density flavor pressure

Input:

```wolfram
Assuming[nf > 0,
 FullSimplify[Normal[Series[
  ((Pi^2 nf)^(1/3)-Pi^2 t^2/(3 (Pi^2 nf)^(1/3)))^4/(4 Pi^2)
  +((Pi^2 nf)^(1/3)-Pi^2 t^2/(3 (Pi^2 nf)^(1/3)))^2 t^2/2
  +7 Pi^2 t^4/60, {t,0,2}]]]]
```

Returned:

```text
nf^(4/3)*Pi^(2/3)/4 + nf^(2/3)*Pi^(4/3)*t^2/6
```

The thermal coefficient is positive. Summing the three neutral flavor densities and differentiating their zero-temperature pressure with respect to positive `nK` gives a positive composition derivative, establishing the negative `dnK/d(T^2)` used in the endpoint argument for `0<a(0+)<1`.
