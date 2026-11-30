# Full analytical versus full numerical, xi = 0

Compare the validated full-analytical cold-interface curves with the nonrelativistic numerical grid used above.
The analytical interface has T(0+) = 0; the numerical interface has T(0+) = 0.1 MeV, as stated in the legend.
The analytical curves use xi = 0, the linear ramp, as every manuscript comparison does (user, 2026-11-03). They are rescaled exactly from the reusable xi cache (`26-10-26/xi_fit/cached-xi-plus0.npy`), so no EOS or BVP calculation runs here.
Only these two methods are shown, at 50, 100, 200, 500, 1000, 2000 and 5000 m/s.
The numerical 5000 m/s curve uses the separately resolved outer bracket strip, not extrapolation of the lower-speed grid.
Colored bands connect matching-speed contours over their shared angular coverage; they show method differences, not statistical uncertainty.
The existing manuscript PDF filenames are overwritten, including `Contour-diff-meth-0.1-band.pdf`.
