# Equation families

## Accuracy and complexity front

- MSE 2.85272, score 28.5772, 5 parameters: `b + a1*exp(k*(cos(theta-m)-1)) + a2*exp(k*(-cos(theta-m)-1))`

## 1. MSE 2.85272 · 5 parameters · 1 equation(s)

`b + a1*exp(k*(cos(theta-m)-1)) + a2*exp(k*(-cos(theta-m)-1))`

**Family:** Double von Mises with shared concentration

This family claims the neuron has two von Mises lobes exactly 180 degrees apart with a shared width and different heights on a constant baseline. The fitted a1≈a2, large k≈19.5, and negligible improvement over the double-Gaussian baseline suggest a pi-periodic orientation-tuned rather than direction-selective cell with very narrow tuning, making m degenerate modulo pi and the equal-width assumption biologically restrictive.

- `b`: Baseline spontaneous firing rate when no orientation drives the cell.
- `a1`: Peak firing-rate increase above baseline at the preferred direction m.
- `a2`: Peak firing-rate increase above baseline at the opposite direction m+pi, indexing direction selectivity.
- `m`: Preferred orientation/direction angle in radians.
- `k`: Von Mises concentration controlling tuning sharpness, with larger k giving narrower peaks.

## 2. MSE 2.85931 · 5 parameters · 1 equation(s)

`b + a1*((1+cos(theta-m))/2)**n + a2*((1-cos(theta-m))/2)**n`

**Family:** Double cosine-power tuning

The family claims the neuron has two cosine-power lobes pi apart with a common width, with direction selectivity expressed by unequal a1 and a2. The fitted a1 near a2 implies almost no direction selectivity and a m to m+pi swap degeneracy, while n=36.4 implies implausibly narrow tuning and, with essentially no held-out improvement over baseline, likely overfitting or parameter degeneracy.

- `b`: Baseline or spontaneous firing rate when the stimulus is far from both peaks.
- `a1`: Peak evoked gain above baseline at the preferred direction m.
- `a2`: Peak evoked gain above baseline at the opposite direction m+pi.
- `m`: Preferred orientation or direction angle of the tuning peak.
- `n`: Shared sharpness exponent controlling tuning width, with larger values giving narrower peaks.

## 3. MSE 2.85960 · 6 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s)**p) + a2*exp(-(abs(wrap(theta-m-pi))/s)**p)`

**Family:** Double generalized Gaussian (super-Gaussian) pi-periodic tuning

This family claims the neuron has two similarly shaped generalized-Gaussian peaks separated by pi at preferred and opposite orientations, with direction selectivity encoded only by unequal amplitudes a1 versus a2. The fit is biologically implausible because p near 5 implies an unnaturally flat-topped sharp-edged profile, s is broad, and a large baseline with nearly equal amplitudes gives weak modulation and no held-out improvement over the double-Gaussian baseline, with s-p and baseline-amplitude trade-offs indicating degeneracy.

- `b`: Baseline or spontaneous firing rate far from the preferred and opposite orientations.
- `a1`: Peak response gain above baseline at the preferred orientation m.
- `a2`: Peak response gain above baseline at the opposite orientation m+pi, encoding direction selectivity relative to a1.
- `m`: Preferred orientation or direction of the main peak.
- `s`: Tuning width scale shared by both peaks.
- `p`: Shape exponent controlling peak flatness and sharpness, with p=2 Gaussian and larger p super-Gaussian.

## 4. MSE 2.86037 · 7 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**p)`

## 5. MSE 2.86138 · 8 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p1) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**p2)`

## 6. MSE 2.86687 · 7 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2*exp(-abs(wrap(theta-m-pi))/s2)`

## 7. MSE 2.87384 · 7 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2/(1+(wrap(theta-m-pi)/s2)**2)`

## 8. MSE 2.87426 · 5 parameters · 1 equation(s)

`b + a1/(1+(wrap(theta-m)/s)**2) + a2/(1+(wrap(theta-m-pi)/s)**2)`

**Family:** Double Lorentzian orientation tuning

This family claims the neuron is tuned by two Lorentzian peaks pi apart with a common width but possibly different heights, implying orientation rather than direction selectivity if the peaks are similar. The fitted values are broadly plausible, with low baseline, strong modulation, and a narrow width of about 0.125 rad, but a1 and a2 are nearly equal so m and m+pi are nearly degenerate, and its held-out error is slightly worse than the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of orientation drive.
- `a1`: Peak response gain above baseline at the preferred orientation m.
- `a2`: Peak response gain above baseline at the opposite orientation m+pi.
- `m`: Preferred orientation, the angle of maximum tuning for the first peak.
- `s`: Shared Lorentzian tuning width, controlling sharpness and heavy tails of both peaks.

## 9. MSE 2.89961 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*((wrap(theta-m)*(1+q1*tanh(wrap(theta-m)/s1)))/s1)**2) + a2*exp(-0.5*((wrap(theta-m-pi)*(1+q2*tanh(wrap(theta-m-pi)/s2)))/s2)**2)`

## 10. MSE 2.90085 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2)`

## 11. MSE 2.90955 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(d)))**2)`

## 12. MSE 2.91391 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p*(1+k*tanh(wrap(theta-m)/s1)))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p*(1+k*tanh(wrap(theta-m-pi)/s2))))`

## 13. MSE 2.91392 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/s2))))**p)`

## 14. MSE 2.91455 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`

## 15. MSE 2.91512 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k*sin(wrap(theta-m)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k*sin(wrap(theta-m-pi)))))**p)`

## 16. MSE 2.91521 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p)`

## 17. MSE 2.92432 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k*tanh(wrap(theta-m-pi)/s2))))**p)`

## 18. MSE 2.95003 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p) + a3*exp(-0.5*abs(wrap(theta-m)/s1)**2) + a4*exp(-0.5*abs(wrap(theta-m-pi)/s2)**2)`

## 19. MSE 2.95618 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p) + a2*exp(-0.5*((wrap(theta-m)+q*abs(wrap(theta-m)))/s2)**2)`

## 20. MSE 2.96077 · 6 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**2) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**2)`

## 21. MSE 2.98455 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(-d)))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(d)))**2)`

## 22. MSE 2.98467 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s2)**2)`

## 23. MSE 2.98585 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s+d))**2)`

## 24. MSE 2.99789 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*r))**2)`

## 25. MSE 3.00214 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**2)`

## 26. MSE 3.01070 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**2) + a1h*exp(-0.5*(wrap(theta-m)/(s1*k1*(1+q1*tanh(wrap(theta-m)/s1))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**2) + a2h*exp(-0.5*(wrap(theta-m-pi)/(s2*k2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**2)`

## 27. MSE 3.02390 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**p2)`

## 28. MSE 3.11346 · 6 parameters · 1 equation(s)

`b + a1*exp(-(wrap(theta-m)/(s*(1+q*tanh(wrap(theta-m)/s))))**2) + a2*exp(-(wrap(theta-m-pi)/(s*(1+q*tanh(wrap(theta-m-pi)/s))))**2)`

**Family:** Tanh-warped skewed double Gaussian

This family claims the neuron has two pi-opposite, asymmetrically skewed Gaussian tuning peaks with different gains. The fitted mean is partly plausible for orientation tuning, but q=1.36 makes the width factor cross zero and s and q trade off, and held-out error worse than the double-Gaussian baseline suggests overfitting rather than a real biological skew.

- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak evoked gain above baseline at the preferred orientation m.
- `a2`: Peak evoked gain above baseline at the opposite orientation m+pi.
- `m`: Preferred orientation in radians, the centre of the primary peak.
- `s`: Base tuning width scale in radians, degenerate with q in setting the effective flank widths.
- `q`: Skewness controlling asymmetric widening or narrowing of the flanks via tanh warping, degenerate with s.

## 29. MSE 3.11616 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2/(1+(wrap(theta-m)/s2)**2)`

## 30. MSE 3.13639 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2*exp(-0.5*(wrap(theta-m)/s2)**2)`

**Family:** Double-Gaussian tuning curve with shared preferred orientation

This family claims a neuron is tuned to a single preferred orientation via a narrow peak superimposed on a broader pedestal above baseline. The fitted mean is biologically implausible, with a huge baseline (~38) cancelled by large negative amplitudes to form a dip rather than a peak and an overly broad component trading off with baseline, and it generalizes worse than baseline.

- `m`: Preferred orientation, the center angle of tuning.
- `b`: Baseline or spontaneous firing rate far from the preferred orientation.
- `a1`: Peak gain of the narrow Gaussian component at the preferred orientation.
- `a2`: Peak gain of the broad Gaussian component at the preferred orientation, degenerate with b when s2 is large.
- `s1`: Tuning width (sigma) of the narrow component.
- `s2`: Tuning width (sigma) of the broad component, degenerate with b and a2 when very large.

## 31. MSE 3.27955 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*((wrap(theta-m)+q*abs(wrap(theta-m)))/s1)**2) + a2*exp(-0.5*((wrap(theta-m)+q*abs(wrap(theta-m)))/s2)**2)`

## 32. MSE 3.50123 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*((wrap(theta-m)+q1*abs(wrap(theta-m)))/s1)**2) + a2*exp(-0.5*((wrap(theta-m)+q2*abs(wrap(theta-m)))/s2)**2)`

## 33. MSE 4646.75049 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**2 - c1*tanh((wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**2)) + a2*exp(-0.5*(wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**2 - c2*tanh((wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**2))`

