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

## 6. MSE 2.86401 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

## 7. MSE 2.86687 · 7 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2*exp(-abs(wrap(theta-m-pi))/s2)`

## 8. MSE 2.87285 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2 + q*tanh((wrap(theta-m)/s)**2)) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2 + q*tanh((wrap(theta-m-pi)/s)**2))`

## 9. MSE 2.87384 · 7 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2/(1+(wrap(theta-m-pi)/s2)**2)`

## 10. MSE 2.87426 · 5 parameters · 1 equation(s)

`b + a1/(1+(wrap(theta-m)/s)**2) + a2/(1+(wrap(theta-m-pi)/s)**2)`

**Family:** Double Lorentzian orientation tuning

This family claims the neuron is tuned by two Lorentzian peaks pi apart with a common width but possibly different heights, implying orientation rather than direction selectivity if the peaks are similar. The fitted values are broadly plausible, with low baseline, strong modulation, and a narrow width of about 0.125 rad, but a1 and a2 are nearly equal so m and m+pi are nearly degenerate, and its held-out error is slightly worse than the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of orientation drive.
- `a1`: Peak response gain above baseline at the preferred orientation m.
- `a2`: Peak response gain above baseline at the opposite orientation m+pi.
- `m`: Preferred orientation, the angle of maximum tuning for the first peak.
- `s`: Shared Lorentzian tuning width, controlling sharpness and heavy tails of both peaks.

## 11. MSE 2.88217 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p - l*abs(wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p - l*abs(wrap(theta-m-pi)/s))`

## 12. MSE 2.89961 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*((wrap(theta-m)*(1+q1*tanh(wrap(theta-m)/s1)))/s1)**2) + a2*exp(-0.5*((wrap(theta-m-pi)*(1+q2*tanh(wrap(theta-m-pi)/s2)))/s2)**2)`

## 13. MSE 2.90085 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2)`

## 14. MSE 2.90955 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(d)))**2)`

## 15. MSE 2.91391 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p*(1+k*tanh(wrap(theta-m)/s1)))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p*(1+k*tanh(wrap(theta-m-pi)/s2))))`

## 16. MSE 2.91392 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/s2))))**p)`

## 17. MSE 2.91431 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)**3)))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2)+c2*tanh(wrap(theta-m-pi)/s2)**3)))**p2)`

## 18. MSE 2.91455 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`

## 19. MSE 2.91512 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k*sin(wrap(theta-m)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k*sin(wrap(theta-m-pi)))))**p)`

## 20. MSE 2.91521 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p)`

## 21. MSE 2.91648 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1*(1+k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)**3))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2*(1+k2*tanh(wrap(theta-m-pi)/s2)+c2*tanh(wrap(theta-m-pi)/s2)**3)))`

## 22. MSE 2.92406 · 11 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)**3)))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2)+c2*tanh(wrap(theta-m-pi)/s2)**3)))**p)`

## 23. MSE 2.92432 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k*tanh(wrap(theta-m-pi)/s2))))**p)`

## 24. MSE 2.92439 · 11 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)*abs(tanh(wrap(theta-m)/s1)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2)+c2*tanh(wrap(theta-m-pi)/s2)*abs(tanh(wrap(theta-m-pi)/s2)))))**p)`

## 25. MSE 2.92469 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)**3)))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-d)/(s2*(1+k2*tanh(wrap(theta-m-pi-d)/s2)+c2*tanh(wrap(theta-m-pi-d)/s2)**3)))**p)`

## 26. MSE 2.92493 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)**3)))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2)+c2*tanh(wrap(theta-m-pi)/s2)**3)))**p2)`

## 27. MSE 2.92841 · 10 parameters · 1 equation(s)

`b + a1/(1+abs(wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**p1) + a2/(1+abs(wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**p2)`

## 28. MSE 2.94096 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p*(1+k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)**3))) + a2*exp(-0.5*abs(wrap(theta-m-pi-d)/s2)**(p*(1+k2*tanh(wrap(theta-m-pi-d)/s2)+c2*tanh(wrap(theta-m-pi-d)/s2)**3)))`

## 29. MSE 2.95003 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p) + a3*exp(-0.5*abs(wrap(theta-m)/s1)**2) + a4*exp(-0.5*abs(wrap(theta-m-pi)/s2)**2)`

## 30. MSE 2.95618 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p) + a2*exp(-0.5*((wrap(theta-m)+q*abs(wrap(theta-m)))/s2)**2)`

**Family:** Asymmetric super-Gaussian plus Gaussian

This family claims orientation tuning is a baseline plus a flat-topped super-Gaussian peak and a second skewed Gaussian skirt sharing the same preferred orientation, allowing plateau shape and asymmetry. The fit is biologically implausible and degenerate, with p near 8 implying an unrealistic flat top, q near zero removing asymmetry, similar s1 and s2 making the two components indistinguishable, and a high baseline relative to amplitudes, yielding worse held-out error than the double-Gaussian baseline.

- `m`: Preferred orientation, the center angle of tuning.
- `b`: Baseline or spontaneous firing rate in the absence of orientation drive.
- `a1`: Peak gain or amplitude of the main super-Gaussian component above baseline.
- `a2`: Peak gain or amplitude of the secondary Gaussian skirt component, degenerate with a1 because both share the same center.
- `s1`: Tuning width of the main component, degenerate with s2 and p in shaping the overall peak.
- `s2`: Tuning width of the secondary Gaussian component, degenerate with s1 because the widths are similar and centers coincide.
- `p`: Exponent controlling peak shape, with values above 2 giving a flat top and steep flanks.
- `q`: Asymmetry or skew parameter that stretches one side of the secondary Gaussian relative to the other.

## 31. MSE 2.95978 · 12 parameters · 1 equation(s)

`b + a1*((1-f)*exp(-0.5*abs(wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**p1) + f*exp(-0.5*(wrap(theta-m)/(s1*hr))**2)) + a2*((1-f)*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**p2) + f*exp(-0.5*(wrap(theta-m-pi)/(s2*hr))**2))`

## 32. MSE 2.96077 · 6 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**2) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**2)`

## 33. MSE 2.98455 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(-d)))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(d)))**2)`

## 34. MSE 2.98467 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s2)**2)`

**Family:** Asymmetric double-Gaussian orientation tuning

This family claims a neuron has two independent Gaussian tuning bumps pi apart, allowing asymmetric or direction-selective responses to opposite orientations. The fitted values are biologically implausible and degenerate, with a very high baseline (2.90) exceeding the modulations and extremely broad widths (s1=1.18, s2=1.63 rad) that overlap heavily and trade off against baseline and amplitude, implying almost untuned cells.

- `m`: Preferred orientation, the angle of the primary response peak.
- `b`: Baseline or spontaneous firing rate in the absence of orientation tuning.
- `a1`: Peak gain or amplitude of the response at the preferred orientation.
- `a2`: Peak gain or amplitude of the response at the opposite, anti-preferred orientation pi radians away.
- `s1`: Tuning width, the Gaussian standard deviation around the preferred orientation.
- `s2`: Tuning width, the Gaussian standard deviation around the opposite orientation.

## 35. MSE 2.98585 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s+d))**2)`

## 36. MSE 2.99600 · 7 parameters · 1 equation(s)

`b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w*exp(-0.5*(wrap(theta-m)/(s*r))**2)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w*exp(-0.5*(wrap(theta-m-pi)/(s*r))**2))`

## 37. MSE 2.99789 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*r))**2)`

**Family:** Asymmetric double-Gaussian with opposite peak

This family claims the neuron has a primary orientation-tuned Gaussian peak plus a second, independently scaled Gaussian peak exactly 180 degrees opposite on a flat baseline. The fit is biologically implausible and degenerate, with a negative baseline and the opposite peak larger and about 5.4x broader than the primary peak so a2, r and b trade off as a near-constant pedestal, and held-out error worse than the double-Gaussian baseline.

- `m`: Preferred orientation, the location of the primary tuning peak.
- `b`: Baseline or spontaneous firing rate offset.
- `a1`: Peak gain/amplitude of the primary Gaussian above baseline.
- `a2`: Peak gain/amplitude of the secondary Gaussian opposite the preferred orientation.
- `s`: Tuning width (standard deviation) of the primary Gaussian.
- `r`: Width ratio of the secondary Gaussian relative to the primary, giving width s*r.

## 38. MSE 3.00214 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**2)`

## 39. MSE 3.00262 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**p1) + a1*r/(1+(wrap(theta-m)/(s1*w*(1+q1*tanh(wrap(theta-m)/(s1*w)))))**2) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**p2) + a2*r/(1+(wrap(theta-m-pi)/(s2*w*(1+q2*tanh(wrap(theta-m-pi)/(s2*w)))))**2)`

## 40. MSE 3.01070 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s1*(1+q1*tanh(wrap(theta-m)/s1))))**2) + a1h*exp(-0.5*(wrap(theta-m)/(s1*k1*(1+q1*tanh(wrap(theta-m)/s1))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**2) + a2h*exp(-0.5*(wrap(theta-m-pi)/(s2*k2*(1+q2*tanh(wrap(theta-m-pi)/s2))))**2)`

