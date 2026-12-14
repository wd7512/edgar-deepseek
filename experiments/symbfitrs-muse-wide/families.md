# Equation families

## Accuracy and complexity front

- MSE 2.83680, score 28.4380, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m2)-1))`
- MSE 2.85215, score 28.5815, 6 parameters: `b + A*tanh((a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/A)`
- MSE 2.85272, score 28.5772, 5 parameters: `b + a1*exp(k*(cos(theta-m)-1)) + a2*exp(k*(-cos(theta-m)-1))`

## 1. MSE 2.83680 · 7 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m2)-1))`

## 2. MSE 2.84982 · 7 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s)**p) + a2*exp(-(abs(wrap(theta-m-pi-d))/s)**p)`

## 3. MSE 2.85005 · 8 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s)**p) + a2*exp(-(abs(wrap(theta-m-pi-d))/s)**p) + a3*exp(-(abs(wrap(theta-m-pi-d/2))/s)**p)`

## 4. MSE 2.85215 · 6 parameters · 1 equation(s)

`b + A*tanh((a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/A)`

## 5. MSE 2.85272 · 5 parameters · 1 equation(s)

`b + a1*exp(k*(cos(theta-m)-1)) + a2*exp(k*(-cos(theta-m)-1))`

**Family:** Double von Mises with shared concentration

This family claims the neuron has two von Mises lobes exactly 180 degrees apart with a shared width and different heights on a constant baseline. The fitted a1≈a2, large k≈19.5, and negligible improvement over the double-Gaussian baseline suggest a pi-periodic orientation-tuned rather than direction-selective cell with very narrow tuning, making m degenerate modulo pi and the equal-width assumption biologically restrictive.

- `b`: Baseline spontaneous firing rate when no orientation drives the cell.
- `a1`: Peak firing-rate increase above baseline at the preferred direction m.
- `a2`: Peak firing-rate increase above baseline at the opposite direction m+pi, indexing direction selectivity.
- `m`: Preferred orientation/direction angle in radians.
- `k`: Von Mises concentration controlling tuning sharpness, with larger k giving narrower peaks.

## 6. MSE 2.85288 · 6 parameters · 1 equation(s)

`b + A*(1-exp(-(a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/A))`

## 7. MSE 2.85509 · 7 parameters · 1 equation(s)

`b + a1/(1+(abs(wrap(theta-m))/s)**p) + a2/(1+(abs(wrap(theta-m-pi-d))/s)**p)`

## 8. MSE 2.85841 · 6 parameters · 1 equation(s)

`b + A*(a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(A + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))`

## 9. MSE 2.85931 · 5 parameters · 1 equation(s)

`b + a1*((1+cos(theta-m))/2)**n + a2*((1-cos(theta-m))/2)**n`

**Family:** Double cosine-power tuning

The family claims the neuron has two cosine-power lobes pi apart with a common width, with direction selectivity expressed by unequal a1 and a2. The fitted a1 near a2 implies almost no direction selectivity and a m to m+pi swap degeneracy, while n=36.4 implies implausibly narrow tuning and, with essentially no held-out improvement over baseline, likely overfitting or parameter degeneracy.

- `b`: Baseline or spontaneous firing rate when the stimulus is far from both peaks.
- `a1`: Peak evoked gain above baseline at the preferred direction m.
- `a2`: Peak evoked gain above baseline at the opposite direction m+pi.
- `m`: Preferred orientation or direction angle of the tuning peak.
- `n`: Shared sharpness exponent controlling tuning width, with larger values giving narrower peaks.

## 10. MSE 2.85960 · 6 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s)**p) + a2*exp(-(abs(wrap(theta-m-pi))/s)**p)`

**Family:** Double generalized Gaussian (super-Gaussian) pi-periodic tuning

This family claims the neuron has two similarly shaped generalized-Gaussian peaks separated by pi at preferred and opposite orientations, with direction selectivity encoded only by unequal amplitudes a1 versus a2. The fit is biologically implausible because p near 5 implies an unnaturally flat-topped sharp-edged profile, s is broad, and a large baseline with nearly equal amplitudes gives weak modulation and no held-out improvement over the double-Gaussian baseline, with s-p and baseline-amplitude trade-offs indicating degeneracy.

- `b`: Baseline or spontaneous firing rate far from the preferred and opposite orientations.
- `a1`: Peak response gain above baseline at the preferred orientation m.
- `a2`: Peak response gain above baseline at the opposite orientation m+pi, encoding direction selectivity relative to a1.
- `m`: Preferred orientation or direction of the main peak.
- `s`: Tuning width scale shared by both peaks.
- `p`: Shape exponent controlling peak flatness and sharpness, with p=2 Gaussian and larger p super-Gaussian.

## 11. MSE 2.86023 · 6 parameters · 1 equation(s)

`b + a1*(1+tanh(wrap(theta-m)/s))*(1-tanh(wrap(theta-m)/s))/4 + a2*(1+tanh(wrap(theta-m-pi-d)/s))*(1-tanh(wrap(theta-m-pi-d)/s))/4`

## 12. MSE 2.86037 · 7 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**p)`

## 13. MSE 2.86138 · 8 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p1) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**p2)`

## 14. MSE 2.86397 · 7 parameters · 1 equation(s)

`b + A*tanh((a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/A) + c*tanh((a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/A)**3`

## 15. MSE 2.86401 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

## 16. MSE 2.86625 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+q*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+q*tanh(wrap(theta-m-pi)/s)))`

## 17. MSE 2.86687 · 7 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2*exp(-abs(wrap(theta-m-pi))/s2)`

## 18. MSE 2.86857 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p2)`

## 19. MSE 2.87157 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+r*tanh(abs(wrap(theta-m)/s)))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+r*tanh(abs(wrap(theta-m-pi)/s))))`

## 20. MSE 2.87285 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2 + q*tanh((wrap(theta-m)/s)**2)) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2 + q*tanh((wrap(theta-m-pi)/s)**2))`

## 21. MSE 2.87384 · 7 parameters · 1 equation(s)

`b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2/(1+(wrap(theta-m-pi)/s2)**2)`

## 22. MSE 2.87426 · 5 parameters · 1 equation(s)

`b + a1/(1+(wrap(theta-m)/s)**2) + a2/(1+(wrap(theta-m-pi)/s)**2)`

**Family:** Double Lorentzian orientation tuning

This family claims the neuron is tuned by two Lorentzian peaks pi apart with a common width but possibly different heights, implying orientation rather than direction selectivity if the peaks are similar. The fitted values are broadly plausible, with low baseline, strong modulation, and a narrow width of about 0.125 rad, but a1 and a2 are nearly equal so m and m+pi are nearly degenerate, and its held-out error is slightly worse than the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of orientation drive.
- `a1`: Peak response gain above baseline at the preferred orientation m.
- `a2`: Peak response gain above baseline at the opposite orientation m+pi.
- `m`: Preferred orientation, the angle of maximum tuning for the first peak.
- `s`: Shared Lorentzian tuning width, controlling sharpness and heavy tails of both peaks.

## 23. MSE 2.87954 · 6 parameters · 1 equation(s)

`b + a1*exp(-abs(wrap(theta-m))/s) + a2*exp(-abs(wrap(theta-m-pi-d))/s)`

## 24. MSE 2.88106 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k*tanh(abs(wrap(theta-m)/s)))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k*tanh(abs(wrap(theta-m-pi)/s))))`

## 25. MSE 2.88217 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p - l*abs(wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p - l*abs(wrap(theta-m-pi)/s))`

## 26. MSE 2.89050 · 9 parameters · 1 equation(s)

`b + a1/(1+(wrap(theta-m)/s1)**2)**p1 + a2/(1+(wrap(theta-m2)/s2)**2)**p2`

## 27. MSE 2.89961 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*((wrap(theta-m)*(1+q1*tanh(wrap(theta-m)/s1)))/s1)**2) + a2*exp(-0.5*((wrap(theta-m-pi)*(1+q2*tanh(wrap(theta-m-pi)/s2)))/s2)**2)`

**Family:** Tanh-skewed double Gaussian

The family claims each neuron has two independently wide and skewed Gaussian lobes pi apart, allowing asymmetric direction tuning beyond a symmetric double Gaussian. The fitted values are biologically implausible and degenerate, with a high baseline trading off against very broad lobes, a negative opposite amplitude, and strong skews, yielding worse held-out error than the simpler baseline.

- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak amplitude above baseline of the primary lobe at the preferred direction.
- `a2`: Peak amplitude above baseline of the opposite lobe pi radians from the preferred direction.
- `m`: Preferred orientation/direction angle of the primary lobe.
- `s1`: Tuning width of the primary lobe.
- `s2`: Tuning width of the opposite lobe.
- `q1`: Skewness of the primary lobe, asymmetrically warping its flanks via tanh.
- `q2`: Skewness of the opposite lobe, asymmetrically warping its flanks via tanh.

## 28. MSE 2.90085 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2)`

## 29. MSE 2.90955 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(d)))**2)`

**Family:** Asymmetric double-Gaussian orientation tuning

The family claims orientation tuning consists of two Gaussian lobes pi apart with independent amplitudes and widths, allowing an asymmetric response to opposite orientations. The fitted broad width (s=0.79 rad), high baseline (b=1.42 vs a1=3.47), and wider opposite lobe (exp(d)=1.47) suggest weak orientation selectivity and a b-s-a degeneracy, making the mean fit biologically questionable and no better than baseline on held-out data.

- `m`: Preferred orientation: angular location of the primary response peak.
- `b`: Baseline or spontaneous firing rate in the absence of oriented stimulation.
- `a1`: Peak gain above baseline at the preferred orientation.
- `a2`: Peak gain above baseline at the opposite orientation, pi radians away.
- `s`: Tuning width (Gaussian sigma) of the primary lobe.
- `d`: Log width ratio setting the opposite lobe's width as s*exp(d) relative to the primary lobe.

## 30. MSE 2.91391 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p*(1+k*tanh(wrap(theta-m)/s1)))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p*(1+k*tanh(wrap(theta-m-pi)/s2))))`

## 31. MSE 2.91392 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/s2))))**p)`

## 32. MSE 2.91431 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)**3)))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2)+c2*tanh(wrap(theta-m-pi)/s2)**3)))**p2)`

## 33. MSE 2.91455 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`

## 34. MSE 2.91491 · 7 parameters · 1 equation(s)

`b + a1*exp(-abs(wrap(theta-m))/s1) + a2*exp(-abs(wrap(theta-m2))/s2)`

## 35. MSE 2.91512 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k*sin(wrap(theta-m)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k*sin(wrap(theta-m-pi)))))**p)`

## 36. MSE 2.91521 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p)`

## 37. MSE 2.91648 · 12 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1*(1+k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)**3))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2*(1+k2*tanh(wrap(theta-m-pi)/s2)+c2*tanh(wrap(theta-m-pi)/s2)**3)))`

## 38. MSE 2.92406 · 11 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)**3)))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2)+c2*tanh(wrap(theta-m-pi)/s2)**3)))**p)`

## 39. MSE 2.92432 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k*tanh(wrap(theta-m-pi)/s2))))**p)`

## 40. MSE 2.92439 · 11 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1)+c1*tanh(wrap(theta-m)/s1)*abs(tanh(wrap(theta-m)/s1)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2)+c2*tanh(wrap(theta-m-pi)/s2)*abs(tanh(wrap(theta-m-pi)/s2)))))**p)`

