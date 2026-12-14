# Equation families

## Accuracy and complexity front

- MSE 2.82972, score 28.3872, 9 parameters: `b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`
- MSE 2.84599, score 28.5299, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-d)-1))`
- MSE 2.85988, score 28.6588, 6 parameters: `b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w*exp(-abs(wrap(theta-m))/s)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w*exp(-abs(wrap(theta-m-pi))/s))`

## 1. MSE 2.82972 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`

**Family:** Skewed double von Mises

This family claims the neuron has a dominant skewed von Mises tuning peak plus a weaker skewed secondary peak roughly opposite in direction, on a spontaneous baseline. The starting values are biologically plausible for a direction-selective cell, but skew, width, centre, amplitude and baseline parameters are partly degenerate and the negligible held-out gain over the symmetric double-Gaussian suggests overfitting rather than a real asymmetry.

- `b`: Baseline spontaneous firing rate when no orientation drives the cell.
- `a1`: Peak response amplitude or gain of the primary tuning component.
- `a2`: Peak response amplitude or gain of the weaker secondary tuning component.
- `m1`: Preferred orientation or direction of the primary component.
- `m2`: Preferred orientation or direction of the secondary component.
- `k1`: Concentration controlling the tuning width of the primary component, with larger values giving narrower tuning.
- `k2`: Concentration controlling the tuning width of the secondary component, with larger values giving narrower tuning.
- `q1`: Skewness or asymmetry of the primary tuning curve flanks.
- `q2`: Skewness or asymmetry of the secondary tuning curve flanks.

## 2. MSE 2.84599 · 7 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-d)-1))`

## 3. MSE 2.85148 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m1)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m2)/s2)**p2)`

## 4. MSE 2.85608 · 7 parameters · 1 equation(s)

`b + c*cos(theta-p) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

## 5. MSE 2.85733 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s+ds))**p)`

## 6. MSE 2.85782 · 7 parameters · 1 equation(s)

`b + c*cos(theta) + d*sin(theta) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

## 7. MSE 2.85797 · 8 parameters · 1 equation(s)

`b + c*cos(theta-p) + d*cos(2*(theta-p)) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

## 8. MSE 2.85805 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(wrap(theta-m1)-q1*sin(wrap(theta-m1)))-1)) + a2*exp(k2*(cos(wrap(theta-m2)-q2*sin(wrap(theta-m2)))-1))`

## 9. MSE 2.85905 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m2)/(s*(1+abs(r))))**p)`

## 10. MSE 2.85922 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*r))**p)`

## 11. MSE 2.85925 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*r))**p2)`

## 12. MSE 2.85928 · 7 parameters · 1 equation(s)

`b*exp(c*cos(theta-p)) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

## 13. MSE 2.85988 · 6 parameters · 1 equation(s)

`b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w*exp(-abs(wrap(theta-m))/s)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w*exp(-abs(wrap(theta-m-pi))/s))`

## 14. MSE 2.85995 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*exp(w)))**p)`

## 15. MSE 2.85999 · 8 parameters · 1 equation(s)

`b + c*cos(theta-m) + d*cos(2*(theta-m)) + e*sin(2*(theta-m)) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 16. MSE 2.86050 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`

**Family:** skewed double-Gaussian

The family claims each neuron has two pi-periodic lobes with shared width and skew but different amplitudes, producing a direction-selective and asymmetric orientation tuning curve. The starting amplitudes and width are biologically plausible for visual cortex, but held-out error is essentially identical to the symmetric double-Gaussian baseline, suggesting k is near zero or degenerate with s and provides no plausible improvement.

- `b`: Baseline spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak response gain of the primary lobe at the preferred orientation.
- `a2`: Peak response gain of the secondary lobe at the opposite orientation, allowing direction selectivity.
- `m`: Preferred orientation, the center of the primary tuning lobe.
- `s`: Base tuning width, the geometric-mean Gaussian sigma of the flanks.
- `k`: Skewness controlling asymmetric broadening or narrowing of the flanks via side-dependent width.

## 17. MSE 2.86053 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`

**Family:** Skewed double generalized-Gaussian

This family claims each neuron has two antipodal lobes pi apart, each independently wide and skewed with a shared non-Gaussian shape. It is biologically plausible in form, but held-out MSE is essentially identical to the double-Gaussian baseline (2.86053 vs 2.86027), suggesting s1/s2, k1/k2, and p are degenerate and overfit, and with fitted values unrecorded plausibility cannot be verified.

- `m`: Preferred orientation, the location of the primary tuning peak.
- `b`: Spontaneous firing rate or baseline response.
- `a1`: Peak gain or amplitude of the primary orientation lobe.
- `a2`: Peak gain or amplitude of the opposite, pi-shifted orientation lobe.
- `s1`: Tuning width of the primary lobe.
- `s2`: Tuning width of the opposite lobe.
- `p`: Shared exponent controlling tuning sharpness and peakedness, with p=2 being Gaussian.
- `k1`: Skewness or asymmetry of the primary lobe.
- `k2`: Skewness or asymmetry of the opposite lobe.

## 18. MSE 2.86133 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1+q1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2+q2*tanh(wrap(theta-m-pi)/s2)))`

**Family:** Asymmetric double generalized Gaussian

This family claims each neuron has a dominant tuned peak and a smaller opposite peak, each with independently flexible width, peakedness, and flank asymmetry on top of a spontaneous baseline. The starting values are biologically plausible, but the extra shape and skew parameters are highly degenerate and give no held-out improvement over a double Gaussian (2.86133 vs 2.86027), suggesting the fitted p and q values are likely unidentifiable rather than meaningful neural properties.

- `m`: Preferred orientation/direction of the primary peak.
- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak gain/amplitude of the primary tuned response above baseline.
- `a2`: Peak gain/amplitude of the secondary response pi radians opposite the primary peak.
- `s1`: Tuning width/scale of the primary peak, degenerate with a1 and p1 in setting its area and sharpness.
- `s2`: Tuning width/scale of the secondary peak, degenerate with a2 and p2 in setting its area and sharpness.
- `p1`: Shape exponent of the primary peak controlling peakedness versus flat-toppedness relative to a Gaussian, largely degenerate with s1 and a1.
- `p2`: Shape exponent of the secondary peak controlling peakedness versus flat-toppedness relative to a Gaussian, largely degenerate with s2 and a2.
- `q1`: Skew/asymmetry of the primary peak flanks, weakly identified and degenerate with m and s1.
- `q2`: Skew/asymmetry of the secondary peak flanks, weakly identified and degenerate with m and s2.

## 19. MSE 2.86184 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2))))**p2)`

**Family:** Double skewed generalized Gaussian

This family claims orientation tuning is pi-periodic with two independently skewed, non-Gaussian lobes whose widths, peak heights, flank exponents and asymmetries can all differ. The starting values are biologically plausible for a V1 neuron, but the held-out error is no better than the simpler double-Gaussian baseline, indicating the extra shape and skew parameters are largely degenerate and unsupported.

- `m`: Preferred orientation, the location of the primary tuning peak.
- `b`: Baseline or spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak gain or amplitude of the primary lobe at the preferred orientation.
- `a2`: Peak gain or amplitude of the opposite lobe half a cycle away.
- `s1`: Tuning width of the primary lobe.
- `s2`: Tuning width of the opposite lobe.
- `p1`: Flank exponent or sharpness of the primary lobe, with 2 being Gaussian.
- `p2`: Flank exponent or sharpness of the opposite lobe, with 2 being Gaussian.
- `k1`: Asymmetry or skew of the primary lobe, widening one flank and narrowing the other.
- `k2`: Asymmetry or skew of the opposite lobe, widening one flank and narrowing the other.

## 20. MSE 2.86208 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1*(1+k1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2*(1+k2*tanh(wrap(theta-m-pi)/s2)))`

**Family:** Skewed double generalized-Gaussian orientation tuning

The family claims an orientation-tuned neuron has two pi-periodic lobes, each a skewed generalized Gaussian that can be broader, sharper, or asymmetric independently. Starting values are biologically plausible, but with no held-out improvement over the double-Gaussian baseline and strong degeneracies between s, p, and k within each lobe, the extra shape and skew parameters appear unidentifiable and not supported by the data.

- `m`: Preferred orientation, the center angle of the primary tuning lobe.
- `b`: Baseline or spontaneous firing rate present at all orientations.
- `a1`: Peak gain or amplitude of the primary preferred-orientation lobe.
- `a2`: Peak gain or amplitude of the secondary lobe pi radians opposite the preferred orientation.
- `s1`: Tuning width or scale of the primary lobe.
- `s2`: Tuning width or scale of the secondary lobe.
- `p1`: Shape exponent of the primary lobe, controlling sharpness versus flat-toppedness relative to a Gaussian.
- `p2`: Shape exponent of the secondary lobe, controlling sharpness versus flat-toppedness relative to a Gaussian.
- `k1`: Skew or asymmetry of the primary lobe, making its flanks fall off unequally.
- `k2`: Skew or asymmetry of the secondary lobe, making its flanks fall off unequally.

## 21. MSE 2.86211 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/(2*s)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/(2*s)))))**p)`

**Family:** Skewed double generalized Gaussian

The family claims orientation tuning consists of two pi-separated generalized-Gaussian lobes of unequal height but shared width, shape, and flank skew. The starting values are biologically plausible for a direction-selective cell, but held-out error is no better than the double-Gaussian baseline and s/p and s/k are largely degenerate, so the extra shape and skew complexity is not supported.

- `m`: Preferred orientation, the center angle of the main tuning lobe.
- `b`: Baseline or spontaneous firing rate far from the preferred orientation.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite orientation, allowing direction selectivity.
- `s`: Base tuning width, controlling the overall sharpness of both lobes.
- `p`: Shape exponent controlling peakedness and flank falloff, with p=2 giving a Gaussian.
- `k`: Skew parameter making tuning width asymmetric between the two flanks of each lobe.

## 22. MSE 2.86222 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m-d/2)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi+d/2)/s)**2)`

## 23. MSE 2.86223 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

**Family:** Asymmetric double generalized Gaussian

This family claims the neuron is direction-tuned with a dominant generalized-Gaussian lobe at its preferred orientation and a smaller antipodal lobe of identical width and shape, plus a baseline. The starting values are biologically plausible for a direction-selective cortical cell, but the held-out error is essentially identical to the p=2 double-Gaussian baseline, suggesting the extra shape parameter is degenerate with width and adds no predictive benefit.

- `b`: Baseline spontaneous firing rate in the absence of oriented stimulation.
- `a1`: Peak evoked gain at the preferred orientation and direction.
- `a2`: Peak evoked gain at the opposite, antipodal direction.
- `m`: Preferred orientation and direction of the dominant lobe.
- `s`: Tuning width shared by both lobes.
- `p`: Shape exponent controlling Gaussian versus boxier or cuspier tuning, with p=2 being Gaussian.

## 24. MSE 2.86280 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k*tanh(wrap(theta-m-pi)/s)))`

## 25. MSE 2.86308 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/s2))))**p)`

**Family:** Skewed double super-Gaussian

This family claims each neuron has two pi-periodic lobes with super-Gaussian shape and potentially skewed flanks, sharing exponent and skew. Fitted values are implausible/degenerate: k~0 so skew is unused, s1~s2 and a2<<a1 with high baseline b>a1, and p~5.7 gives unnaturally flat-topped tuning, with no held-out improvement over the double-Gaussian.

- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak evoked gain/amplitude of the primary tuning lobe at the preferred orientation.
- `a2`: Peak evoked gain/amplitude of the opposite lobe, pi radians away.
- `m`: Preferred orientation, the peak of the primary lobe.
- `s1`: Width (sigma) of the primary tuning lobe.
- `s2`: Width (sigma) of the opposite tuning lobe.
- `p`: Shared exponent controlling lobe flatness/sharpness, with p=2 Gaussian and p>2 super-Gaussian.
- `k`: Skew/asymmetry parameter that stretches one flank and compresses the other via tanh warping.

## 26. MSE 2.86313 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1)/(1+abs(tanh(wrap(theta-m)/s1))))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2)/(1+abs(tanh(wrap(theta-m-pi)/s2))))))**p)`

## 27. MSE 2.86316 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+k1*tanh(3*wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+k2*tanh(3*wrap(theta-m-pi)/s)))`

## 28. MSE 2.86320 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/(0.7*s1)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/(0.7*s2)))))**p)`

**Family:** Skewed double super-Gaussian tuning

This family claims a neuron has two super-Gaussian lobes pi apart with independently adjustable amplitudes, widths and skews, allowing direction selectivity and non-Gaussian tuning. The widths are plausible but the high baseline relative to a2, the very boxy p near 6 trading off with s1, s2, b and a1, the near-zero k1 and k2, and held-out error slightly worse than the double-Gaussian baseline indicate degenerate overparameterization rather than a biologically compelling improvement.

- `b`: Baseline spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak response gain above baseline for the primary preferred-orientation lobe.
- `a2`: Peak response gain above baseline for the opposite-orientation lobe pi radians away.
- `m`: Preferred orientation, the center angle of the primary lobe.
- `s1`: Tuning width of the primary lobe.
- `s2`: Tuning width of the opposite lobe.
- `p`: Shared shape exponent controlling flatness of the peak and steepness of the flanks, with p=2 being Gaussian.
- `k1`: Asymmetry or skew of the primary lobe, making its two flanks have different widths.
- `k2`: Asymmetry or skew of the opposite lobe, making its two flanks have different widths.

## 29. MSE 2.86391 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1)**3)))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2)**3)))**p2)`

## 30. MSE 2.86418 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(wrap(theta-m)/s))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(wrap(theta-m-pi)/s))))**p2)`

**Family:** Skewed double generalized Gaussian

This family claims each neuron has two pi-opposite, independently skewed and shaped generalized-Gaussian lobes sharing a common width and center. Starting values are biologically plausible for V1, but with fitted values unrecorded, s is degenerate with p1/p2 and k1/k2, and held-out error slightly worse than the simpler double-Gaussian baseline suggests the extra skew/shape parameters do not capture real structure.

- `m`: Preferred orientation, the center of the primary tuning lobe.
- `b`: Baseline spontaneous firing rate far from preferred orientation.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite orientation, pi radians away.
- `s`: Shared base tuning width (sigma) of both lobes.
- `p1`: Shape exponent of the primary lobe, controlling peakedness versus boxiness (2 is Gaussian).
- `p2`: Shape exponent of the opposite lobe, controlling peakedness versus boxiness (2 is Gaussian).
- `k1`: Skew of the primary lobe, stretching one flank relative to the other.
- `k2`: Skew of the opposite lobe, stretching one flank relative to the other.

## 31. MSE 2.86576 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1+q*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2+q*tanh(wrap(theta-m-pi)/s2)))`

**Family:** Asymmetric double generalized-Gaussian direction tuning

The family claims a neuron has separate preferred and anti-preferred peaks, each with its own amplitude, width, and super-Gaussian shape, plus a common left-right asymmetry. Direction selectivity (a1=2.07 vs a2=0.84) and widths (~0.33 rad) are plausible, but the high baseline (1.89), very large exponents p1~7.0 and p2~6.0 implying implausibly boxy tuning, and s-p and a-b degeneracies are not, consistent with held-out MSE 2.866 being no better than the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate when no orientation drives the cell.
- `a1`: Peak gain above baseline at the preferred direction m.
- `a2`: Peak gain above baseline at the opposite direction m-pi, indexing direction selectivity.
- `m`: Preferred orientation/direction of maximal response.
- `s1`: Tuning width scale of the preferred peak.
- `s2`: Tuning width scale of the opposite peak.
- `p1`: Flank exponent controlling peakiness versus flat-topped super-Gaussian shape of the preferred peak.
- `p2`: Flank exponent controlling peakiness versus flat-topped super-Gaussian shape of the opposite peak.
- `q`: Shared asymmetry/skew parameter making left and right flanks have different exponents.

## 32. MSE 2.86584 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+q1*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+q2*tanh(wrap(theta-m-pi)/s)))`

**Family:** Asymmetric double generalized Gaussian

This family claims each neuron has a primary tuning lobe and a weaker opposite lobe pi radians away, each with its own amplitude and skew but sharing width and peakedness. The starting values are biologically plausible, but the extra skew parameters are degenerate with the shared exponent and width and do not improve held-out error over a double Gaussian, suggesting overfitting rather than a real asymmetry.

- `m`: Preferred orientation or direction of the primary tuning peak.
- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak evoked amplitude or gain of the primary tuning lobe.
- `a2`: Peak evoked amplitude or gain of the opposite lobe pi radians away.
- `s`: Shared tuning width scaling both lobes, degenerate with the exponent p.
- `p`: Shared exponent controlling peakedness and tail heaviness, with a value of two giving a Gaussian and trading off with s and the skew terms.
- `q1`: Skew or flank asymmetry of the primary lobe, degenerate with p and s.
- `q2`: Skew or flank asymmetry of the opposite lobe, degenerate with p and s.

## 33. MSE 2.86599 · 6 parameters · 1 equation(s)

`b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w/(1+(wrap(theta-m)/s)**2)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w/(1+(wrap(theta-m-pi)/s)**2))`

## 34. MSE 2.86613 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2)`

**Family:** Double generalized Gaussian two-lobe tuning curve

This family claims the neuron has two independent generalized-Gaussian lobes exactly pi apart, allowing asymmetric direction tuning with non-Gaussian peak shapes. The starting values are biologically plausible, but s and p are degenerate width-shape trade-offs, a1/a2/b can trade off especially if orientation is pi-periodic, and the held-out error is slightly worse than the simpler double-Gaussian baseline despite extra parameters.

- `m`: Preferred orientation, the angle of the primary tuning peak.
- `b`: Baseline or spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite orientation, m+pi.
- `s1`: Tuning width of the primary peak.
- `s2`: Tuning width of the opposite peak.
- `p1`: Shape exponent controlling sharpness and tail heaviness of the primary peak, with 2 being Gaussian.
- `p2`: Shape exponent controlling sharpness and tail heaviness of the opposite peak, with 2 being Gaussian.

## 35. MSE 2.86621 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/sqrt(s*s+u*u))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/sqrt(s*s+v*v))**2)`

## 36. MSE 2.86676 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m2)/(s*r))**p)`

## 37. MSE 2.86702 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+k*tanh(wrap(theta-m-pi)/s)))`

**Family:** Skewed double generalized Gaussian

This family claims each neuron has two pi-separated peaks of unequal height sharing a common width and a skewed, power-law flank shape controlled by p and k. Starting values are biologically plausible for a direction-selective cell, but held-out error is slightly worse than the symmetric double-Gaussian baseline and p, k, s and m are likely degenerate, so the added skew is not supported.

- `m`: Preferred orientation (and direction) of the main peak.
- `b`: Baseline spontaneous firing rate in the absence of a stimulus.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite orientation, pi away.
- `s`: Tuning width or bandwidth scaling the falloff from each peak.
- `p`: Flank exponent controlling sharpness/kurtosis, with p=2 giving a Gaussian.
- `k`: Skew/asymmetry parameter making left and right flanks fall off at different rates via tanh modulation.

## 38. MSE 2.86779 · 7 parameters · 1 equation(s)

`b + c*cos(theta-m) + d*sin(theta-m) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 39. MSE 2.86860 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(wrap(theta-m-pi)/s))))**p)`

**Family:** Asymmetric double generalized Gaussian

This family claims the neuron has a dominant skewed super-Gaussian lobe and a weaker skewed lobe pi away, sharing base width and exponent but with independent amplitudes and asymmetries. The starting values are biologically plausible for a narrowly tuned, somewhat direction-selective cell, but with no fitted values recorded and held-out error slightly worse than the double-Gaussian baseline, the extra skew and power parameters appear degenerate and unsupported.

- `m`: Preferred orientation of the primary response peak, in radians.
- `b`: Baseline or spontaneous firing rate when untuned.
- `a1`: Peak gain/amplitude of the primary orientation lobe.
- `a2`: Peak gain/amplitude of the weaker opposite lobe pi radians away.
- `s`: Base tuning width/sigma in radians, degenerate with p and k1/k2 in setting effective width.
- `p`: Generalized-Gaussian exponent controlling flat-top versus peaked shape and tail falloff, trading off with s.
- `k1`: Skewness of the primary lobe, widening one flank relative to the other, partially degenerate with s.
- `k2`: Skewness of the opposite lobe, widening one flank relative to the other, partially degenerate with s.

## 40. MSE 2.86866 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(0.5*wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(0.5*wrap(theta-m-pi)/s))))**p)`

