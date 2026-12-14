# Equation families

## Accuracy and complexity front

- MSE 2.82972, score 28.3872, 9 parameters: `b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`
- MSE 2.85922, score 28.6722, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*r))**p)`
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

## 2. MSE 2.85148 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m1)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m2)/s2)**p2)`

## 3. MSE 2.85805 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(wrap(theta-m1)-q1*sin(wrap(theta-m1)))-1)) + a2*exp(k2*(cos(wrap(theta-m2)-q2*sin(wrap(theta-m2)))-1))`

## 4. MSE 2.85922 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*r))**p)`

## 5. MSE 2.85925 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*r))**p2)`

## 6. MSE 2.85988 · 6 parameters · 1 equation(s)

`b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w*exp(-abs(wrap(theta-m))/s)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w*exp(-abs(wrap(theta-m-pi))/s))`

## 7. MSE 2.86050 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`

**Family:** skewed double-Gaussian

The family claims each neuron has two pi-periodic lobes with shared width and skew but different amplitudes, producing a direction-selective and asymmetric orientation tuning curve. The starting amplitudes and width are biologically plausible for visual cortex, but held-out error is essentially identical to the symmetric double-Gaussian baseline, suggesting k is near zero or degenerate with s and provides no plausible improvement.

- `b`: Baseline spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak response gain of the primary lobe at the preferred orientation.
- `a2`: Peak response gain of the secondary lobe at the opposite orientation, allowing direction selectivity.
- `m`: Preferred orientation, the center of the primary tuning lobe.
- `s`: Base tuning width, the geometric-mean Gaussian sigma of the flanks.
- `k`: Skewness controlling asymmetric broadening or narrowing of the flanks via side-dependent width.

## 8. MSE 2.86053 · 9 parameters · 1 equation(s)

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

## 9. MSE 2.86133 · 10 parameters · 1 equation(s)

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

## 10. MSE 2.86184 · 10 parameters · 1 equation(s)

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

## 11. MSE 2.86208 · 10 parameters · 1 equation(s)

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

## 12. MSE 2.86211 · 7 parameters · 1 equation(s)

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

## 13. MSE 2.86222 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m-d/2)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi+d/2)/s)**2)`

## 14. MSE 2.86223 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

**Family:** Asymmetric double generalized Gaussian

This family claims the neuron is direction-tuned with a dominant generalized-Gaussian lobe at its preferred orientation and a smaller antipodal lobe of identical width and shape, plus a baseline. The starting values are biologically plausible for a direction-selective cortical cell, but the held-out error is essentially identical to the p=2 double-Gaussian baseline, suggesting the extra shape parameter is degenerate with width and adds no predictive benefit.

- `b`: Baseline spontaneous firing rate in the absence of oriented stimulation.
- `a1`: Peak evoked gain at the preferred orientation and direction.
- `a2`: Peak evoked gain at the opposite, antipodal direction.
- `m`: Preferred orientation and direction of the dominant lobe.
- `s`: Tuning width shared by both lobes.
- `p`: Shape exponent controlling Gaussian versus boxier or cuspier tuning, with p=2 being Gaussian.

## 15. MSE 2.86280 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k*tanh(wrap(theta-m-pi)/s)))`

## 16. MSE 2.86308 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/s2))))**p)`

## 17. MSE 2.86313 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1)/(1+abs(tanh(wrap(theta-m)/s1))))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2)/(1+abs(tanh(wrap(theta-m-pi)/s2))))))**p)`

## 18. MSE 2.86320 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/(0.7*s1)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/(0.7*s2)))))**p)`

## 19. MSE 2.86391 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1)**3)))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2)**3)))**p2)`

## 20. MSE 2.86418 · 9 parameters · 1 equation(s)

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

## 21. MSE 2.86576 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1+q*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2+q*tanh(wrap(theta-m-pi)/s2)))`

## 22. MSE 2.86584 · 8 parameters · 1 equation(s)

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

## 23. MSE 2.86599 · 6 parameters · 1 equation(s)

`b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w/(1+(wrap(theta-m)/s)**2)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w/(1+(wrap(theta-m-pi)/s)**2))`

## 24. MSE 2.86613 · 8 parameters · 1 equation(s)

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

## 25. MSE 2.86621 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/sqrt(s*s+u*u))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/sqrt(s*s+v*v))**2)`

## 26. MSE 2.86702 · 7 parameters · 1 equation(s)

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

## 27. MSE 2.86860 · 8 parameters · 1 equation(s)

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

## 28. MSE 2.86939 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**p)`

**Family:** Skewed double generalized Gaussian

The family claims each neuron has two opposite orientation peaks with independent amplitudes but shared width, shape, and flank skew. Starting values are biologically plausible for V1, but s, p, and k are partly degenerate width/shape parameters and the model does not improve held-out error over the double-Gaussian baseline, suggesting overparameterization.

- `m`: Preferred orientation, the angle of the primary response peak.
- `b`: Baseline or spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak gain or amplitude of the primary peak at orientation m.
- `a2`: Peak gain or amplitude of the secondary peak at the opposite orientation m+pi.
- `s`: Base tuning width, setting the scale of falloff from each peak.
- `p`: Shape exponent controlling peakiness versus flat-toppedness and tail heaviness, with p=2 being Gaussian.
- `k`: Asymmetry or skew, making one flank of each peak broader than the other.

## 29. MSE 2.87075 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p2)`

**Family:** Shared-width asymmetric double generalized Gaussian

The family claims a direction-selective neuron has two generalized-Gaussian lobes exactly pi apart with independent heights and shapes but a common width and baseline. The starting values are biologically plausible, but s trades off with p1/p2 and the amplitudes, and held-out error slightly worse than the double-Gaussian baseline suggests the extra shape freedom is degenerate and unsupported.

- `b`: Baseline spontaneous firing rate in the absence of a stimulus.
- `a1`: Peak evoked gain of the primary preferred-direction lobe.
- `a2`: Peak evoked gain of the secondary opposite-direction lobe.
- `m`: Preferred orientation/direction at the center of the primary lobe.
- `s`: Shared tuning width scale for both lobes.
- `p1`: Shape exponent controlling the peakedness of the primary lobe, with 2 being Gaussian.
- `p2`: Shape exponent controlling the peakedness of the secondary lobe, with 2 being Gaussian.

## 30. MSE 2.87229 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**((p1*(1-tanh(wrap(theta-m)/s1))+p2*(1+tanh(wrap(theta-m)/s1)))/2)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**((p1*(1-tanh(wrap(theta-m-pi)/s2))+p2*(1+tanh(wrap(theta-m-pi)/s2)))/2))`

## 31. MSE 2.87287 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi-d)/s)**2)`

## 32. MSE 2.88262 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2 - q*(wrap(theta-m)/s)**4) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2 - q*(wrap(theta-m-pi)/s)**4)`

## 33. MSE 2.88616 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m1)/s)**2) + a2*exp(-0.5*(wrap(theta-m2)/s)**2)`

## 34. MSE 2.89159 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*r))**2)`

**Family:** Double-Gaussian with opposite (anti-preferred) peak

The family claims tuning is the sum of two wrapped Gaussians pi apart with independent heights but linked centers and widths, plus a baseline. Starting values are biologically plausible (narrow s=0.3 rad, a1>>a2, low b) but s and r are degenerate through their product and r is unidentifiable when a2 is small, and held-out MSE 2.89 is slightly worse than the 2.86 double-Gaussian baseline, suggesting no genuine improvement.

- `m`: Preferred orientation/direction of the main peak.
- `b`: Baseline spontaneous firing rate in the absence of stimulus.
- `a1`: Peak response amplitude (gain) at the preferred orientation.
- `a2`: Peak response amplitude at the opposite orientation, theta+pi, indexing orientation versus direction selectivity.
- `s`: Tuning width (Gaussian sigma) of the main peak.
- `r`: Ratio of the opposite peak's width to the main peak's width, so its sigma is s*r.

## 35. MSE 2.89316 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s+ds))**2)`

**Family:** Asymmetric direction-selective double-Gaussian

This family claims the neuron has two Gaussian tuning bumps separated by pi radians with independent amplitudes and widths, allowing direction selectivity on top of orientation tuning. The starting values are biologically plausible for a direction-selective cell with a strong preferred peak and weak opposite peak, but ds is degenerate with a2 when the opposite peak is small and held-out error slightly worse than the symmetric double-Gaussian baseline suggests the extra asymmetry is not supported.

- `m`: Preferred orientation (or direction) at which the main Gaussian peak is centered.
- `b`: Baseline spontaneous firing rate in the absence of a stimulus.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite orientation, pi radians away.
- `s`: Tuning width (standard deviation) of the main preferred-orientation Gaussian.
- `ds`: Difference in tuning width between the opposite and preferred Gaussians, so the opposite width is s+ds.

## 36. MSE 2.89504 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s2)**2)`

**Family:** Double-Gaussian orientation tuning

This family claims the neuron has two Gaussian tuning bumps exactly 180 degrees apart with independent heights and widths, allowing asymmetric orientation rather than direction tuning. The starting values (a1 much larger than a2, s about 0.3 rad, low b) are biologically plausible for a strongly orientation-selective V1 cell, though a2/s2 and a1/s1 are degenerate when the opposite peak is weak and held-out error is no better than the double-Gaussian baseline.

- `m`: Preferred orientation, the angle of the main tuning peak.
- `b`: Baseline spontaneous firing rate in the absence of an oriented stimulus.
- `a1`: Peak evoked gain/amplitude at the preferred orientation.
- `a2`: Peak evoked gain at the opposite anti-preferred orientation, m+pi.
- `s1`: Tuning width (Gaussian sigma) of the preferred peak.
- `s2`: Tuning width (Gaussian sigma) of the opposite peak.

## 37. MSE 2.89781 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs((wrap(theta-m)-c1*s1*tanh(wrap(theta-m)/s1))/s1)**p) + a2*exp(-0.5*abs((wrap(theta-m-pi)-c2*s2*tanh(wrap(theta-m-pi)/s2))/s2)**p)`

## 38. MSE 2.89904 · 11 parameters · 1 equation(s)

`b + a1*exp(-abs(wrap(theta-m1)/s1)**(p1+q1*(0.5+0.5*tanh(wrap(theta-m1)/(0.1*s1))))) + a2*exp(-abs(wrap(theta-m2)/s2)**(p2+q2*(0.5+0.5*tanh(wrap(theta-m2)/(0.1*s2)))))`

## 39. MSE 2.90077 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(d)))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(-d)))**2)`

**Family:** Asymmetric double-Gaussian with opposite peaks

This family claims the neuron has two Gaussian peaks exactly pi apart with different amplitudes and inversely linked widths, implying a strongly direction-selective primary response with a weaker opposite response. Starting values are biologically plausible for a direction-selective cell, but s and d are degenerate (only s*exp(d) and s*exp(-d) are identifiable, with an m to m+pi, a1/a2 swap symmetry), and the held-out MSE of 2.90077 being worse than the 2.86027 double-Gaussian baseline suggests this extra asymmetry does not generalize.

- `m`: Preferred orientation/direction of the primary peak.
- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak gain above baseline at the primary preferred orientation m.
- `a2`: Peak gain above baseline at the opposite orientation m+pi.
- `s`: Geometric-mean tuning width (sigma) of the two peaks.
- `d`: Log width asymmetry, where positive d widens the primary peak and narrows the opposite peak.

## 40. MSE 2.90634 · 10 parameters · 1 equation(s)

`b + a1*(exp(-0.5*abs(wrap(theta-m)/s1)**p) + f*(1+abs(wrap(theta-m)/(s1*k))**p)**(-q)) + a2*(exp(-0.5*abs(wrap(theta-m-pi)/s2)**p) + f*(1+abs(wrap(theta-m-pi)/(s2*k))**p)**(-q))`

