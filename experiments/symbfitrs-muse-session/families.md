# Equation families

## Accuracy and complexity front

- MSE 2.82972, score 28.3872, 9 parameters: `b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`
- MSE 2.86050, score 28.6650, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`

## 1. MSE 2.82972 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`

## 2. MSE 2.86050 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`

**Family:** skewed double-Gaussian

The family claims each neuron has two pi-periodic lobes with shared width and skew but different amplitudes, producing a direction-selective and asymmetric orientation tuning curve. The starting amplitudes and width are biologically plausible for visual cortex, but held-out error is essentially identical to the symmetric double-Gaussian baseline, suggesting k is near zero or degenerate with s and provides no plausible improvement.

- `b`: Baseline spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak response gain of the primary lobe at the preferred orientation.
- `a2`: Peak response gain of the secondary lobe at the opposite orientation, allowing direction selectivity.
- `m`: Preferred orientation, the center of the primary tuning lobe.
- `s`: Base tuning width, the geometric-mean Gaussian sigma of the flanks.
- `k`: Skewness controlling asymmetric broadening or narrowing of the flanks via side-dependent width.

## 3. MSE 2.86053 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`

## 4. MSE 2.86133 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1+q1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2+q2*tanh(wrap(theta-m-pi)/s2)))`

## 5. MSE 2.86184 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2))))**p2)`

## 6. MSE 2.86208 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1*(1+k1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2*(1+k2*tanh(wrap(theta-m-pi)/s2)))`

## 7. MSE 2.86211 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/(2*s)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/(2*s)))))**p)`

## 8. MSE 2.86222 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m-d/2)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi+d/2)/s)**2)`

## 9. MSE 2.86223 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

**Family:** Asymmetric double generalized Gaussian

This family claims the neuron is direction-tuned with a dominant generalized-Gaussian lobe at its preferred orientation and a smaller antipodal lobe of identical width and shape, plus a baseline. The starting values are biologically plausible for a direction-selective cortical cell, but the held-out error is essentially identical to the p=2 double-Gaussian baseline, suggesting the extra shape parameter is degenerate with width and adds no predictive benefit.

- `b`: Baseline spontaneous firing rate in the absence of oriented stimulation.
- `a1`: Peak evoked gain at the preferred orientation and direction.
- `a2`: Peak evoked gain at the opposite, antipodal direction.
- `m`: Preferred orientation and direction of the dominant lobe.
- `s`: Tuning width shared by both lobes.
- `p`: Shape exponent controlling Gaussian versus boxier or cuspier tuning, with p=2 being Gaussian.

## 10. MSE 2.86280 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k*tanh(wrap(theta-m-pi)/s)))`

## 11. MSE 2.86308 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/s2))))**p)`

## 12. MSE 2.86320 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/(0.7*s1)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/(0.7*s2)))))**p)`

## 13. MSE 2.86418 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(wrap(theta-m)/s))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(wrap(theta-m-pi)/s))))**p2)`

## 14. MSE 2.86576 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1+q*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2+q*tanh(wrap(theta-m-pi)/s2)))`

## 15. MSE 2.86584 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+q1*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+q2*tanh(wrap(theta-m-pi)/s)))`

## 16. MSE 2.86613 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2)`

## 17. MSE 2.86702 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+k*tanh(wrap(theta-m-pi)/s)))`

## 18. MSE 2.86860 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(wrap(theta-m-pi)/s))))**p)`

## 19. MSE 2.86939 · 7 parameters · 1 equation(s)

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

## 20. MSE 2.87075 · 7 parameters · 1 equation(s)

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

## 21. MSE 2.87287 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi-d)/s)**2)`

## 22. MSE 2.88616 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m1)/s)**2) + a2*exp(-0.5*(wrap(theta-m2)/s)**2)`

## 23. MSE 2.89159 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*r))**2)`

**Family:** Double-Gaussian with opposite (anti-preferred) peak

The family claims tuning is the sum of two wrapped Gaussians pi apart with independent heights but linked centers and widths, plus a baseline. Starting values are biologically plausible (narrow s=0.3 rad, a1>>a2, low b) but s and r are degenerate through their product and r is unidentifiable when a2 is small, and held-out MSE 2.89 is slightly worse than the 2.86 double-Gaussian baseline, suggesting no genuine improvement.

- `m`: Preferred orientation/direction of the main peak.
- `b`: Baseline spontaneous firing rate in the absence of stimulus.
- `a1`: Peak response amplitude (gain) at the preferred orientation.
- `a2`: Peak response amplitude at the opposite orientation, theta+pi, indexing orientation versus direction selectivity.
- `s`: Tuning width (Gaussian sigma) of the main peak.
- `r`: Ratio of the opposite peak's width to the main peak's width, so its sigma is s*r.

## 24. MSE 2.89316 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s+ds))**2)`

**Family:** Asymmetric direction-selective double-Gaussian

This family claims the neuron has two Gaussian tuning bumps separated by pi radians with independent amplitudes and widths, allowing direction selectivity on top of orientation tuning. The starting values are biologically plausible for a direction-selective cell with a strong preferred peak and weak opposite peak, but ds is degenerate with a2 when the opposite peak is small and held-out error slightly worse than the symmetric double-Gaussian baseline suggests the extra asymmetry is not supported.

- `m`: Preferred orientation (or direction) at which the main Gaussian peak is centered.
- `b`: Baseline spontaneous firing rate in the absence of a stimulus.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite orientation, pi radians away.
- `s`: Tuning width (standard deviation) of the main preferred-orientation Gaussian.
- `ds`: Difference in tuning width between the opposite and preferred Gaussians, so the opposite width is s+ds.

## 25. MSE 2.89504 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s2)**2)`

**Family:** Double-Gaussian orientation tuning

This family claims the neuron has two Gaussian tuning bumps exactly 180 degrees apart with independent heights and widths, allowing asymmetric orientation rather than direction tuning. The starting values (a1 much larger than a2, s about 0.3 rad, low b) are biologically plausible for a strongly orientation-selective V1 cell, though a2/s2 and a1/s1 are degenerate when the opposite peak is weak and held-out error is no better than the double-Gaussian baseline.

- `m`: Preferred orientation, the angle of the main tuning peak.
- `b`: Baseline spontaneous firing rate in the absence of an oriented stimulus.
- `a1`: Peak evoked gain/amplitude at the preferred orientation.
- `a2`: Peak evoked gain at the opposite anti-preferred orientation, m+pi.
- `s1`: Tuning width (Gaussian sigma) of the preferred peak.
- `s2`: Tuning width (Gaussian sigma) of the opposite peak.

## 26. MSE 2.90077 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(d)))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(-d)))**2)`

**Family:** Asymmetric double-Gaussian with opposite peaks

This family claims the neuron has two Gaussian peaks exactly pi apart with different amplitudes and inversely linked widths, implying a strongly direction-selective primary response with a weaker opposite response. Starting values are biologically plausible for a direction-selective cell, but s and d are degenerate (only s*exp(d) and s*exp(-d) are identifiable, with an m to m+pi, a1/a2 swap symmetry), and the held-out MSE of 2.90077 being worse than the 2.86027 double-Gaussian baseline suggests this extra asymmetry does not generalize.

- `m`: Preferred orientation/direction of the primary peak.
- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak gain above baseline at the primary preferred orientation m.
- `a2`: Peak gain above baseline at the opposite orientation m+pi.
- `s`: Geometric-mean tuning width (sigma) of the two peaks.
- `d`: Log width asymmetry, where positive d widens the primary peak and narrows the opposite peak.

## 27. MSE 2.91172 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p)`

## 28. MSE 2.91438 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*((wrap(theta-m)/s1)**2)**(p/2)) + a2*exp(-0.5*((wrap(theta-m-pi)/s2)**2)**(p/2))`

## 29. MSE 2.91458 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1 + k1*(wrap(theta-m)/s1)**2)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2 + k2*(wrap(theta-m-pi)/s2)**2)**p)`

## 30. MSE 2.91837 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(d1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(d2*tanh(wrap(theta-m-pi)/s2))))**p)`

## 31. MSE 2.91920 · 11 parameters · 1 equation(s)

`b + a1*((1-f1)*exp(-0.5*abs(wrap(theta-m)/s1)**p) + f1*exp(-0.5*abs(wrap(theta-m)/(s1*k1))**p)) + a2*((1-f2)*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p) + f2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*k2))**p))`

## 32. MSE 2.92102 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p+e1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p+e2*tanh(wrap(theta-m-pi)/s2)))`

## 33. MSE 2.92251 · 10 parameters · 1 equation(s)

`b + a1*((1-f)*exp(-0.5*abs(wrap(theta-m)/s1)**p) + f*exp(-0.5*abs(wrap(theta-m)/(s1*k))**q)) + a2*((1-f)*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p) + f*exp(-0.5*abs(wrap(theta-m-pi)/(s2*k))**q))`

## 34. MSE 2.92564 · 9 parameters · 1 equation(s)

`b + a1*((1-f)*exp(-0.5*abs(wrap(theta-m)/s1)**p) + f/(1+0.5*abs(wrap(theta-m)/(s1*k))**p)) + a2*((1-f)*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p) + f/(1+0.5*abs(wrap(theta-m-pi)/(s2*k))**p))`

## 35. MSE 2.95346 · 9 parameters · 1 equation(s)

`b + a1*((1-f)*exp(-0.5*abs(wrap(theta-m)/s1)**p) + f*exp(-0.5*abs(wrap(theta-m)/(s1*k))**p)) + a2*((1-f)*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p) + f*exp(-0.5*abs(wrap(theta-m-pi)/(s2*k))**p))`

## 36. MSE 2.97708 · 12 parameters · 1 equation(s)

`b+a1*exp(-0.5*abs(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))*(1+v1*tanh(wrap(theta-m1)/s1))))**(2+d*(wrap(theta-m1)>=0)))+a2*exp(-0.5*abs(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))*(1+v2*tanh(wrap(theta-m2)/s2))))**(2+d*(wrap(theta-m2)>=0)))`

## 37. MSE 2.98525 · 11 parameters · 1 equation(s)

`b+a1*exp(-0.5*abs(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))))**p1)+a2*exp(-0.5*abs(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))))**p2)`

## 38. MSE 3.00054 · 12 parameters · 1 equation(s)

`b+a1*exp(-0.5*abs(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))*(1+v1*tanh(wrap(theta-m1)/s1))))**(2-d+2*d*(wrap(theta-m1)>=0)))+a2*exp(-0.5*abs(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))*(1+v2*tanh(wrap(theta-m2)/s2))))**(2-d+2*d*(wrap(theta-m2)>=0)))`

## 39. MSE 3.00061 · 12 parameters · 1 equation(s)

`b+a1*exp(-0.5*abs(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))*(1+v1*tanh(wrap(theta-m1)/s1))))**(2+d*tanh(wrap(theta-m1)/(0.1*s1))))+a2*exp(-0.5*abs(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))*(1+v2*tanh(wrap(theta-m2)/s2))))**(2+d*tanh(wrap(theta-m2)/(0.1*s2))))`

## 40. MSE 3.00397 · 12 parameters · 1 equation(s)

`b+a1*exp(-0.5*abs(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))*(1+v1*tanh(wrap(theta-m1)/s1))))**(2+d*tanh(wrap(theta-m1)/s1)))+a2*exp(-0.5*abs(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))*(1+v2*tanh(wrap(theta-m2)/s2))))**(2+d*tanh(wrap(theta-m2)/s2)))`

