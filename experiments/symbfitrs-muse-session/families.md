# Equation families

## Accuracy and complexity front

- MSE 2.82972, score 28.3872, 9 parameters: `b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`
- MSE 2.86050, score 28.6650, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`

## 1. MSE 2.82972 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`

## 2. MSE 2.86050 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`

**Family:** Skewed double-Gaussian orientation tuning

This family claims the neuron has two pi-periodic lobes of possibly unequal height, each with asymmetric flanks whose widths are modulated by k. Although the starting values are biologically plausible, a held-out MSE of 2.86 versus about 0.003 for a plain double-Gaussian (its k=0 special case) indicates failed fitting with s-k and m-pi/a1-a2 degeneracies, so the fitted values are not biologically plausible.

- `b`: Baseline spontaneous firing rate in the absence of a stimulus.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite orientation, pi radians away.
- `m`: Preferred orientation, the center of the main tuning lobe.
- `s`: Base tuning width, the Gaussian sigma shared by both lobes.
- `k`: Skewness parameter that widens one flank and narrows the other through exp(k*tanh(...)).

## 3. MSE 2.86053 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`

## 4. MSE 2.86133 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1+q1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2+q2*tanh(wrap(theta-m-pi)/s2)))`

## 5. MSE 2.86184 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2))))**p2)`

**Family:** Asymmetric double generalized Gaussian

This family claims the neuron has a baseline plus two independently sized, shaped, and skewed peaks pi apart, i.e. potentially direction-selective orientation tuning with asymmetric flanks. It is not biologically plausible as fitted, because s, p, and k are strongly degenerate for each peak and the held-out MSE of 2.86 versus about 0.003 for a double-Gaussian baseline indicates a diverged, overparameterized fit.

- `m`: Preferred orientation, the center of the primary tuning peak in radians.
- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak gain above baseline at the preferred orientation.
- `a2`: Peak gain above baseline at the opposite orientation m+pi, allowing direction selectivity.
- `s1`: Tuning width or scale of the primary peak.
- `s2`: Tuning width or scale of the opposite peak.
- `p1`: Flank exponent or sharpness of the primary peak, with 2 being Gaussian.
- `p2`: Flank exponent or sharpness of the opposite peak, with 2 being Gaussian.
- `k1`: Skew or asymmetry of the primary peak, broadening one flank relative to the other.
- `k2`: Skew or asymmetry of the opposite peak, broadening one flank relative to the other.

## 6. MSE 2.86208 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1*(1+k1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2*(1+k2*tanh(wrap(theta-m-pi)/s2)))`

## 7. MSE 2.86211 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/(2*s)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/(2*s)))))**p)`

## 8. MSE 2.86223 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

**Family:** Double generalized Gaussian with shared width and shape

This family claims the neuron has two peaks exactly 180 degrees apart with identical width and shape but different heights, i.e. direction selectivity without width asymmetry. The starting values are biologically plausible, but the held-out MSE of 2.86 versus about 0.003 for a double-Gaussian baseline indicates a failed or degenerate fit, with amplitudes, baseline, width and exponent trading off against each other.

- `b`: Spontaneous baseline firing rate in the absence of a stimulus.
- `a1`: Peak evoked response amplitude or gain at the preferred direction m.
- `a2`: Peak evoked response amplitude at the opposite direction m+pi, indexing direction selectivity.
- `m`: Preferred orientation or direction angle of the neuron.
- `s`: Shared tuning width scale for both peaks.
- `p`: Shape exponent controlling whether tuning is Gaussian at p=2 or sharper, flatter, or more peaked.

## 9. MSE 2.86418 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(wrap(theta-m)/s))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(wrap(theta-m-pi)/s))))**p2)`

**Family:** Asymmetric double generalized Gaussian

This family claims an orientation-tuned neuron has two pi-separated lobes of unequal height, each independently skewed and non-Gaussian but sharing a base width. It is biologically implausible as fitted, with held-out MSE 2.86 versus about 0.003 for a simple double Gaussian and a1 not equal to a2 breaking pi-periodicity expected for orientation, while s, p1/p2 and k1/k2 are strongly degenerate in setting effective width and flank shape.

- `m`: Preferred orientation of the primary peak.
- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite orientation, pi away.
- `s`: Shared base tuning width scaling both lobes.
- `p1`: Shape exponent controlling peakedness and flank steepness of the primary lobe, with 2 being Gaussian.
- `p2`: Shape exponent controlling peakedness and flank steepness of the opposite lobe.
- `k1`: Skewness of the primary lobe, widening one flank and narrowing the other.
- `k2`: Skewness of the opposite lobe, widening one flank and narrowing the other.

## 10. MSE 2.86584 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+q1*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+q2*tanh(wrap(theta-m-pi)/s)))`

## 11. MSE 2.86613 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2)`

**Family:** Asymmetric double generalized Gaussian

This family claims the neuron has two pi-opposite tuning lobes sharing an orientation axis and baseline, but with independent amplitudes, widths, and shapes for preferred and anti-preferred orientations. The starting values are biologically plausible, but the huge held-out MSE versus a double-Gaussian baseline and unrecorded fits indicate a failed or implausible fit, with amplitude-width-exponent tradeoffs making s and p weakly identifiable.

- `m`: Preferred orientation of the primary tuning peak, modulo pi.
- `b`: Spontaneous baseline firing rate far from the preferred orientation.
- `a1`: Peak evoked amplitude above baseline at the preferred orientation.
- `a2`: Peak evoked amplitude above baseline at the opposite, anti-preferred orientation.
- `s1`: Tuning width or scale of the primary lobe.
- `s2`: Tuning width or scale of the opposite lobe.
- `p1`: Shape exponent of the primary lobe, with 2 being Gaussian, higher values flatter-topped, and lower values peakier with heavier tails.
- `p2`: Shape exponent of the opposite lobe, with 2 being Gaussian, higher values flatter-topped, and lower values peakier with heavier tails.

## 12. MSE 2.86702 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+k*tanh(wrap(theta-m-pi)/s)))`

**Family:** Skewed generalized double-Gaussian

The family claims neurons have asymmetric, non-Gaussian tuning with potentially different responses to opposite directions and skewed flanks. The starting values are biologically plausible, but the held-out MSE of 2.87 versus ~0.003 for a double-Gaussian baseline indicates degenerate, unstable fits that are not biologically plausible as fitted.

- `m`: Preferred orientation (and opposite direction at m+pi).
- `b`: Baseline spontaneous firing rate.
- `a1`: Peak evoked gain at the preferred orientation/direction.
- `a2`: Peak evoked gain at the opposite direction, allowing direction selectivity.
- `s`: Tuning width scale, degenerate with p in setting effective width.
- `p`: Generalized-Gaussian exponent controlling peakedness and flank falloff, degenerate with s and k.
- `k`: Skewness parameter making the two flanks asymmetric via tanh modulation of the exponent.

## 13. MSE 2.86860 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(wrap(theta-m-pi)/s))))**p)`

**Family:** Skewed double generalized Gaussian

This family claims each neuron has two pi-opposite generalized-Gaussian lobes with shared width and shape but independent amplitudes and flank skews. It is implausible as fitted, with held-out MSE 2.87 versus about 0.003 for a double-Gaussian baseline indicating failed or degenerate fitting, despite starting values being broadly physiological and a1/a2 implying direction rather than pure orientation tuning.

- `m`: Preferred orientation, the center of the primary lobe in radians.
- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak evoked amplitude of the primary lobe at m.
- `a2`: Peak evoked amplitude of the opposite lobe at m+pi, allowing direction selectivity.
- `s`: Shared base tuning width, sigma-like scale of both lobes, degenerate with p and k1/k2.
- `p`: Shared generalized-Gaussian exponent controlling peakedness and flank steepness, degenerate with s.
- `k1`: Skewness of the primary lobe, asymmetrically widening one flank and narrowing the other, degenerate with s.
- `k2`: Skewness of the opposite lobe, independently widening one flank and narrowing the other, degenerate with s.

## 14. MSE 2.86939 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**p)`

**Family:** Skewed double generalized Gaussian

This family claims the neuron has pi-periodic double lobes of possibly unequal height with a shared width and shape but skewed flanks. The held-out MSE of 2.87 versus ~0.003 for a double-Gaussian baseline indicates a failed, biologically implausible fit, likely worsened by s-p and k-s degeneracy.

- `m`: Preferred orientation of the main tuning peak in radians.
- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak evoked gain/amplitude of the main lobe at m.
- `a2`: Peak evoked gain/amplitude of the opposite lobe at m+pi, allowing direction selectivity.
- `s`: Base tuning width (sigma) shared by both lobes, degenerate with p in setting effective width.
- `p`: Exponent controlling peakedness and flank sharpness, degenerate with s.
- `k`: Skew/asymmetry parameter making the two flanks of each lobe have different widths.

## 15. MSE 2.87075 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p2)`

**Family:** Shared-width double generalized Gaussian

This family claims a neuron has two generalized-Gaussian bumps pi apart sharing center and width but differing in amplitude and shape, allowing direction selectivity and non-Gaussian tuning. The starting values are biologically plausible, but the held-out MSE of 2.87 versus ~0.003 for a double-Gaussian baseline indicates a failed or degenerate fit, likely from s-p1-p2 trade-offs, so the fitted model is not biologically credible.

- `b`: Baseline spontaneous firing rate when far from the preferred orientation.
- `a1`: Peak response amplitude above baseline at the preferred orientation m.
- `a2`: Peak response amplitude above baseline at the opposite orientation m+pi, indexing direction selectivity.
- `m`: Preferred orientation (or direction) of the primary peak, in radians.
- `s`: Shared tuning width scale in radians for both peaks, degenerate with p1 and p2 which trade off width against shape.
- `p1`: Shape exponent of the preferred peak, with 2 being Gaussian, higher boxier, and lower peakier with heavier tails.
- `p2`: Shape exponent of the opposite peak, with 2 being Gaussian, higher boxier, and lower peakier with heavier tails.

## 16. MSE 2.89159 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*r))**2)`

**Family:** Opposite double-Gaussian direction tuning

This family claims a neuron has a main Gaussian peak at its preferred direction plus a smaller, independently scaled Gaussian peak half a cycle away, implying partial direction selectivity rather than purely pi-periodic orientation tuning. The starting values (low baseline, strong narrow primary peak, weak opposite peak) are biologically plausible for visual cortex, but the very large held-out MSE versus a double-Gaussian baseline suggests the fitted parameters are implausible or the fit failed, with s/r and a2/r degeneracy contributing.

- `m`: Preferred direction (or orientation) of the primary peak.
- `b`: Baseline spontaneous firing rate in the absence of a tuned stimulus.
- `a1`: Peak gain or amplitude of the primary tuned response above baseline.
- `a2`: Peak gain or amplitude of the secondary response at the opposite direction, m+pi.
- `s`: Tuning width (Gaussian sigma) of the primary peak.
- `r`: Width ratio for the opposite peak, whose sigma is s*r, and which is partially degenerate with s and trades off with a2.

## 17. MSE 2.89316 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s+ds))**2)`

**Family:** Asymmetric double-Gaussian tuning

This family claims orientation tuning consists of two Gaussian lobes pi apart with independent amplitudes and widths, breaking the pi-periodicity expected for pure orientation selectivity. It is biologically implausible as fitted, with held-out MSE ~2.89 versus ~0.003 for a symmetric double-Gaussian baseline, indicating a failed/degenerate fit rather than genuine opposite-orientation asymmetry.

- `m`: Preferred orientation, the center angle of the main tuning lobe.
- `b`: Spontaneous/baseline firing rate in the absence of a stimulus.
- `a1`: Peak evoked gain/amplitude of the preferred-orientation lobe above baseline.
- `a2`: Peak evoked gain/amplitude of the opposite-orientation lobe at m+pi above baseline.
- `s`: Tuning width (sigma) of the preferred-orientation lobe.
- `ds`: Width offset for the opposite lobe, whose sigma is s+ds; degenerate with s and poorly constrained when a2 is small.

## 18. MSE 2.89504 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s2)**2)`

**Family:** Asymmetric double-Gaussian

This family claims the neuron has two Gaussian tuning lobes pi apart that may differ in height and width, i.e. an asymmetric, potentially direction-selective rather than purely orientation-selective response. The starting values are broadly plausible (low baseline, ~17 degree widths), but the very large held-out MSE versus the ~0.003 double-Gaussian baseline and the a/s and b/a trade-offs, especially for the small opposite lobe, indicate a failed/degenerate fit rather than a biologically credible tuning curve.

- `m`: Preferred orientation (or direction) of the main tuning peak.
- `b`: Baseline or spontaneous firing rate.
- `a1`: Peak gain above baseline of the preferred lobe.
- `a2`: Peak gain above baseline of the opposite lobe, pi radians away.
- `s1`: Tuning width (Gaussian sigma) of the preferred lobe.
- `s2`: Tuning width (Gaussian sigma) of the opposite lobe.

## 19. MSE 2.90077 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(d)))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(-d)))**2)`

**Family:** Reciprocally-coupled asymmetric double Gaussian

This family claims the neuron has a primary peak and a weaker opposite peak whose widths are reciprocally coupled by a single asymmetry parameter. The large amplitude ratio and held-out error about a thousand times the double-Gaussian baseline make the fitted values and reciprocal-width constraint biologically implausible.

- `m`: Preferred direction or orientation of the primary peak.
- `b`: Spontaneous baseline firing rate away from the preferred stimulus.
- `a1`: Peak gain above baseline at the preferred direction.
- `a2`: Peak gain above baseline at the opposite direction, indexing direction selectivity.
- `s`: Geometric-mean tuning width (sigma) of the two peaks in radians.
- `d`: Log width asymmetry widening one peak by exp(d) and narrowing the other by exp(-d), degenerate with s when either peak is weak.

## 20. MSE 3.04551 · 11 parameters · 1 equation(s)

`b + a1*exp(-abs(wrap(theta-m1)/s1)**(p1+q1*tanh(wrap(theta-m1)/s1))) + a2*exp(-abs(wrap(theta-m2)/s2)**(p2+q2*tanh(wrap(theta-m2)/s2)))`

## 21. MSE 3.11643 · 9 parameters · 1 equation(s)

`b+a1*exp(-0.5*(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))))**2)+a2*exp(-0.5*(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))))**2)`

## 22. MSE 3.13988 · 9 parameters · 1 equation(s)

`b+a1*exp(-0.5*abs(wrap(theta-m1)/s1)**(2+q1*tanh(wrap(theta-m1)/s1)))+a2*exp(-0.5*abs(wrap(theta-m2)/s2)**(2+q2*tanh(wrap(theta-m2)/s2)))`

## 23. MSE 3.14083 · 9 parameters · 1 equation(s)

`b+a1*exp(-0.5*(wrap(theta-m1)/s1)**2)*(1+c1*exp(-0.5*(wrap(theta-m1)/s1)**2)*tanh(wrap(theta-m1)/s1))+a2*exp(-0.5*(wrap(theta-m2)/s2)**2)*(1+c2*exp(-0.5*(wrap(theta-m2)/s2)**2)*tanh(wrap(theta-m2)/s2))`

## 24. MSE 3.17721 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m1)/(s1*(1+q1*tanh(wrap(theta-m1)/s1))))**2) + a2*exp(-0.5*(wrap(theta-m2)/(s2*(1+q2*tanh(wrap(theta-m2)/s2))))**2)`

## 25. MSE 3.27035 · 9 parameters · 1 equation(s)

`b+a1*exp(-0.5*(wrap(theta-m1)/s1)**2)*(1+q1*tanh(wrap(theta-m1)/s1))+a2*exp(-0.5*(wrap(theta-m2)/s2)**2)*(1+q2*tanh(wrap(theta-m2)/s2))`

## 26. MSE 3.43371 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m1)/s1)**2)*(1+tanh(q1*wrap(theta-m1)/s1)) + a2*exp(-0.5*(wrap(theta-m2)/s2)**2)*(1+tanh(q2*wrap(theta-m2)/s2))`

