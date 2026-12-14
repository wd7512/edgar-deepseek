# Equation families

## Accuracy and complexity front

- MSE 2.83025, score 28.4125, 11 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83096, score 28.4096, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`
- MSE 2.83242, score 28.4142, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83729, score 28.4429, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.86004, score 28.6604, 6 parameters: `b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(1+cos(theta-m))/2)`

## 1. MSE 2.83025 · 11 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`

## 2. MSE 2.83096 · 10 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`

## 3. MSE 2.83242 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`

## 4. MSE 2.83296 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(1+q1*tanh(3*sin(theta-m)))*(cos(theta-m)-1)) + a2*exp(k2*(1+q2*tanh(3*sin(theta-m-pi-d)))*(cos(theta-m-pi-d)-1))`

## 5. MSE 2.83401 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*(1+cos(theta-m))/2 + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*(1+cos(theta-m-pi-d))/2`

## 6. MSE 2.83433 · 9 parameters · 1 equation(s)

`b + a1*(1+t1*sin(theta-m))*exp(k1*(cos(theta-m)-1)) + a2*(1+t2*sin(theta-m-pi-d))*exp(k2*(cos(theta-m-pi-d)-1))`

## 7. MSE 2.83729 · 7 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`

**Family:** Offset double von Mises

The family claims each neuron has a narrow primary tuning lobe plus a substantial secondary lobe displaced from the exact antipode, breaking strict pi-periodicity/opposite symmetry. The fitted baseline and gains are plausible, but k1~k2~28 implies implausibly sharp ~25 degree FWHM tuning, d~0.41 rad is a large asymmetry, and k1/k2 and m/d are partly degenerate, with held-out error barely better than baseline suggesting overfitting.

- `b`: Baseline spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak gain/amplitude of the primary lobe at the preferred direction/orientation.
- `a2`: Peak gain/amplitude of the secondary lobe near the opposite direction.
- `m`: Preferred orientation/direction, i.e. the location of the primary peak.
- `d`: Deviation of the secondary peak from exactly opposite the primary peak, measuring antipodal asymmetry.
- `k1`: Concentration of the primary von Mises lobe, inversely related to its tuning width.
- `k2`: Concentration of the secondary von Mises lobe, inversely related to its tuning width.

## 8. MSE 2.84452 · 10 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - c1*exp(k1*r*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - c2*exp(k2*r*(cos(theta-m-pi-d)-1))`

**Family:** Double difference-of-von-Mises (opposite-lobe Mexican-hat)

The family claims each neuron has two opposite orientation lobes, each formed by a broad von Mises excitation minus a narrower von Mises suppression centered at the same angle. The fit is biologically implausible and degenerate: large a1/a2 and c1/c2 largely cancel, k1*r and k2*r imply an unrealistically sharp central dip, and held-out error barely improves on the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate.
- `a1`: Peak gain of the excitatory lobe at the preferred orientation.
- `a2`: Peak gain of the excitatory lobe opposite the preferred orientation.
- `c1`: Amplitude of the narrow subtractive component at the preferred orientation.
- `c2`: Amplitude of the narrow subtractive component at the opposite orientation.
- `m`: Preferred orientation angle.
- `d`: Deviation of the second lobe from exactly pi radians opposite the preferred orientation.
- `k1`: Concentration, i.e. inverse tuning width, of the primary excitatory lobe.
- `k2`: Concentration, i.e. inverse tuning width, of the opposite excitatory lobe.
- `r`: Ratio of subtractive to excitatory concentration, controlling how much narrower suppression is than excitation.

## 9. MSE 2.86004 · 6 parameters · 1 equation(s)

`b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(1+cos(theta-m))/2)`

**Family:** Double-Gaussian with orientation-dependent divisive suppression

This family claims the neuron has two Gaussian peaks pi apart with shared width and unequal heights, divisively suppressed most strongly near m. The fit is biologically implausible and degenerate because large a1 and k cancel, a1/(1+k) is about 1.46 versus a2 about 1.72 making the antipodal peak slightly larger, and held-out error is essentially identical to the double-Gaussian baseline.

- `m`: Preferred orientation, the angle of the primary tuning peak.
- `b`: Baseline spontaneous firing rate.
- `a1`: Unsuppressed peak gain of the primary peak at m.
- `a2`: Peak gain of the antipodal peak at m+pi, allowing unequal opposite responses.
- `s`: Shared Gaussian tuning width (sigma) of both peaks.
- `k`: Strength of divisive suppression/gain control, maximal at the preferred orientation m.

## 10. MSE 2.86004 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m-s1*sin(theta-m))-1)) + a2*exp(k2*(cos(theta-m-pi-d-s2*sin(theta-m-pi-d))-1))`

## 11. MSE 2.86097 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m2)/s)**2)`

## 12. MSE 2.86175 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(2+p)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(2+p))`

## 13. MSE 2.86395 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

## 14. MSE 2.86411 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s+k*abs(wrap(theta-m)/s)**2)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s+k*abs(wrap(theta-m-pi)/s)**2)**p)`

## 15. MSE 2.86452 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*(1+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*(1+k*tanh(wrap(theta-m-pi)/s)))`

## 16. MSE 2.86471 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+d))`

## 17. MSE 2.86492 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k*wrap(theta-m-pi)/s))`

## 18. MSE 2.86495 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+k*tanh(wrap(theta-m-pi)/s)))`

## 19. MSE 2.86512 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*(1+k*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*(1+k*tanh(wrap(theta-m-pi)/s))))**p)`

## 20. MSE 2.86551 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p*r))`

## 21. MSE 2.87033 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi-d)/s)**2)`

## 22. MSE 2.87405 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p2)`

## 23. MSE 2.87779 · 7 parameters · 1 equation(s)

`b + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)) - c*(exp(-wrap(theta-m-pi/2)**2/(2*s2**2))+exp(-wrap(theta-m-3*pi/2)**2/(2*s2**2)))`

## 24. MSE 2.88247 · 7 parameters · 1 equation(s)

`b + c1*cos(theta-m) + c2*cos(2*(theta-m)) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 25. MSE 2.88303 · 8 parameters · 1 equation(s)

`b + c*cos(theta-phi) + c2*cos(2*(theta-phi)) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 26. MSE 2.89662 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2) - d1*exp(-0.5*(wrap(theta-m-pi/2)/s2)**2) - d2*exp(-0.5*(wrap(theta-m-3*pi/2)/s2)**2)`

## 27. MSE 2.90739 · 6 parameters · 1 equation(s)

`b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(exp(-wrap(theta-m)**2/(2*s**2))+exp(-wrap(theta-m-pi)**2/(2*s**2))))`

**Family:** Saturating normalized double-Gaussian

The family claims the neuron has two opposite Gaussian tuning bumps of shared width and different directional amplitudes, passed through a saturating divisive nonlinearity. The baseline and width are plausible, but the large gains and normalization are mutually degenerate with only their saturated ratios identifiable, and held-out error is worse than the plain double-Gaussian baseline.

- `m`: Preferred orientation of the main tuning peak.
- `b`: Baseline or spontaneous firing rate far from the preferred orientations.
- `a1`: Peak excitatory drive amplitude for the preferred direction, degenerate with k when saturated.
- `a2`: Peak excitatory drive amplitude for the opposite direction, degenerate with k when saturated.
- `s`: Shared Gaussian tuning width for both opposite peaks.
- `k`: Strength of divisive normalization or saturation capping the peak response, degenerate with a1 and a2.

## 28. MSE 2.91770 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2) + a3*exp(-0.5*(wrap(theta-m3)/s3)**2)`

## 29. MSE 2.93508 · 7 parameters · 1 equation(s)

`b + a1/(1+(sin((theta-m)/2)/w1)**2) + a2/(1+(sin((theta-m-pi-d)/2)/w2)**2)`

**Family:** Double periodic Lorentzian

This family claims a neuron has a main periodic Lorentzian tuning lobe plus a second independent lobe near the opposite direction with its own gain, offset, and width. The fitted values are biologically implausible, with a negative baseline, very large main gain, a negative ultra-narrow second lobe, and held-out error worse than the double-Gaussian baseline, indicating degeneracy and overfitting.

- `b`: Baseline spontaneous firing rate far from the preferred orientation, though its negative fitted value trades off against the large amplitudes.
- `a1`: Peak gain of the main excitatory tuning lobe.
- `a2`: Peak gain of the second lobe, positive for excitation or negative for suppression.
- `m`: Preferred orientation or direction of the main lobe.
- `d`: Angular offset of the second lobe from the exact opposite direction pi away from m.
- `w1`: Tuning width or sharpness of the main lobe.
- `w2`: Tuning width or sharpness of the second lobe, whose extremely small fitted value suggests a degenerate sharp dip rather than a real lobe.

## 30. MSE 2.94079 · 11 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1/(1+ks1*(1-cos(theta-m))) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2/(1+ks2*(1-cos(theta-m-pi-d)))`

## 31. MSE 2.95160 · 6 parameters · 1 equation(s)

`(b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2))*(1+g*cos(2*(theta-m)))`

## 32. MSE 2.95518 · 7 parameters · 1 equation(s)

`b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(exp(-wrap(theta-m)**2/(2*s**2))+exp(-wrap(theta-m-pi)**2/(2*s**2)))**p)`

**Family:** Double-Gaussian with divisive normalization

The family claims the neuron has two opposite Gaussian orientation lobes of shared width whose summed drive is divisively normalized, producing saturating, flattened peaks. The fitted p≈18 with large k≈3.9 and large a1/a2 is biologically implausible and degenerate, as gains trade off against normalization to give a switch-like denominator, and held-out error is worse than the simpler double-Gaussian baseline.

- `m`: Preferred orientation of the primary tuning lobe.
- `b`: Baseline spontaneous firing rate in the absence of stimulation.
- `a1`: Peak gain or amplitude of the preferred-orientation lobe before normalization.
- `a2`: Peak gain or amplitude of the opposite-orientation lobe before normalization, indexing direction selectivity.
- `s`: Shared Gaussian tuning width (sigma) of both orientation lobes.
- `k`: Strength of divisive normalization or saturation applied to the summed Gaussian drive.
- `p`: Exponent controlling how sharply the normalization pool grows with drive, degenerate with k and the gains a1/a2.

## 33. MSE 2.95549 · 11 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m-q1*sin(theta-m)-r1*sin(2*(theta-m)))-1)) + a2*exp(k2*(cos(theta-m-pi-d-q2*sin(theta-m-pi-d)-r2*sin(2*(theta-m-pi-d)))-1))`

## 34. MSE 2.95934 · 7 parameters · 1 equation(s)

`b + a1*(0.05+0.95*(0.5+0.5*cos(theta-m)))**exp(q1) + a2*(0.05+0.95*(0.5+0.5*cos(theta-m-pi-d)))**exp(q2)`

**Family:** Double raised-cosine power two-lobe model

The family claims orientation tuning is pi-periodic with two raised-cosine lobes of independent height and width, plus a baseline and a small 0.05 floor. Fitted values are only partly plausible: m and d near 0.95 rad and 0 rad are reasonable, but exp(q)~33 implies implausibly narrow lobes, a high baseline b=1.54 relative to gains, and unequal opposite lobes a1=1.85 vs a2=2.65 suggest direction selectivity rather than pure orientation, with a/q and b/a degeneracies and worse held-out MSE than the double-Gaussian baseline.

- `b`: Baseline / spontaneous firing rate when far from preferred orientation.
- `a1`: Peak gain / amplitude of the primary tuning lobe at preferred orientation m.
- `a2`: Peak gain / amplitude of the secondary lobe roughly opposite the primary lobe.
- `m`: Preferred orientation (or direction) of the primary lobe.
- `d`: Angular offset of the secondary lobe from exactly pi radians opposite the primary, capturing asymmetry.
- `q1`: Sharpness / tuning width of the primary lobe, via power exp(q1) on the raised cosine.
- `q2`: Sharpness / tuning width of the secondary lobe, via power exp(q2) on the raised cosine.

## 35. MSE 2.96078 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*r))**2)`

**Family:** Asymmetric double-Gaussian with opposite peak

This family claims the neuron has a primary orientation-tuned Gaussian peak plus a second, independently scaled Gaussian peak exactly 180 degrees opposite on a flat baseline. The fit is biologically implausible and degenerate, with a negative baseline and the opposite peak larger and about 5.4x broader than the primary peak so a2, r and b trade off as a near-constant pedestal, and held-out error worse than the double-Gaussian baseline.

- `m`: Preferred orientation, the location of the primary tuning peak.
- `b`: Baseline or spontaneous firing rate offset.
- `a1`: Peak gain/amplitude of the primary Gaussian above baseline.
- `a2`: Peak gain/amplitude of the secondary Gaussian opposite the preferred orientation.
- `s`: Tuning width (standard deviation) of the primary Gaussian.
- `r`: Width ratio of the secondary Gaussian relative to the primary, giving width s*r.

## 36. MSE 2.96127 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s+d))**2)`

**Family:** Asymmetric double-Gaussian with opposite-orientation peak

This family claims a neuron has a main tuned peak plus a distinct weaker and broader peak exactly opposite in orientation on top of a baseline. The fitted values are biologically implausible and degenerate, with a high baseline trading off against very broad overlapping widths and a small opposite amplitude, and held-out error is worse than the symmetric double-Gaussian baseline.

- `m`: Preferred orientation, the center of the main tuning peak.
- `b`: Baseline or spontaneous firing rate far from preferred orientations.
- `a1`: Peak gain or amplitude of the main preferred-orientation component.
- `a2`: Peak gain or amplitude of the smaller opposite-orientation component.
- `s`: Tuning width, the standard deviation of the main Gaussian peak.
- `d`: Extra broadening of the opposite peak relative to the main peak.

## 37. MSE 2.97732 · 11 parameters · 1 equation(s)

`b + a1*exp(-0.5*(abs(wrap(theta-m))/(s1*exp(as1*tanh(wrap(theta-m)/s1))))**p1) + a2*exp(-0.5*(abs(wrap(theta-m-pi-off))/(s2*exp(as2*tanh(wrap(theta-m-pi-off)/s2))))**p2)`

## 38. MSE 2.97763 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s2)**2)`

**Family:** Asymmetric double-Gaussian orientation tuning

This family claims a neuron has two independent Gaussian tuning bumps pi apart, allowing asymmetric or direction-selective responses to opposite orientations. The fitted values are biologically implausible and degenerate, with a very high baseline (2.90) exceeding the modulations and extremely broad widths (s1=1.18, s2=1.63 rad) that overlap heavily and trade off against baseline and amplitude, implying almost untuned cells.

- `m`: Preferred orientation, the angle of the primary response peak.
- `b`: Baseline or spontaneous firing rate in the absence of orientation tuning.
- `a1`: Peak gain or amplitude of the response at the preferred orientation.
- `a2`: Peak gain or amplitude of the response at the opposite, anti-preferred orientation pi radians away.
- `s1`: Tuning width, the Gaussian standard deviation around the preferred orientation.
- `s2`: Tuning width, the Gaussian standard deviation around the opposite orientation.

## 39. MSE 2.97809 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(-w)))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(w)))**2)`

## 40. MSE 2.97834 · 11 parameters · 1 equation(s)

`b + a1*exp(-0.5*(abs(wrap(theta-m))/(s1*(1-as1+2*as1*(wrap(theta-m)>0))))**p1) + a2*exp(-0.5*(abs(wrap(theta-m-pi-off))/(s2*(1-as2+2*as2*(wrap(theta-m-pi-off)>0))))**p2)`

