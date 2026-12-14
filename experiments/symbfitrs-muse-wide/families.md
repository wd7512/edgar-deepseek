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

**Family:** shared-width double-Gaussian tuning curve

This family claims the neuron has a flat baseline plus two Gaussian tuning lobes of equal width, implying bimodal orientation or direction tuning. The fitted values are broadly plausible, with low baseline, a stronger primary peak, a weaker secondary peak about 2.85 rad away, and a narrow width of about 0.17 rad, but the shared width creates amplitude-width degeneracy and held-out error is essentially unchanged from the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of a stimulus.
- `a1`: Peak gain above baseline for the primary preferred orientation or direction.
- `a2`: Peak gain above baseline for the secondary, roughly opposite-direction peak.
- `m`: Preferred orientation or direction of the primary peak.
- `s`: Shared Gaussian tuning width, as a standard deviation, for both peaks.
- `m2`: Preferred orientation or direction of the secondary peak.

## 12. MSE 2.86175 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(2+p)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(2+p))`

## 13. MSE 2.86353 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(kk*r1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(kk*r2*wrap(theta-m-pi)/s))`

## 14. MSE 2.86395 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

**Family:** Double generalized-Gaussian direction-selective tuning curve

The family claims the neuron has two generalized-Gaussian peaks pi apart, allowing direction selectivity via unequal a1 and a2 and non-Gaussian shape via p. The fit is biologically implausible and degenerate, with a very high baseline b=2.28 exceeding a1=1.27, an extreme flat-topped p=4.66 trading off against s=0.26, and no held-out improvement over the double-Gaussian baseline.

- `m`: Preferred orientation/direction of the primary peak.
- `b`: Baseline or spontaneous firing rate independent of stimulus angle.
- `a1`: Peak response gain above baseline at the preferred orientation/direction.
- `a2`: Peak response gain above baseline at the opposite direction, pi radians away.
- `s`: Tuning width or bandwidth of each peak.
- `p`: Shape exponent controlling peakiness versus flat-toppedness and tail falloff.

## 15. MSE 2.86411 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s+k*abs(wrap(theta-m)/s)**2)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s+k*abs(wrap(theta-m-pi)/s)**2)**p)`

## 16. MSE 2.86419 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k2*wrap(theta-m-pi)/s))`

## 17. MSE 2.86421 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(-k2*wrap(theta-m-pi)/s))`

## 18. MSE 2.86431 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*(abs(wrap(theta-m)/s)*exp(k1*wrap(theta-m)/(p*s)))**p) + a2*exp(-0.5*(abs(wrap(theta-m-pi)/s)*exp(k2*wrap(theta-m-pi)/(p*s)))**p)`

## 19. MSE 2.86452 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*(1+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*(1+k*tanh(wrap(theta-m-pi)/s)))`

## 20. MSE 2.86471 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+d))`

## 21. MSE 2.86492 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k*wrap(theta-m-pi)/s))`

## 22. MSE 2.86495 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+k*tanh(wrap(theta-m-pi)/s)))`

## 23. MSE 2.86512 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*(1+k*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*(1+k*tanh(wrap(theta-m-pi)/s))))**p)`

## 24. MSE 2.86546 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp((km+kd)*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp((km-kd)*wrap(theta-m-pi)/s))`

## 25. MSE 2.86551 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p*r))`

## 26. MSE 2.86933 · 6 parameters · 1 equation(s)

`b + a1*exp(-wrap(theta + w*sin(2*(theta-m)) - m)**2/(2*s**2)) + a2*exp(-wrap(theta + w*sin(2*(theta-m)) - m - pi)**2/(2*s**2))`

## 27. MSE 2.87033 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi-d)/s)**2)`

**Family:** Asymmetric double-Gaussian orientation tuning

This family claims the neuron has two Gaussian orientation lobes roughly opposite each other, with unequal strengths, a shared tuning width, and a possible shift of the second lobe from exact pi periodicity. The fitted baseline and gains are plausible and the width is narrow but possible for V1, whereas the mean d of -0.28 rad is large for orientation periodicity and suggests m and d are partly degenerate in locating the second peak.

- `b`: Spontaneous firing rate in the absence of orientation drive.
- `a1`: Peak response gain of the primary preferred-orientation lobe.
- `a2`: Peak response gain of the opposite-orientation lobe.
- `m`: Preferred orientation, the center of the primary lobe.
- `s`: Shared tuning width (Gaussian sigma) of both lobes.
- `d`: Deviation of the second lobe from exactly opposite the preferred orientation.

## 28. MSE 2.87152 · 7 parameters · 1 equation(s)

`b+a1*exp(-wrap(theta-m)**2/(2*s**2))*(0.5+0.5*tanh((exp(-wrap(theta-m)**2/(2*s**2))-t)/u))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2))*(0.5+0.5*tanh((exp(-wrap(theta-m-pi)**2/(2*s**2))-t)/u))`

## 29. MSE 2.87405 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p2)`

**Family:** Double generalized Gaussian with shared width

This family claims the neuron has a primary tuning lobe at m and a second lobe pi radians opposite with independent amplitudes and shape exponents but a shared width s, allowing flat-topped generalized Gaussian tuning. The fitted values are only partly plausible, with a high baseline, unequal opposite lobes implying direction rather than pure orientation selectivity, and very boxy p1 and p2 near 3.4-3.9 that are degenerate with s and likely overfit, consistent with held-out error slightly worse than the double-Gaussian baseline.

- `m`: Preferred orientation, the angle of the primary response peak.
- `b`: Baseline or spontaneous firing rate far from the preferred orientation.
- `a1`: Peak evoked gain above baseline at the preferred orientation.
- `a2`: Peak evoked gain above baseline at the opposite, anti-preferred orientation pi radians away.
- `s`: Shared tuning width scale for both lobes, in radians.
- `p1`: Shape exponent controlling peakiness versus flat-toppedness of the primary lobe.
- `p2`: Shape exponent controlling peakiness versus flat-toppedness of the opposite lobe.

## 30. MSE 2.87779 · 7 parameters · 1 equation(s)

`b + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)) - c*(exp(-wrap(theta-m-pi/2)**2/(2*s2**2))+exp(-wrap(theta-m-3*pi/2)**2/(2*s2**2)))`

**Family:** Asymmetric double-Gaussian with orthogonal suppression

This family claims the neuron is orientation tuned with two unequal excitatory peaks opposite each other and inhibitory troughs at the orthogonal orientations, implying modest direction selectivity and cross-orientation suppression. The fit is biologically questionable because the very narrow widths and large baseline and suppression trade off against each other and generalize no better than the simpler double-Gaussian baseline.

- `m`: Preferred orientation, modulo pi, at which the main excitatory peak is centered.
- `b`: Baseline spontaneous firing rate, partly degenerate with a1, a2 and c because peaks and troughs constrain mainly sums and differences.
- `a1`: Peak excitatory gain above baseline at the preferred orientation.
- `a2`: Peak excitatory gain above baseline at the opposite orientation, capturing direction selectivity.
- `s`: Width (standard deviation) of the excitatory orientation tuning peaks.
- `c`: Depth of orthogonal suppression below baseline at orientations perpendicular to preferred, partly degenerate with b.
- `s2`: Width (standard deviation) of the orthogonal suppressive troughs.

## 31. MSE 2.88247 · 7 parameters · 1 equation(s)

`b + c1*cos(theta-m) + c2*cos(2*(theta-m)) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 32. MSE 2.88303 · 8 parameters · 1 equation(s)

`b + c*cos(theta-phi) + c2*cos(2*(theta-phi)) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 33. MSE 2.89157 · 7 parameters · 1 equation(s)

`b + a1*exp(-wrap(theta + w1*sin(2*(theta-m)) + w2*sin(4*(theta-m)) - m)**2/(2*s**2)) + a2*exp(-wrap(theta + w1*sin(2*(theta-m)) + w2*sin(4*(theta-m)) - m - pi)**2/(2*s**2))`

## 34. MSE 2.89662 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2) - d1*exp(-0.5*(wrap(theta-m-pi/2)/s2)**2) - d2*exp(-0.5*(wrap(theta-m-3*pi/2)/s2)**2)`

## 35. MSE 2.90173 · 9 parameters · 1 equation(s)

`b + c1*cos(theta-p1) + c2*cos(2*(theta-p2)) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 36. MSE 2.90739 · 6 parameters · 1 equation(s)

`b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(exp(-wrap(theta-m)**2/(2*s**2))+exp(-wrap(theta-m-pi)**2/(2*s**2))))`

**Family:** Saturating normalized double-Gaussian

The family claims the neuron has two opposite Gaussian tuning bumps of shared width and different directional amplitudes, passed through a saturating divisive nonlinearity. The baseline and width are plausible, but the large gains and normalization are mutually degenerate with only their saturated ratios identifiable, and held-out error is worse than the plain double-Gaussian baseline.

- `m`: Preferred orientation of the main tuning peak.
- `b`: Baseline or spontaneous firing rate far from the preferred orientations.
- `a1`: Peak excitatory drive amplitude for the preferred direction, degenerate with k when saturated.
- `a2`: Peak excitatory drive amplitude for the opposite direction, degenerate with k when saturated.
- `s`: Shared Gaussian tuning width for both opposite peaks.
- `k`: Strength of divisive normalization or saturation capping the peak response, degenerate with a1 and a2.

## 37. MSE 2.91067 · 6 parameters · 1 equation(s)

`b + a1*exp(-wrap(theta + w*sin(theta-m) - m)**2/(2*s**2)) + a2*exp(-wrap(theta + w*sin(theta-m) - m - pi)**2/(2*s**2))`

## 38. MSE 2.91151 · 11 parameters · 1 equation(s)

`b + c1*cos(theta-m) + c2*cos(2*(theta-m)) - d1*exp(-0.5*(wrap(theta-m-pi/2-dp)/sd)**2) - d2*exp(-0.5*(wrap(theta-m-3*pi/2-dp)/sd)**2) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 39. MSE 2.91475 · 9 parameters · 1 equation(s)

`b + c1*cos(theta-m) + s1*sin(theta-m) + c2*cos(2*(theta-m)) + s2*sin(2*(theta-m)) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 40. MSE 2.91770 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2) + a3*exp(-0.5*(wrap(theta-m3)/s3)**2)`

