# Equation families

## Accuracy and complexity front

- MSE 2.83025, score 28.4125, 11 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83096, score 28.4096, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`
- MSE 2.83242, score 28.4142, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83729, score 28.4429, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.85395, score 28.5995, 6 parameters: `b + 0.5*((a1*exp(-wrap(theta-m)**2/(2*s**2)))+(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))) + sqrt(0.25*((a1*exp(-wrap(theta-m)**2/(2*s**2)))-(a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))**2 + (q*((a1*exp(-wrap(theta-m)**2/(2*s**2)))+(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))))**2)`

## 1. MSE 2.83025 · 11 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`

**Family:** Asymmetric double von Mises with a difference-of-Gaussians anti-preferred lobe

The family claims each neuron has a narrow preferred von Mises lobe plus an opposite lobe formed by a narrow excitatory and broad suppressive von Mises, allowing asymmetric orientation/direction tuning. Fitted values are broadly plausible, with a small d and sharp preferred tuning, but as1/ks1 and as2/ks2 are centered identically and trade off degenerately, and the 11-parameter fit barely improves held-out error over a double-Gaussian baseline, suggesting overparameterization.

- `b`: Baseline spontaneous firing rate.
- `a1`: Peak excitatory gain at the preferred orientation.
- `k1`: Concentration, inversely related to tuning width, of the preferred excitatory lobe.
- `as1`: Amplitude of a broad suppressive von Mises component centered at the anti-preferred orientation; degenerate with as2.
- `ks1`: Concentration, inversely related to width, of the as1 suppressive component; degenerate with ks2.
- `a2`: Peak excitatory gain of the anti-preferred, opposite lobe.
- `k2`: Concentration, inversely related to tuning width, of the anti-preferred excitatory lobe.
- `as2`: Amplitude of a broad suppressive von Mises component at the anti-preferred orientation; degenerate with as1.
- `ks2`: Concentration, inversely related to width, of the as2 suppressive component; degenerate with ks1.
- `m`: Preferred orientation.
- `d`: Deviation of the anti-preferred lobe from exactly pi radians opposite the preferred orientation.

## 2. MSE 2.83096 · 10 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`

**Family:** Double von Mises with shared surround suppression

This family claims each neuron has a primary preferred-orientation peak and a weaker, slightly offset opposite-orientation peak, each flanked by a shared suppressive surround. Fitted values are broadly plausible for sharp V1 tuning but show strong a/surr and k/ks degeneracies, very narrow peaks, and barely improve held-out error over the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of oriented stimulation.
- `a1`: Peak excitatory gain of the primary preferred-orientation response.
- `k1`: Inverse tuning width (sharpness) of the primary peak, with larger values meaning narrower tuning.
- `surr`: Amplitude of broad surround suppression centered on the preferred orientation, degenerate with a1 at the peak.
- `ks`: Inverse width of the shared surround suppression, with larger values meaning a narrower surround.
- `a2`: Peak excitatory gain of the secondary opposite-orientation response.
- `k2`: Inverse tuning width (sharpness) of the secondary peak.
- `ratio`: Relative strength of surround suppression at the secondary peak compared with the primary peak.
- `m`: Preferred orientation of the primary peak.
- `d`: Angular offset of the secondary peak from exactly opposite the preferred orientation.

## 3. MSE 2.83242 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`

**Family:** Difference-of-von-Mises with opposite secondary lobe

The family claims a neuron has a sharp main von Mises peak sharpened by a broader subtractive component at the same orientation, plus a substantial secondary peak almost exactly opposite, implying largely bidirectional/non-direction-selective tuning with slight asymmetry. The fitted values are qualitatively plausible (baseline ~1.3, net peak ~3.8, d~4.5 degrees), but k1=53 and k2=36 imply very narrow lobes and a1/as1 and b trade off degenerately in a difference-of-von-Mises, so individual amplitudes/widths are poorly identified and the negligible held-out gain over the double-Gaussian baseline (2.83 vs 2.86) suggests overparameterization.

- `b`: Baseline spontaneous firing rate far from preferred orientation.
- `a1`: Peak gain/amplitude of the main excitatory von Mises lobe at the preferred orientation.
- `k1`: Concentration, i.e. inverse tuning width, of the main excitatory lobe; larger means narrower tuning.
- `as1`: Amplitude of a broad subtractive/suppressive von Mises component centered at the same preferred orientation, sharpening the net peak.
- `ks1`: Concentration, i.e. inverse width, of the subtractive component; smaller than k1 means it is broader than the excitatory lobe.
- `a2`: Amplitude of a secondary excitatory lobe near the opposite orientation/direction.
- `k2`: Concentration, i.e. inverse tuning width, of the secondary opposite lobe.
- `m`: Preferred orientation (or direction) of the main peak.
- `d`: Angular deviation of the secondary lobe from exactly opposite the preferred orientation, m+pi.

## 4. MSE 2.83296 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(1+q1*tanh(3*sin(theta-m)))*(cos(theta-m)-1)) + a2*exp(k2*(1+q2*tanh(3*sin(theta-m-pi-d)))*(cos(theta-m-pi-d)-1))`

**Family:** Skewed double von Mises

This family claims each neuron has a primary orientation lobe and a second, independently scaled, skewed and slightly misaligned opposite lobe, i.e. imperfect pi-periodicity with asymmetric flanks. The fit is only marginally plausible, with very narrow tuning (k~46), a large 0.43 rad opposite-lobe offset and near-zero skews that make q1/q2 and partly a/k degenerate while barely beating the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate far from preferred orientations.
- `a1`: Peak gain/amplitude of the primary orientation lobe above baseline.
- `a2`: Peak gain/amplitude of the opposite orientation lobe above baseline.
- `k1`: Concentration controlling primary lobe width/sharpness, larger meaning narrower tuning.
- `k2`: Concentration controlling opposite lobe width/sharpness, larger meaning narrower tuning.
- `m`: Preferred orientation of the primary lobe.
- `d`: Deviation of the second lobe from exactly pi opposite the preferred orientation.
- `q1`: Skew/asymmetry of the primary lobe flanks, tilting one side versus the other.
- `q2`: Skew/asymmetry of the opposite lobe flanks, tilting one side versus the other.

## 5. MSE 2.83401 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*(1+cos(theta-m))/2 + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*(1+cos(theta-m-pi-d))/2`

**Family:** Double von Mises with broad cosine pedestals

The family claims the neuron has two narrow von Mises peaks about 180 degrees apart, each on a broad cosine pedestal, allowing asymmetric double-peaked orientation tuning. The fit is biologically implausible and degenerate, with negative baseline and negative suppression amplitudes, extremely large k1 and k2 implying implausibly narrow peaks, a near-equal opposite peak offset by d=0.252 rad, and b/as/k trade-offs, yielding almost no held-out improvement over the double-Gaussian baseline.

- `b`: Baseline spontaneous firing-rate offset.
- `a1`: Peak gain/amplitude of the primary preferred-orientation component.
- `k1`: Concentration/sharpness of the primary peak, inversely related to tuning width and degenerate with a1 and as1.
- `as1`: Amplitude of a broad cosine pedestal/suppression aligned with the primary peak, degenerate with b, a1, and k1.
- `a2`: Peak gain/amplitude of the secondary, roughly opposite-orientation component.
- `k2`: Concentration/sharpness of the secondary peak, inversely related to its tuning width and degenerate with a2 and as2.
- `as2`: Amplitude of a broad cosine pedestal/suppression aligned with the secondary peak, degenerate with b, a2, and k2.
- `m`: Preferred orientation, the center angle of the primary peak.
- `d`: Angular offset of the secondary peak from exactly pi radians opposite the primary.

## 6. MSE 2.83433 · 9 parameters · 1 equation(s)

`b + a1*(1+t1*sin(theta-m))*exp(k1*(cos(theta-m)-1)) + a2*(1+t2*sin(theta-m-pi-d))*exp(k2*(cos(theta-m-pi-d)-1))`

**Family:** Skewed double von Mises

This family claims a neuron has two von Mises lobes roughly 180 degrees apart, each with independent amplitude, width, and skew. Most fitted values are plausible for sharp orientation tuning, but k1~37 and k2~33 imply very narrow ~10 degree tuning, d~0.20 rad is a modest offset, and t1~-1.38 is implausibly large and likely degenerate with m, consistent with barely improved held-out error over the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate when unstimulated.
- `a1`: Peak gain/amplitude of the preferred-orientation lobe, degenerate with k1 in trading peak height against width.
- `a2`: Peak gain/amplitude of the opposite-orientation lobe, degenerate with k2 in trading peak height against width.
- `k1`: Concentration/inverse tuning width of the preferred lobe, with larger values meaning narrower tuning.
- `k2`: Concentration/inverse tuning width of the opposite lobe, with larger values meaning narrower tuning.
- `m`: Preferred orientation/mean direction of the main lobe, partly degenerate with t1 which shifts its apparent peak.
- `d`: Angular deviation of the second lobe from exactly opposite the preferred orientation.
- `t1`: Sinusoidal skew/asymmetry of the preferred lobe, with |t1|>1 allowing non-physical negative modulation.
- `t2`: Sinusoidal skew/asymmetry of the opposite lobe.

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

## 8. MSE 2.84359 · 9 parameters · 1 equation(s)

`b + a1*((1+r1)/2*exp(-wrap(theta-m-d1)**2/(2*s**2))+(1-r1)/2*exp(-wrap(theta-m+d1)**2/(2*s**2))) + a2*((1+r2)/2*exp(-wrap(theta-m-pi-d2)**2/(2*s**2))+(1-r2)/2*exp(-wrap(theta-m-pi+d2)**2/(2*s**2)))`

## 9. MSE 2.84452 · 10 parameters · 1 equation(s)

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

## 10. MSE 2.84969 · 8 parameters · 1 equation(s)

`b + a1*(w*exp(-wrap(theta-m-dl)**2/(2*s**2))+(1-w)*exp(-wrap(theta-m-dr)**2/(2*s**2))) + a2*(w*exp(-wrap(theta-m-pi-dl)**2/(2*s**2))+(1-w)*exp(-wrap(theta-m-pi+dr)**2/(2*s**2)))`

## 11. MSE 2.85395 · 6 parameters · 1 equation(s)

`b + 0.5*((a1*exp(-wrap(theta-m)**2/(2*s**2)))+(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))) + sqrt(0.25*((a1*exp(-wrap(theta-m)**2/(2*s**2)))-(a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))**2 + (q*((a1*exp(-wrap(theta-m)**2/(2*s**2)))+(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))))**2)`

## 12. MSE 2.85521 · 6 parameters · 1 equation(s)

`b + a1*0.5*(1+tanh((w-abs(wrap(theta-m)))/t)) + a2*0.5*(1+tanh((w-abs(wrap(theta-m-pi)))/t))`

## 13. MSE 2.85751 · 11 parameters · 1 equation(s)

`b + a1*exp(k1*(1+u1*tanh(sin(theta-m)))*(cos(theta-m-s1*sin(theta-m))-1)) + a2*exp(k2*(1+u2*tanh(sin(theta-m-pi-d)))*(cos(theta-m-pi-d-s2*sin(theta-m-pi-d))-1))`

## 14. MSE 2.85767 · 6 parameters · 1 equation(s)

`b + (a1*exp(-wrap(theta-m)**2/(2*s**2))) + (a2*exp(-wrap(theta-m-pi)**2/(2*s**2))) - (a1*exp(-wrap(theta-m)**2/(2*s**2)))*(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/t`

## 15. MSE 2.86004 · 6 parameters · 1 equation(s)

`b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(1+cos(theta-m))/2)`

**Family:** Double-Gaussian with orientation-dependent divisive suppression

This family claims the neuron has two Gaussian peaks pi apart with shared width and unequal heights, divisively suppressed most strongly near m. The fit is biologically implausible and degenerate because large a1 and k cancel, a1/(1+k) is about 1.46 versus a2 about 1.72 making the antipodal peak slightly larger, and held-out error is essentially identical to the double-Gaussian baseline.

- `m`: Preferred orientation, the angle of the primary tuning peak.
- `b`: Baseline spontaneous firing rate.
- `a1`: Unsuppressed peak gain of the primary peak at m.
- `a2`: Peak gain of the antipodal peak at m+pi, allowing unequal opposite responses.
- `s`: Shared Gaussian tuning width (sigma) of both peaks.
- `k`: Strength of divisive suppression/gain control, maximal at the preferred orientation m.

## 16. MSE 2.86004 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m-s1*sin(theta-m))-1)) + a2*exp(k2*(cos(theta-m-pi-d-s2*sin(theta-m-pi-d))-1))`

**Family:** Skewed offset double von Mises

The family claims each neuron has two von Mises orientation lobes roughly opposite each other, but with independent widths, gains, offsets, and skews. The fitted means imply implausibly narrow lobes with a baseline comparable to peak gain, a large 22-degree opposite-lobe offset and strong one-sided skew, yet held-out error is essentially identical to the simpler double-Gaussian baseline, suggesting degenerate overfitting rather than a real biological improvement.

- `b`: Baseline spontaneous firing rate when untuned to the stimulus.
- `a1`: Peak evoked gain of the primary preferred-orientation lobe.
- `a2`: Peak evoked gain of the opposite lobe, allowing unequal responses 180 degrees apart.
- `k1`: Concentration of the primary lobe, inversely related to its tuning width.
- `k2`: Concentration of the opposite lobe, inversely related to its tuning width, potentially degenerate with a2.
- `m`: Preferred orientation, the center direction of the primary lobe.
- `d`: Deviation of the second lobe from exactly opposite the preferred orientation, capturing non-180-degree symmetry.
- `s1`: Skew or warp of the primary lobe, making its flanks asymmetric and potentially degenerate with m and k1.
- `s2`: Skew or warp of the opposite lobe, making its flanks asymmetric and potentially degenerate with d and k2.

## 17. MSE 2.86097 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m2)/s)**2)`

**Family:** shared-width double-Gaussian tuning curve

This family claims the neuron has a flat baseline plus two Gaussian tuning lobes of equal width, implying bimodal orientation or direction tuning. The fitted values are broadly plausible, with low baseline, a stronger primary peak, a weaker secondary peak about 2.85 rad away, and a narrow width of about 0.17 rad, but the shared width creates amplitude-width degeneracy and held-out error is essentially unchanged from the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of a stimulus.
- `a1`: Peak gain above baseline for the primary preferred orientation or direction.
- `a2`: Peak gain above baseline for the secondary, roughly opposite-direction peak.
- `m`: Preferred orientation or direction of the primary peak.
- `s`: Shared Gaussian tuning width, as a standard deviation, for both peaks.
- `m2`: Preferred orientation or direction of the secondary peak.

## 18. MSE 2.86170 · 7 parameters · 1 equation(s)

`b + ((a1*exp(-wrap(theta-m)**2/(2*s**2)))**p + (a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))**p - tanh(c)*((a1*exp(-wrap(theta-m)**2/(2*s**2)))*(a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))**(p/2))**(1/p)`

## 19. MSE 2.86175 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(2+p)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(2+p))`

**Family:** Double super-Gaussian tuning curve

This family claims the neuron has two symmetric super-Gaussian peaks separated by pi radians with a shared width and shape exponent but different peak gains. The fit is biologically implausible and degenerate because a large shape exponent with a compensating narrow width implies a boxy flat-topped curve with steep flanks and a baseline exceeding the evoked peaks while held-out error is no better than the double-Gaussian baseline.

- `m`: Preferred orientation, the angle of the primary response peak.
- `b`: Baseline or spontaneous firing rate independent of stimulus orientation.
- `a1`: Peak evoked gain above baseline at the preferred orientation.
- `a2`: Peak evoked gain above baseline at the opposite orientation.
- `s`: Tuning width scale controlling falloff from each peak and trading off with the shape exponent.
- `p`: Shape exponent controlling flat-toppedness and flank steepness and trading off with tuning width.

## 20. MSE 2.86182 · 6 parameters · 1 equation(s)

`b + a1*0.5*(exp(-wrap(theta-m-d)**2/(2*s**2))+exp(-wrap(theta-m+d)**2/(2*s**2))) + a2*0.5*(exp(-wrap(theta-m-pi-d)**2/(2*s**2))+exp(-wrap(theta-m-pi+d)**2/(2*s**2)))`

## 21. MSE 2.86239 · 7 parameters · 1 equation(s)

`b + ((a1*exp(-wrap(theta-m)**2/(2*s**2)))**p + (a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))**p + tanh(c)*((a1*exp(-wrap(theta-m)**2/(2*s**2)))*(a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))**(p/2))**(1/p)`

## 22. MSE 2.86245 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi-wrap(d))/s)**2)`

## 23. MSE 2.86353 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(kk*r1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(kk*r2*wrap(theta-m-pi)/s))`

## 24. MSE 2.86383 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi-d*s)/s)**p*exp(k2*wrap(theta-m-pi-d*s)/s))`

## 25. MSE 2.86395 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

**Family:** Double generalized-Gaussian direction-selective tuning curve

The family claims the neuron has two generalized-Gaussian peaks pi apart, allowing direction selectivity via unequal a1 and a2 and non-Gaussian shape via p. The fit is biologically implausible and degenerate, with a very high baseline b=2.28 exceeding a1=1.27, an extreme flat-topped p=4.66 trading off against s=0.26, and no held-out improvement over the double-Gaussian baseline.

- `m`: Preferred orientation/direction of the primary peak.
- `b`: Baseline or spontaneous firing rate independent of stimulus angle.
- `a1`: Peak response gain above baseline at the preferred orientation/direction.
- `a2`: Peak response gain above baseline at the opposite direction, pi radians away.
- `s`: Tuning width or bandwidth of each peak.
- `p`: Shape exponent controlling peakiness versus flat-toppedness and tail falloff.

## 26. MSE 2.86408 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi-pi*tanh(d))/s)**p*exp(k2*wrap(theta-m-pi-pi*tanh(d))/s))`

## 27. MSE 2.86410 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi-d)/s)**p*exp(k2*wrap(theta-m-pi-d)/s))`

## 28. MSE 2.86411 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s+k*abs(wrap(theta-m)/s)**2)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s+k*abs(wrap(theta-m-pi)/s)**2)**p)`

## 29. MSE 2.86419 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k2*wrap(theta-m-pi)/s))`

## 30. MSE 2.86421 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(-k2*wrap(theta-m-pi)/s))`

## 31. MSE 2.86431 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*(abs(wrap(theta-m)/s)*exp(k1*wrap(theta-m)/(p*s)))**p) + a2*exp(-0.5*(abs(wrap(theta-m-pi)/s)*exp(k2*wrap(theta-m-pi)/(p*s)))**p)`

## 32. MSE 2.86436 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi-d)/(s*r))**p*exp(k2*wrap(theta-m-pi-d)/(s*r)))`

## 33. MSE 2.86441 · 7 parameters · 1 equation(s)

`b + ((a1*exp(-wrap(theta-m)**2/(2*s**2)))**p + (a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))**p)**(1/p) + c*sqrt((a1*exp(-wrap(theta-m)**2/(2*s**2)))*(a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))`

## 34. MSE 2.86452 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*(1+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*(1+k*tanh(wrap(theta-m-pi)/s)))`

## 35. MSE 2.86471 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+d))`

**Family:** Asymmetric double super-Gaussian

The family claims a direction-selective neuron with two opposite peaks of independent amplitude and slightly different super-Gaussian shapes but shared width and baseline. The fitted high baseline relative to evoked peaks, boxy p~4.1 tuning, and no held-out improvement over the double-Gaussian baseline make it biologically implausible and suggest s-p-d degeneracy.

- `b`: Baseline spontaneous firing rate in the absence of a tuned stimulus.
- `a1`: Peak evoked gain at the preferred direction m.
- `a2`: Peak evoked gain at the opposite direction m-pi, indexing direction selectivity.
- `s`: Shared tuning width of both peaks.
- `m`: Preferred orientation/direction of the neuron.
- `p`: Shape exponent of the preferred peak, with p=2 Gaussian and p>2 flatter-topped and sharper-edged.
- `d`: Difference in shape exponent for the opposite peak, allowing asymmetric peak shapes; degenerate with p and s in controlling width and sharpness.

## 36. MSE 2.86492 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k*wrap(theta-m-pi)/s))`

**Family:** Skewed double super-Gaussian with opposite-direction peak

The family claims the neuron has a baseline plus two pi-separated peaks of unequal height sharing a width, super-Gaussian shape, and exponential skew. The fitted direction selectivity and narrow width are plausible, but the high baseline relative to peaks, very high p~4.8, and k~0 suggest s-p and b-a trade-offs, a redundant skew term, and no held-out improvement over a double-Gaussian.

- `m`: Preferred orientation/direction of the main tuning peak.
- `b`: Baseline spontaneous firing rate away from preferred orientations.
- `a1`: Peak gain above baseline at the preferred orientation m.
- `a2`: Peak gain above baseline at the opposite orientation m+pi, indexing direction selectivity.
- `s`: Tuning width scale controlling how rapidly the response falls from the peak.
- `p`: Shape exponent controlling peak flatness and flank steepness, with p=2 being Gaussian and p>2 super-Gaussian.
- `k`: Skew parameter controlling asymmetry between the two flanks of each peak.

## 37. MSE 2.86495 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+k*tanh(wrap(theta-m-pi)/s)))`

**Family:** Asymmetric double super-Gaussian

This family claims orientation tuning is pi-periodic with a primary peak and a smaller orthogonal peak sharing a skewed super-Gaussian width and shape. The fit is weakly plausible because k is small and a2<a1, but the high baseline exceeding a1, very large p trading off against s, and worse held-out error than a double Gaussian suggest degenerate, boxy, low-modulation tuning rather than a real improvement.

- `m`: Preferred orientation, the angle of the primary peak.
- `b`: Baseline or spontaneous firing rate when untuned.
- `a1`: Peak gain or amplitude above baseline at the preferred orientation.
- `a2`: Peak gain or amplitude of the secondary peak pi radians away at the orthogonal orientation.
- `s`: Tuning width or scale of both peaks.
- `p`: Shape exponent controlling Gaussian versus flat-topped super-Gaussian tuning sharpness.
- `k`: Flank asymmetry or skew, making one side of tuning steeper than the other.

## 38. MSE 2.86512 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*(1+k*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*(1+k*tanh(wrap(theta-m-pi)/s))))**p)`

## 39. MSE 2.86515 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi-d)/(s+ds))**p*exp(k2*wrap(theta-m-pi-d)/(s+ds)))`

## 40. MSE 2.86545 · 11 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m-s1*sin(theta-m)*(1+u1*cos(theta-m)))-1)) + a2*exp(k2*(cos(theta-m-pi-d-s2*sin(theta-m-pi-d)*(1+u2*cos(theta-m-pi-d)))-1))`

