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

## 4. MSE 2.83401 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*(1+cos(theta-m))/2 + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*(1+cos(theta-m-pi-d))/2`

## 5. MSE 2.83729 · 7 parameters · 1 equation(s)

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

## 6. MSE 2.84452 · 10 parameters · 1 equation(s)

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

## 7. MSE 2.86004 · 6 parameters · 1 equation(s)

`b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(1+cos(theta-m))/2)`

## 8. MSE 2.86097 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m2)/s)**2)`

## 9. MSE 2.86175 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(2+p)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(2+p))`

## 10. MSE 2.86395 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

## 11. MSE 2.87033 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi-d)/s)**2)`

## 12. MSE 2.87405 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p2)`

## 13. MSE 2.87779 · 7 parameters · 1 equation(s)

`b + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)) - c*(exp(-wrap(theta-m-pi/2)**2/(2*s2**2))+exp(-wrap(theta-m-3*pi/2)**2/(2*s2**2)))`

## 14. MSE 2.90739 · 6 parameters · 1 equation(s)

`b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(exp(-wrap(theta-m)**2/(2*s**2))+exp(-wrap(theta-m-pi)**2/(2*s**2))))`

## 15. MSE 2.93508 · 7 parameters · 1 equation(s)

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

## 16. MSE 2.94079 · 11 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1/(1+ks1*(1-cos(theta-m))) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2/(1+ks2*(1-cos(theta-m-pi-d)))`

## 17. MSE 2.95518 · 7 parameters · 1 equation(s)

`b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(exp(-wrap(theta-m)**2/(2*s**2))+exp(-wrap(theta-m-pi)**2/(2*s**2)))**p)`

## 18. MSE 2.95934 · 7 parameters · 1 equation(s)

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

## 19. MSE 2.96078 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*r))**2)`

**Family:** Asymmetric double-Gaussian with opposite peak

This family claims the neuron has a primary orientation-tuned Gaussian peak plus a second, independently scaled Gaussian peak exactly 180 degrees opposite on a flat baseline. The fit is biologically implausible and degenerate, with a negative baseline and the opposite peak larger and about 5.4x broader than the primary peak so a2, r and b trade off as a near-constant pedestal, and held-out error worse than the double-Gaussian baseline.

- `m`: Preferred orientation, the location of the primary tuning peak.
- `b`: Baseline or spontaneous firing rate offset.
- `a1`: Peak gain/amplitude of the primary Gaussian above baseline.
- `a2`: Peak gain/amplitude of the secondary Gaussian opposite the preferred orientation.
- `s`: Tuning width (standard deviation) of the primary Gaussian.
- `r`: Width ratio of the secondary Gaussian relative to the primary, giving width s*r.

## 20. MSE 2.96127 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s+d))**2)`

**Family:** Asymmetric double-Gaussian with opposite-orientation peak

This family claims a neuron has a main tuned peak plus a distinct weaker and broader peak exactly opposite in orientation on top of a baseline. The fitted values are biologically implausible and degenerate, with a high baseline trading off against very broad overlapping widths and a small opposite amplitude, and held-out error is worse than the symmetric double-Gaussian baseline.

- `m`: Preferred orientation, the center of the main tuning peak.
- `b`: Baseline or spontaneous firing rate far from preferred orientations.
- `a1`: Peak gain or amplitude of the main preferred-orientation component.
- `a2`: Peak gain or amplitude of the smaller opposite-orientation component.
- `s`: Tuning width, the standard deviation of the main Gaussian peak.
- `d`: Extra broadening of the opposite peak relative to the main peak.

## 21. MSE 2.97763 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s2)**2)`

**Family:** Asymmetric double-Gaussian orientation tuning

This family claims a neuron has two independent Gaussian tuning bumps pi apart, allowing asymmetric or direction-selective responses to opposite orientations. The fitted values are biologically implausible and degenerate, with a very high baseline (2.90) exceeding the modulations and extremely broad widths (s1=1.18, s2=1.63 rad) that overlap heavily and trade off against baseline and amplitude, implying almost untuned cells.

- `m`: Preferred orientation, the angle of the primary response peak.
- `b`: Baseline or spontaneous firing rate in the absence of orientation tuning.
- `a1`: Peak gain or amplitude of the response at the preferred orientation.
- `a2`: Peak gain or amplitude of the response at the opposite, anti-preferred orientation pi radians away.
- `s1`: Tuning width, the Gaussian standard deviation around the preferred orientation.
- `s2`: Tuning width, the Gaussian standard deviation around the opposite orientation.

## 22. MSE 2.97809 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(-w)))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(w)))**2)`

## 23. MSE 3.38282 · 11 parameters · 1 equation(s)

`b + a1/(1+(cl1+(cr1-cl1)*(wrap(theta-m)>0))*(1-cos(theta-m)))**p1 + a2/(1+(cl2+(cr2-cl2)*(wrap(theta-m-pi-off)>0))*(1-cos(theta-m-pi-off)))**p2`

## 24. MSE 3.40743 · 11 parameters · 1 equation(s)

`b + a1/(1+(abs(wrap(theta-m))/(wl1+(wr1-wl1)*(wrap(theta-m)>0)))**p1) + a2/(1+(abs(wrap(theta-m-pi-off))/(wl2+(wr2-wl2)*(wrap(theta-m-pi-off)>0)))**p2)`

**Family:** Asymmetric double rational tuning

This family claims each neuron has two asymmetric, heavy-tailed peaks roughly 180 degrees apart, with independent left/right widths and sharpnesses for each peak. The fitted values are largely implausible and degenerate, with wl1=2.11 and wl2=3.87 rad making the left sides almost flat and trading off against baseline and amplitudes, extreme left-right asymmetry, and held-out error worse than the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate far from any peak.
- `a1`: Peak gain above baseline of the primary preferred-orientation peak.
- `a2`: Peak gain above baseline of the secondary, opposite-orientation peak.
- `m`: Preferred orientation, i.e. the location of the primary peak.
- `off`: Deviation of the secondary peak from exactly opposite the primary peak.
- `wl1`: Left half-width of the primary peak.
- `wr1`: Right half-width of the primary peak.
- `wl2`: Left half-width of the secondary peak.
- `wr2`: Right half-width of the secondary peak.
- `p1`: Falloff sharpness or tail exponent of the primary peak.
- `p2`: Falloff sharpness or tail exponent of the secondary peak.

## 25. MSE 3.43634 · 12 parameters · 1 equation(s)

`b + a1*exp(-(kl1+(kr1-kl1)*(wrap(theta-m)>0))*(1-cos(theta-m))**(p/2)) - sa*exp(-ks*(1-cos(theta-m))) + a2*exp(-(kl2+(kr2-kl2)*(wrap(theta-m-pi-off)>0))*(1-cos(theta-m-pi-off))**(p/2))`

## 26. MSE 3.48880 · 11 parameters · 1 equation(s)

`b + a1*exp(-(kl1+(kr1-kl1)*(wrap(theta-m)>0))*(1-cos(theta-m))**(p1/2)) + a2*exp(-(kl2+(kr2-kl2)*(wrap(theta-m-pi-off)>0))*(1-cos(theta-m-pi-off))**(p2/2))`

**Family:** Asymmetric double generalized von Mises

This family claims each neuron has a primary tuning lobe and a secondary opposite lobe, each with independently asymmetric flanks and generalized von Mises shape, with the secondary lobe allowed to deviate from exactly 180 degrees. The fitted values are biologically implausible and degenerate, with roughly fourfold left-right width asymmetry, a near-equal second lobe making the preferred direction ambiguous, and k trading off against p, and the model generalizes worse than the simpler double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of orientation drive.
- `a1`: Peak response amplitude above baseline of the primary preferred-orientation lobe.
- `a2`: Peak response amplitude above baseline of the secondary opposite-orientation lobe.
- `m`: Preferred orientation angle of the primary lobe.
- `off`: Angular offset of the secondary lobe from exactly opposite the primary lobe, indexing imperfect 180-degree periodicity.
- `kl1`: Inverse tuning width or sharpness of the left flank of the primary lobe, trading off against p1 in setting effective width.
- `kr1`: Inverse tuning width or sharpness of the right flank of the primary lobe, trading off against p1 in setting effective width.
- `kl2`: Inverse tuning width or sharpness of the left flank of the secondary lobe, trading off against p2 in setting effective width.
- `kr2`: Inverse tuning width or sharpness of the right flank of the secondary lobe, trading off against p2 in setting effective width.
- `p1`: Shape or peakedness exponent of the primary lobe, with 2 giving a von Mises form and trading off against kl1 and kr1.
- `p2`: Shape or peakedness exponent of the secondary lobe, with 2 giving a von Mises form and trading off against kl2 and kr2.

## 27. MSE 3.56447 · 7 parameters · 1 equation(s)

`b + a1*exp(-wrap(theta-m)**2/(2*s**2))/(1+k1*exp(-wrap(theta-m)**2/(2*s**2))+k2*exp(-wrap(theta-m-pi)**2/(2*s**2))) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))/(1+k2*exp(-wrap(theta-m-pi)**2/(2*s**2))+k1*exp(-wrap(theta-m)**2/(2*s**2)))`

