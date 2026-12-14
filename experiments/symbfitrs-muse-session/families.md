# Equation families

## Accuracy and complexity front

- MSE 2.82972, score 28.3872, 9 parameters: `b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`
- MSE 2.86050, score 28.6650, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`

## 1. MSE 2.82972 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`

## 2. MSE 2.86050 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`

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

## 20. MSE 2.87075 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p2)`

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

## 36. MSE 2.98525 · 11 parameters · 1 equation(s)

`b+a1*exp(-0.5*abs(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))))**p1)+a2*exp(-0.5*abs(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))))**p2)`

## 37. MSE 3.00582 · 12 parameters · 1 equation(s)

`b+a1*exp(-0.5*abs(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))*(1+v*tanh(wrap(theta-m1)/s1))))**p1)+a2*exp(-0.5*abs(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))*(1+v*tanh(wrap(theta-m2)/s2))))**p2)`

## 38. MSE 3.01584 · 11 parameters · 1 equation(s)

`b+a1*exp(-0.5*(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))*(1+v1*tanh(wrap(theta-m1)/s1))))**2)+a2*exp(-0.5*(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))*(1+v2*tanh(wrap(theta-m2)/s2))))**2)`

## 39. MSE 3.03576 · 12 parameters · 1 equation(s)

`b+a1*exp(-0.5*abs(wrap(theta-m1)/(s1*(1+(r1-1)*(wrap(theta-m1)>=0))*(1+v*tanh(wrap(theta-m1)/s1))))**(p+dp*(wrap(theta-m1)>=0)))+a2*exp(-0.5*abs(wrap(theta-m2)/(s2*(1+(r2-1)*(wrap(theta-m2)>=0))*(1+v*tanh(wrap(theta-m2)/s2))))**(p+dp*(wrap(theta-m2)>=0)))`

## 40. MSE 3.04551 · 11 parameters · 1 equation(s)

`b + a1*exp(-abs(wrap(theta-m1)/s1)**(p1+q1*tanh(wrap(theta-m1)/s1))) + a2*exp(-abs(wrap(theta-m2)/s2)**(p2+q2*tanh(wrap(theta-m2)/s2)))`

