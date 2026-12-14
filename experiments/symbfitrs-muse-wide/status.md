# Frontier session status

- Run: `results/runs/wide-a`
- Episodes: 23 of 320 planned
- Status: exploring
- Distinct fitted equations: 83
- Families: 83
- Distinct idea mechanisms: 6
- Families per parameter count: {5: 6, 6: 23, 7: 18, 8: 11, 9: 3, 10: 3, 11: 2, 12: 17}
- Interpreted equations: 18
- Best family score: 28.4380 (double-Gaussian baseline 28.6452)

## Best equations

- MSE 2.83680, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m2)-1))`
- MSE 2.84982, 7 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s)**p) + a2*exp(-(abs(wrap(theta-m-pi-d))/s)**p)`
- MSE 2.85005, 8 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s)**p) + a2*exp(-(abs(wrap(theta-m-pi-d))/s)**p) + a3*exp(-(abs(wrap(theta-m-pi-d/2))/s)**p)`
- MSE 2.85215, 6 parameters: `b + A*tanh((a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/A)`
- MSE 2.85272, 5 parameters: `b + a1*exp(k*(cos(theta-m)-1)) + a2*exp(k*(-cos(theta-m)-1))`
- MSE 2.85288, 6 parameters: `b + A*(1-exp(-(a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/A))`
- MSE 2.85509, 7 parameters: `b + a1/(1+(abs(wrap(theta-m))/s)**p) + a2/(1+(abs(wrap(theta-m-pi-d))/s)**p)`
- MSE 2.85841, 6 parameters: `b + A*(a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(A + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))`
- MSE 2.85931, 5 parameters: `b + a1*((1+cos(theta-m))/2)**n + a2*((1-cos(theta-m))/2)**n`
- MSE 2.85960, 6 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s)**p) + a2*exp(-(abs(wrap(theta-m-pi))/s)**p)`
- MSE 2.86023, 6 parameters: `b + a1*(1+tanh(wrap(theta-m)/s))*(1-tanh(wrap(theta-m)/s))/4 + a2*(1+tanh(wrap(theta-m-pi-d)/s))*(1-tanh(wrap(theta-m-pi-d)/s))/4`
- MSE 2.86037, 7 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**p)`
- MSE 2.86138, 8 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s1)**p1) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**p2)`
- MSE 2.86397, 7 parameters: `b + A*tanh((a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/A) + c*tanh((a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/A)**3`
- MSE 2.86401, 6 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

Double-Gaussian baseline MSE: 2.85952

