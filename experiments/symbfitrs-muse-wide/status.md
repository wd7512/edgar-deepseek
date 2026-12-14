# Frontier session status

- Run: `results/runs/wide-b`
- Episodes: 7 of 320 planned
- Status: exploring
- Distinct fitted equations: 27
- Families: 27
- Distinct idea mechanisms: 5
- Families per parameter count: {6: 10, 7: 7, 9: 2, 10: 2, 11: 5, 12: 1}
- Interpreted equations: 24
- Best family score: 28.4096 (double-Gaussian baseline 28.6520)

## Best equations

- MSE 2.83025, 11 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83096, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`
- MSE 2.83242, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83401, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*(1+cos(theta-m))/2 + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*(1+cos(theta-m-pi-d))/2`
- MSE 2.83729, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.84452, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - c1*exp(k1*r*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - c2*exp(k2*r*(cos(theta-m-pi-d)-1))`
- MSE 2.86004, 6 parameters: `b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(1+cos(theta-m))/2)`
- MSE 2.86097, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m2)/s)**2)`
- MSE 2.86175, 6 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(2+p)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(2+p))`
- MSE 2.86395, 6 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`
- MSE 2.87033, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi-d)/s)**2)`
- MSE 2.87405, 7 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p2)`
- MSE 2.87779, 7 parameters: `b + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)) - c*(exp(-wrap(theta-m-pi/2)**2/(2*s2**2))+exp(-wrap(theta-m-3*pi/2)**2/(2*s2**2)))`
- MSE 2.90739, 6 parameters: `b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(exp(-wrap(theta-m)**2/(2*s**2))+exp(-wrap(theta-m-pi)**2/(2*s**2))))`
- MSE 2.93508, 7 parameters: `b + a1/(1+(sin((theta-m)/2)/w1)**2) + a2/(1+(sin((theta-m-pi-d)/2)/w2)**2)`

Double-Gaussian baseline MSE: 2.86020

