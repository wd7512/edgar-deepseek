# Frontier session status

- Run: `results/runs/wide-b`
- Episodes: 25 of 320 planned
- Status: exploring
- Distinct fitted equations: 86
- Families: 86
- Distinct idea mechanisms: 8
- Families per parameter count: {6: 13, 7: 27, 8: 11, 9: 13, 10: 7, 11: 12, 12: 3}
- Interpreted equations: 36
- Best family score: 28.4096 (double-Gaussian baseline 28.6520)

## Best equations

- MSE 2.83025, 11 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83096, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`
- MSE 2.83242, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83296, 9 parameters: `b + a1*exp(k1*(1+q1*tanh(3*sin(theta-m)))*(cos(theta-m)-1)) + a2*exp(k2*(1+q2*tanh(3*sin(theta-m-pi-d)))*(cos(theta-m-pi-d)-1))`
- MSE 2.83401, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*(1+cos(theta-m))/2 + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*(1+cos(theta-m-pi-d))/2`
- MSE 2.83433, 9 parameters: `b + a1*(1+t1*sin(theta-m))*exp(k1*(cos(theta-m)-1)) + a2*(1+t2*sin(theta-m-pi-d))*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83729, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.84452, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - c1*exp(k1*r*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - c2*exp(k2*r*(cos(theta-m-pi-d)-1))`
- MSE 2.86004, 6 parameters: `b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(1+cos(theta-m))/2)`
- MSE 2.86004, 9 parameters: `b + a1*exp(k1*(cos(theta-m-s1*sin(theta-m))-1)) + a2*exp(k2*(cos(theta-m-pi-d-s2*sin(theta-m-pi-d))-1))`
- MSE 2.86097, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m2)/s)**2)`
- MSE 2.86175, 6 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(2+p)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(2+p))`
- MSE 2.86353, 9 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(kk*r1*wrap(theta-m)/s)) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(kk*r2*wrap(theta-m-pi)/s))`
- MSE 2.86395, 6 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`
- MSE 2.86411, 7 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s+k*abs(wrap(theta-m)/s)**2)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s+k*abs(wrap(theta-m-pi)/s)**2)**p)`

Double-Gaussian baseline MSE: 2.86020

