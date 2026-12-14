# Frontier session status

- Run: `results/runs/wide-b`
- Episodes: 74 of 320 planned
- Status: exploring
- Distinct fitted equations: 258
- Families: 258
- Distinct idea mechanisms: 9
- Families per parameter count: {6: 23, 7: 43, 8: 59, 9: 38, 10: 24, 11: 28, 12: 43}
- Interpreted equations: 72
- Best family score: 28.3902 (double-Gaussian baseline 28.6520)

## Best equations

- MSE 2.82702, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d+ds)-1))`
- MSE 2.82819, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds)-1))`
- MSE 2.82898, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-0.5*ds)-1))`
- MSE 2.83025, 11 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83096, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`
- MSE 2.83242, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83296, 9 parameters: `b + a1*exp(k1*(1+q1*tanh(3*sin(theta-m)))*(cos(theta-m)-1)) + a2*exp(k2*(1+q2*tanh(3*sin(theta-m-pi-d)))*(cos(theta-m-pi-d)-1))`
- MSE 2.83401, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*(1+cos(theta-m))/2 + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*(1+cos(theta-m-pi-d))/2`
- MSE 2.83433, 9 parameters: `b + a1*(1+t1*sin(theta-m))*exp(k1*(cos(theta-m)-1)) + a2*(1+t2*sin(theta-m-pi-d))*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83729, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.84359, 9 parameters: `b + a1*((1+r1)/2*exp(-wrap(theta-m-d1)**2/(2*s**2))+(1-r1)/2*exp(-wrap(theta-m+d1)**2/(2*s**2))) + a2*((1+r2)/2*exp(-wrap(theta-m-pi-d2)**2/(2*s**2))+(1-r2)/2*exp(-wrap(theta-m-pi+d2)**2/(2*s**2)))`
- MSE 2.84452, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - c1*exp(k1*r*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - c2*exp(k2*r*(cos(theta-m-pi-d)-1))`
- MSE 2.84969, 8 parameters: `b + a1*(w*exp(-wrap(theta-m-dl)**2/(2*s**2))+(1-w)*exp(-wrap(theta-m-dr)**2/(2*s**2))) + a2*(w*exp(-wrap(theta-m-pi-dl)**2/(2*s**2))+(1-w)*exp(-wrap(theta-m-pi+dr)**2/(2*s**2)))`
- MSE 2.85333, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1/(1+ks1*(1-cos(theta-m-ds))) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2/(1+ks2*(1-cos(theta-m-pi-d+ds)))`
- MSE 2.85395, 6 parameters: `b + 0.5*((a1*exp(-wrap(theta-m)**2/(2*s**2)))+(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))) + sqrt(0.25*((a1*exp(-wrap(theta-m)**2/(2*s**2)))-(a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))**2 + (q*((a1*exp(-wrap(theta-m)**2/(2*s**2)))+(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))))**2)`

Double-Gaussian baseline MSE: 2.86020

