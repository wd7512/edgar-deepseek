# Frontier session status

- Run: `results/runs/wide-b`
- Episodes: 58 of 320 planned
- Status: exploring
- Distinct fitted equations: 204
- Families: 204
- Distinct idea mechanisms: 9
- Families per parameter count: {6: 23, 7: 37, 8: 51, 9: 29, 10: 21, 11: 19, 12: 24}
- Interpreted equations: 60
- Best family score: 28.4096 (double-Gaussian baseline 28.6520)

## Best equations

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
- MSE 2.85395, 6 parameters: `b + 0.5*((a1*exp(-wrap(theta-m)**2/(2*s**2)))+(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))) + sqrt(0.25*((a1*exp(-wrap(theta-m)**2/(2*s**2)))-(a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))**2 + (q*((a1*exp(-wrap(theta-m)**2/(2*s**2)))+(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))))**2)`
- MSE 2.85521, 6 parameters: `b + a1*0.5*(1+tanh((w-abs(wrap(theta-m)))/t)) + a2*0.5*(1+tanh((w-abs(wrap(theta-m-pi)))/t))`
- MSE 2.85751, 11 parameters: `b + a1*exp(k1*(1+u1*tanh(sin(theta-m)))*(cos(theta-m-s1*sin(theta-m))-1)) + a2*exp(k2*(1+u2*tanh(sin(theta-m-pi-d)))*(cos(theta-m-pi-d-s2*sin(theta-m-pi-d))-1))`
- MSE 2.85767, 6 parameters: `b + (a1*exp(-wrap(theta-m)**2/(2*s**2))) + (a2*exp(-wrap(theta-m-pi)**2/(2*s**2))) - (a1*exp(-wrap(theta-m)**2/(2*s**2)))*(a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/t`
- MSE 2.86004, 6 parameters: `b + (a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+k*(1+cos(theta-m))/2)`

Double-Gaussian baseline MSE: 2.86020

