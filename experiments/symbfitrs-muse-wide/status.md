# Frontier session status

- Run: `results/runs/wide-b`
- Episodes: 100 of 320 planned
- Status: exploring
- Distinct fitted equations: 352
- Families: 352
- Distinct idea mechanisms: 10
- Families per parameter count: {5: 1, 6: 23, 7: 56, 8: 69, 9: 58, 10: 31, 11: 37, 12: 77}
- Interpreted equations: 108
- Best family score: 28.3902 (double-Gaussian baseline 28.6520)

## Best equations

- MSE 2.82702, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d+ds)-1))`
- MSE 2.82740, 12 parameters: `b + a1*(1+q*sin(theta-m)*(1-cos(theta-m)))*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*(1+q*sin(theta-m-pi-d)*(1-cos(theta-m-pi-d)))*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.82810, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)+q*sin(theta-m)*(1-cos(theta-m))) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)+q*sin(theta-m-pi-d)*(1-cos(theta-m-pi-d))) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.82819, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds)-1))`
- MSE 2.82898, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-0.5*ds)-1))`
- MSE 2.83025, 11 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83096, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`
- MSE 2.83242, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83296, 9 parameters: `b + a1*exp(k1*(1+q1*tanh(3*sin(theta-m)))*(cos(theta-m)-1)) + a2*exp(k2*(1+q2*tanh(3*sin(theta-m-pi-d)))*(cos(theta-m-pi-d)-1))`
- MSE 2.83314, 12 parameters: `b + a1*exp(k1*exp(q*sin(theta-m))*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83369, 12 parameters: `b + a1*exp(k1*exp(q*sin(theta-m))*(cos(theta-m)-1)) - as1*exp(ks1*exp(q*sin(theta-m))*(cos(theta-m)-1)) + a2*exp(k2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1))`
- MSE 2.83401, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*(1+cos(theta-m))/2 + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*(1+cos(theta-m-pi-d))/2`
- MSE 2.83433, 9 parameters: `b + a1*(1+t1*sin(theta-m))*exp(k1*(cos(theta-m)-1)) + a2*(1+t2*sin(theta-m-pi-d))*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83646, 9 parameters: `b + exp(c0 + c1*cos(theta-m-p1) + c2*cos(2*(theta-m-p2)) + c3*cos(3*(theta-m-p3)))`
- MSE 2.83729, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`

Double-Gaussian baseline MSE: 2.86020

