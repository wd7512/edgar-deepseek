# Frontier session status

- Run: `results/runs/wide-a`
- Episodes: 8 of 320 planned
- Status: exploring
- Distinct fitted equations: 33
- Families: 33
- Distinct idea mechanisms: 3
- Families per parameter count: {5: 3, 6: 10, 7: 5, 8: 10, 9: 2, 10: 2, 12: 1}
- Interpreted equations: 6
- Best family score: 28.5772 (double-Gaussian baseline 28.6452)

## Best equations

- MSE 2.85272, 5 parameters: `b + a1*exp(k*(cos(theta-m)-1)) + a2*exp(k*(-cos(theta-m)-1))`
- MSE 2.85931, 5 parameters: `b + a1*((1+cos(theta-m))/2)**n + a2*((1-cos(theta-m))/2)**n`
- MSE 2.85960, 6 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s)**p) + a2*exp(-(abs(wrap(theta-m-pi))/s)**p)`
- MSE 2.86037, 7 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**p)`
- MSE 2.86138, 8 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s1)**p1) + a2*exp(-(abs(wrap(theta-m-pi))/s2)**p2)`
- MSE 2.86687, 7 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2*exp(-abs(wrap(theta-m-pi))/s2)`
- MSE 2.87384, 7 parameters: `b + a1*exp(-(abs(wrap(theta-m))/s1)**p) + a2/(1+(wrap(theta-m-pi)/s2)**2)`
- MSE 2.87426, 5 parameters: `b + a1/(1+(wrap(theta-m)/s)**2) + a2/(1+(wrap(theta-m-pi)/s)**2)`
- MSE 2.89961, 8 parameters: `b + a1*exp(-0.5*((wrap(theta-m)*(1+q1*tanh(wrap(theta-m)/s1)))/s1)**2) + a2*exp(-0.5*((wrap(theta-m-pi)*(1+q2*tanh(wrap(theta-m-pi)/s2)))/s2)**2)`
- MSE 2.90085, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2)`
- MSE 2.90955, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(d)))**2)`
- MSE 2.91391, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p*(1+k*tanh(wrap(theta-m)/s1)))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p*(1+k*tanh(wrap(theta-m-pi)/s2))))`
- MSE 2.91392, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/s2))))**p)`
- MSE 2.91455, 9 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`
- MSE 2.91512, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k*sin(wrap(theta-m)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k*sin(wrap(theta-m-pi)))))**p)`

Double-Gaussian baseline MSE: 2.85952

