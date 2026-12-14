# Frontier session status

- Run: `results/runs/session-a`
- Episodes: 31 of 180 planned
- Status: exploring
- Distinct fitted equations: 106
- Families: 106
- Distinct idea mechanisms: 7
- Families per parameter count: {6: 12, 7: 12, 8: 6, 9: 23, 10: 7, 11: 24, 12: 22}
- Interpreted equations: 20
- Best family score: 28.3872 (double-Gaussian baseline 28.6527)

## Best equations

- MSE 2.82972, 9 parameters: `b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`
- MSE 2.85805, 9 parameters: `b + a1*exp(k1*(cos(wrap(theta-m1)-q1*sin(wrap(theta-m1)))-1)) + a2*exp(k2*(cos(wrap(theta-m2)-q2*sin(wrap(theta-m2)))-1))`
- MSE 2.85988, 6 parameters: `b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w*exp(-abs(wrap(theta-m))/s)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w*exp(-abs(wrap(theta-m-pi))/s))`
- MSE 2.86050, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`
- MSE 2.86053, 9 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`
- MSE 2.86133, 10 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1+q1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2+q2*tanh(wrap(theta-m-pi)/s2)))`
- MSE 2.86184, 10 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2))))**p2)`
- MSE 2.86208, 10 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1*(1+k1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2*(1+k2*tanh(wrap(theta-m-pi)/s2)))`
- MSE 2.86211, 7 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/(2*s)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/(2*s)))))**p)`
- MSE 2.86222, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m-d/2)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi+d/2)/s)**2)`
- MSE 2.86223, 6 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`
- MSE 2.86280, 7 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k*tanh(wrap(theta-m-pi)/s)))`
- MSE 2.86308, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/s2))))**p)`
- MSE 2.86320, 9 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/(0.7*s1)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/(0.7*s2)))))**p)`
- MSE 2.86418, 9 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(wrap(theta-m)/s))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(wrap(theta-m-pi)/s))))**p2)`

Double-Gaussian baseline MSE: 2.86027

