# Frontier session status

- Run: `results/runs/session-a`
- Episodes: 7 of 180 planned
- Status: exploring
- Distinct fitted equations: 26
- Families: 26
- Interpreted equations: 13

## Best equations

- MSE 2.82972, 9 parameters: `b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`
- MSE 2.86050, 6 parameters: `b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`
- MSE 2.86053, 9 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`
- MSE 2.86133, 10 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1+q1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2+q2*tanh(wrap(theta-m-pi)/s2)))`
- MSE 2.86184, 10 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2))))**p2)`
- MSE 2.86208, 10 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1*(1+k1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2*(1+k2*tanh(wrap(theta-m-pi)/s2)))`
- MSE 2.86211, 7 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/(2*s)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/(2*s)))))**p)`
- MSE 2.86223, 6 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`
- MSE 2.86418, 9 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(wrap(theta-m)/s))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(wrap(theta-m-pi)/s))))**p2)`
- MSE 2.86584, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+q1*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+q2*tanh(wrap(theta-m-pi)/s)))`
- MSE 2.86613, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2)`
- MSE 2.86702, 7 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+k*tanh(wrap(theta-m-pi)/s)))`
- MSE 2.86860, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k1*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k2*tanh(wrap(theta-m-pi)/s))))**p)`
- MSE 2.86939, 7 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**p)`
- MSE 2.87075, 7 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p2)`

Double-Gaussian baseline MSE: 2.86027

