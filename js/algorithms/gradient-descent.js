// One-variable functions with exact slopes, for the gradient descent laboratory.
export const CURVES = {
  bowl: { name: 'Bowl', f: (x) => 0.5 * x * x + 0.4, d: (x) => x, tex: 'f(x) = \\tfrac12 x^2 + 0.4', code: '0.5 * x**2 + 0.4', slope: 'x', start: -3.2, rate: 0.3, domain: [-4, 4], top: 9 },
  valleys: { name: 'Two valleys', f: (x) => 0.09 * x ** 4 - 0.9 * x * x + 0.35 * x + 3.6, d: (x) => 0.36 * x ** 3 - 1.8 * x + 0.35, tex: 'f(x) = 0.09x^4 - 0.9x^2 + 0.35x + 3.6', code: '0.09*x**4 - 0.9*x**2 + 0.35*x + 3.6', slope: '0.36*x**3 - 1.8*x + 0.35', start: 3.5, rate: 0.12, domain: [-4, 4], top: 9 },
  plateau: { name: 'Plateau', f: (x) => 5 - 4.4 * Math.exp(-0.5 * (x - 1.2) ** 2), d: (x) => 4.4 * (x - 1.2) * Math.exp(-0.5 * (x - 1.2) ** 2), tex: 'f(x) = 5 - 4.4\\,e^{-(x-1.2)^2/2}', code: '5 - 4.4*np.exp(-0.5*(x-1.2)**2)', slope: '4.4*(x-1.2)*np.exp(-0.5*(x-1.2)**2)', start: -2.4, rate: 0.3, domain: [-4, 4], top: 9 },
};
export const descend = (curve, x, rate) => x - rate * curve.d(x);
/** Slope estimated from two nearby heights, used to check the exact one. */
export const numericSlope = (f, x, h = 1e-5) => (f(x + h) - f(x - h)) / (2 * h);
