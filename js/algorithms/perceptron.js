// The perceptron: one neuron with two inputs that says yes or no, and learns only from its mistakes.
// A neuron is { w: [weight 1, weight 2], b: bias }.

/** Weigh the inputs, add them up with the bias, and fire if the sum is above zero. */
export const fires = (n, x) => (n.w[0] * x[0] + n.w[1] * x[1] + n.b > 0 ? 1 : 0);

/** The perceptron rule (Rosenblatt, 1958): change nothing when right, otherwise add or take away the inputs. */
export function correct(n, x, y) {
  const error = y - fires(n, x);
  return error ? { w: [n.w[0] + error * x[0], n.w[1] + error * x[1]], b: n.b + error } : n;
}
