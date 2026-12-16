"""P05 - Build your own autograd engine (try this BEFORE Karpathy's first video, "building micrograd").

In P03 you wrote backprop BY HAND for one specific network. Here you write a tiny engine that does it
AUTOMATICALLY for any expression built from + * ** tanh relu, then build a neural network on top of it.

Run from the repo root:
    .venv/bin/python practice/p05_autograd_engine/check.py

THE IDEA
    Every number is a `Value`. When you combine Values (a * b), the result remembers
      - which Values it came from (its children), and
      - a small function `_backward` that, once the result's .grad is known, ADDS the right amount to each child's
        .grad (the chain rule: child.grad += local derivative * out.grad).
    `backward()` on the final Value sets its grad to 1, then calls every node's `_backward` in the right order
    (a node only after every node that uses it). That's all backprop is.

    Two traps the checker tests:  a value used twice (a * a, or a + a)  and  a value reached by two paths.

Rules: don't watch the video or read other implementations until the checker passes. Use only `math` and `random`.
"""
import math
import random


class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None     # pushes self.grad to the children; set by the operation that made it
        self._prev = set(_children)
        self._op = _op                    # for printing / debugging only

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ---------------------------------------------------------------- the operations (write these)
    def __add__(self, other):
        """self + other. `other` may be a plain number: wrap it with Value(other) first."""
        # TODO
        raise NotImplementedError

    def __mul__(self, other):
        """self * other (other may be a plain number)."""
        # TODO
        raise NotImplementedError

    def __pow__(self, k):
        """self ** k, where k is a plain int or float (not a Value)."""
        # TODO
        raise NotImplementedError

    def tanh(self):
        # TODO
        raise NotImplementedError

    def relu(self):
        # TODO
        raise NotImplementedError

    def backward(self):
        """Fill .grad of every Value this one depends on.
        1. Put all the nodes in an order where each node comes AFTER its children (a topological order).
        2. Set self.grad = 1.
        3. Go through that order BACKWARDS, calling each node's _backward()."""
        # TODO
        raise NotImplementedError

    # ---------------------------------------------------------------- given: built from your operations
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other ** -1

    def __rtruediv__(self, other):
        return other * self ** -1


# -------------------------------------------------------------------- a neural network built from Values
class Neuron:
    def __init__(self, nin, nonlin=True):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin                  # True: tanh at the end; False: plain weighted sum (for the output)

    def __call__(self, x):
        """x: a list of numbers or Values. Return  tanh(w · x + b)  (or just w · x + b if not nonlin)."""
        # TODO
        raise NotImplementedError

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout, nonlin=True):
        self.neurons = [Neuron(nin, nonlin) for _ in range(nout)]

    def __call__(self, x):
        """Return a list with every neuron's output (a single Value if the layer has exactly one neuron)."""
        # TODO
        raise NotImplementedError

    def parameters(self):
        # TODO: every parameter of every neuron, in one flat list
        raise NotImplementedError


class MLP:
    def __init__(self, nin, nouts):
        """MLP(2, [8, 8, 1]): 2 inputs, two hidden layers of 8, one output. The LAST layer has nonlin=False."""
        sizes = [nin] + nouts
        self.layers = [Layer(sizes[i], sizes[i + 1], nonlin=(i < len(nouts) - 1)) for i in range(len(nouts))]

    def __call__(self, x):
        # TODO: pass x through every layer in turn
        raise NotImplementedError

    def parameters(self):
        # TODO
        raise NotImplementedError


def train(model, xs, ys, steps=200, lr=0.05):
    """Gradient descent with YOUR engine. Each step:
        1. forward: predictions for every x in xs
        2. loss = mean squared error between predictions and ys (a single Value)
        3. set every parameter's grad to 0  (why is this needed? write the answer in a comment)
        4. loss.backward()
        5. move every parameter:  p.data -= lr * p.grad
    Return the list of loss values (plain floats), one per step."""
    # TODO
    raise NotImplementedError
