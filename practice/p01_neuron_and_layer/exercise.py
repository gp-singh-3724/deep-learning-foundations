"""P01 - Neuron and layer (3Blue1Brown Chapter 1).

Fill in every TODO using NumPy only. Then run the checker from the repo root:
    .venv/bin/python practice/p01_neuron_and_layer/check.py

Rules: no copying from 01-3blue1brown-neural-networks/code/nn_from_scratch.py. Write it yourself; that is the point.
"""
import numpy as np


def sigmoid(z):
    """sigma(z) = 1 / (1 + e^(-z)). Must work for a number AND for a whole NumPy array (element by element)."""
    # TODO
    return 1 / (1 + np.exp(-z))


def neuron(a, w, b):
    """ONE neuron.
    a: activations of the previous layer, shape (n,)
    w: this neuron's weights, shape (n,)
    b: this neuron's bias, a number
    return: sigma(w . a + b), a number
    """
    # TODO
    return sigmoid(np.dot(w,a)+b)


def layer(a, W, b):
    """A WHOLE layer at once, using one matrix-vector product (no Python loop over neurons).
    a: shape (n_in,)
    W: shape (n_out, n_in)  - row j = weights INTO neuron j
    b: shape (n_out,)
    return: shape (n_out,)
    """
    # TODO
    return sigmoid(np.dot(W,a)+b)

def forward(x, Ws, bs):
    """The whole network: apply `layer` once per (W, b) pair, feeding each output into the next layer.
    x:  input, shape (784,)
    Ws: list of weight matrices, bs: list of bias vectors
    return: the output layer's activations
    """
    # TODO
    a = x
    for W,b in zip(Ws,bs):
        a = layer(a,W,b)
    return a

def count_params(sizes):
    """Number of weights + biases for a fully connected network with these layer sizes.
    Example: count_params([784, 16, 16, 10]) must be 13002.
    """
    # TODO
    raise NotImplementedError


def init_params(sizes, seed=0):
    """Random starting weights, scaled N(0, 1/n_in) (Xavier); biases zero.
    Return (Ws, bs) with Ws[i].shape == (sizes[i+1], sizes[i]) and bs[i].shape == (sizes[i+1],).
    Use rng = np.random.default_rng(seed).
    """
    # TODO
    rng = np.random.default_rng(seed)
    