"""P00d - Number representation (recap 00d).

Write each function YOURSELF. Allowed: plain Python arithmetic and bit operators (>>, <<, &, |, ^), and `struct`
ONLY where a docstring says so. Not allowed: bin(), format(..., 'b'), int(s, 2), numpy's .view().
Run from the repo root:
    .venv/bin/python practice/p00d_number_representation/check.py

Rules: don't read 00d-number-representation/code/checks.py until the checker passes.
"""
import struct


def to_binary(n, bits):
    """Non-negative integer n → a string of exactly `bits` characters '0'/'1'.  to_binary(13, 8) == '00001101'.
    Hint: n % 2 is the lowest bit; n // 2 shifts right.  (README §1)"""
    # TODO
    raise NotImplementedError


def from_binary(s):
    """'00001101' → 13.  (README §1)"""
    # TODO
    raise NotImplementedError


def int8_encode(x):
    """A value -128..127 → its 8-bit two's-complement pattern as an integer 0..255.  int8_encode(-1) == 255.
    (README §3)"""
    # TODO
    raise NotImplementedError


def int8_decode(p):
    """A pattern 0..255 → the int8 value it stands for.  int8_decode(128) == -128.  (README §3)"""
    # TODO
    raise NotImplementedError


def quantize(ws, s):
    """List of float weights and a scale s → list of integers round(w / s), clipped to -128..127.  (README §4)"""
    # TODO
    raise NotImplementedError


def dequantize(qs, s):
    """List of integers → list of floats q * s.  (README §4)"""
    # TODO
    raise NotImplementedError


def float32_fields(x):
    """Return (sign, exponent, mantissa) of x stored as float32, as three integers.
    You MAY use: bits = struct.unpack('>I', struct.pack('>f', x))[0]   (the 32 raw bits as one integer).
    Then extract the fields with >> and &.  float32_fields(0.15625) == (0, 124, 2097152).  (README §5)"""
    # TODO
    raise NotImplementedError


def float32_value(sign, exponent, mantissa):
    """The inverse, using the formula  (-1)^sign × (1 + mantissa / 2^23) × 2^(exponent − 127).
    (Normal numbers only: exponent between 1 and 254.)  (README §5)"""
    # TODO
    raise NotImplementedError


def flip_bit_float32(x, k):
    """Return x (as float32) with bit k flipped (k = 0 lowest mantissa bit … 31 sign).
    You MAY use struct to go from float to the 32 raw bits and back.  (README §6)"""
    # TODO
    raise NotImplementedError


def flip_bit_int8(x, k):
    """Return the int8 value x with bit k (0..7) flipped. Use your int8_encode / int8_decode.  (README §6)"""
    # TODO
    raise NotImplementedError


def flip_stats(n_bits, p):
    """Each of n_bits flips independently with probability p. Return (expected number of flips, P(no flip at all)),
    computing P exactly as (1 - p) ** n_bits.  (README §6)"""
    # TODO
    raise NotImplementedError
