"""Checker for P00d. Run from the repo root:  .venv/bin/python practice/p00d_number_representation/check.py"""
import os
import random
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exercise as ex  # noqa: E402

passed, total = 0, 0
random.seed(0)


def test(name, fn, hint):
    global passed, total
    total += 1
    try:
        fn(); passed += 1; print(f"  PASS  {name}")
    except NotImplementedError:
        print(f"  TODO  {name}  (not written yet)")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}\n        {type(e).__name__}: {e}\n        hint: {hint}")


def eq(a, b, what):
    assert a == b, f"{what}: yours {a!r}, expected {b!r}"


def f32(x):
    return float(np.float32(x))


def t_bin():
    for n, bits in [(13, 8), (0, 4), (200, 8), (255, 8), (1, 1), (1000, 10)]:
        eq(ex.to_binary(n, bits), format(n, f"0{bits}b"), f"to_binary({n}, {bits})")
    for n in random.sample(range(4096), 20):
        eq(ex.from_binary(format(n, "012b")), n, f"from_binary('{format(n, '012b')}')")


def t_int8():
    for v in range(-128, 128):
        p = int(np.array([v], np.int8).view(np.uint8)[0])
        eq(ex.int8_encode(v), p, f"int8_encode({v})"); eq(ex.int8_decode(p), v, f"int8_decode({p})")


def t_quant():
    eq(ex.quantize([0.31, -0.07, 1.2], 0.02), [16, -4, 60], "quantize([0.31, -0.07, 1.2], 0.02)")
    eq(ex.quantize([5.0, -5.0], 0.02), [127, -128], "clipping to -128..127")
    out = ex.dequantize([16, -4, 60], 0.02)
    assert np.allclose(out, [0.32, -0.08, 1.2]), f"dequantize: yours {out}"


def t_fields():
    eq(ex.float32_fields(0.15625), (0, 124, 2097152), "float32_fields(0.15625)")
    for x in [0.05, -3.75, 1.0, 123456.789, -1e-20]:
        b = struct.unpack(">I", struct.pack(">f", x))[0]
        eq(ex.float32_fields(x), (b >> 31, (b >> 23) & 0xFF, b & 0x7FFFFF), f"float32_fields({x})")
        s, e, m = ex.float32_fields(x)
        assert abs(ex.float32_value(s, e, m) - f32(x)) <= 1e-7 * abs(f32(x)), f"float32_value round trip for {x}"


def t_flip_f():
    for x in [0.05, -2.5, 1e-3]:
        for k in [0, 10, 22, 23, 30, 31]:
            b = struct.unpack(">I", struct.pack(">f", x))[0] ^ (1 << k)
            exp = struct.unpack(">f", struct.pack(">I", b))[0]
            got = ex.flip_bit_float32(x, k)
            assert got == exp, f"flip_bit_float32({x}, {k}): yours {got}, expected {exp}"
    assert ex.flip_bit_float32(0.05, 30) > 1e36, "flipping bit 30 of 0.05 should give a giant number"


def t_flip_i():
    eq(ex.flip_bit_int8(100, 7), -28, "flip_bit_int8(100, 7)")
    eq(ex.flip_bit_int8(100, 0), 101, "flip_bit_int8(100, 0)")
    eq(ex.flip_bit_int8(-1, 7), 127, "flip_bit_int8(-1, 7)")


def t_stats():
    e, p0 = ex.flip_stats(416064, 1e-6)
    assert abs(e - 0.416064) < 1e-9, f"expected flips: yours {e}"
    assert abs(p0 - (1 - 1e-6) ** 416064) < 1e-12 and abs(p0 - 0.6597) < 1e-3, f"P(no flip): yours {p0}"


print("P00d - number representation")
test("to_binary / from_binary", t_bin, "build the string from n % 2 and n // 2, then reverse; parse with value = 2*value + bit")
test("int8_encode / int8_decode", t_int8, "encode: x if x >= 0 else x + 256;  decode: p if p < 128 else p - 256")
test("quantize / dequantize", t_quant, "max(-128, min(127, round(w / s)))")
test("float32_fields / float32_value", t_fields, "sign = bits >> 31; exponent = (bits >> 23) & 0xFF; mantissa = bits & 0x7FFFFF")
test("flip_bit_float32", t_flip_f, "bits ^ (1 << k), then struct back to a float")
test("flip_bit_int8", t_flip_i, "int8_decode(int8_encode(x) ^ (1 << k))")
test("flip_stats", t_stats, "expected = n * p;  P(none) = (1 - p) ** n")
print(f"\n{passed}/{total} passed" + ("  -> P00d complete!" if passed == total else ""))
