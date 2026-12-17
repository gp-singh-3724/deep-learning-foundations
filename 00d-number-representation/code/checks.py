"""Checks every claim in the number-representation recap (00d). Run from the repo root:
    .venv/bin/python 00d-number-representation/code/checks.py
"""
import struct

import numpy as np

ok_all = True


def ok(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(f"  {'✓' if cond else '✗'} {msg}")


def f32_bits(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]


def bits_f32(b):
    return struct.unpack(">f", struct.pack(">I", b))[0]


def s1_binary():
    print("§1 Binary and hexadecimal")
    ok(int("1101", 2) == 13, "1101₂ = 8 + 4 + 0 + 1 = 13")
    ok(format(200, "08b") == "11001000", f"200 = {format(200, '08b')}₂ (8 bits)")
    ok(hex(200) == "0xc8" and 0xC8 == 200, "200 = 0xC8: one hex digit = 4 bits (1100 1000 → C 8)")
    ok(2 ** 8 == 256, "n bits can hold 2ⁿ different patterns: 8 bits → 256")


def s2_unsigned():
    print("§2 Unsigned integers (uint8)")
    ok(np.iinfo(np.uint8).min == 0 and np.iinfo(np.uint8).max == 255, "uint8 holds 0..255: exactly an MNIST pixel")
    ok(int(np.array(250, np.uint8) + np.array(10, np.uint8)) == 4, "250 + 10 in uint8 = 4 (wraps around: overflow, no error!)")


def s3_twos():
    print("§3 Signed integers: two's complement (int8)")
    ok(np.iinfo(np.int8).min == -128 and np.iinfo(np.int8).max == 127, "int8 holds −128..127")
    v = np.array([0b11111111, 0b10000000, 0b01111111], np.uint8).view(np.int8)
    ok(list(v) == [-1, -128, 127], "bit patterns 11111111 = −1, 10000000 = −128, 01111111 = 127")
    neg = (~np.int8(5) + np.int8(1)).astype(np.int8)
    ok(int(neg) == -5, "negate = flip all bits and add 1:  ~5 + 1 = −5")
    ok(int(np.array([100], np.int8).view(np.uint8)[0] ^ 0x80) == 228 and
       int(np.array([228], np.uint8).view(np.int8)[0]) == -28, "flip the top bit of +100 → −28 (an error of 128)")
    ok(int(np.array([100], np.uint8)[0] ^ 0x01) == 101, "flip the lowest bit of 100 → 101 (an error of 1)")


def s4_fixed():
    print("§4 Fixed point")
    x = 1.40625; q = round(x * 2 ** 5)                         # Q2.5 in 8 bits: 2 integer, 5 fraction (+ sign)
    ok(q == 45 and q / 32 == 1.40625, "1.40625 in Q2.5 = integer 45, meaning 45 / 2⁵")
    ok(np.isclose(abs(round(0.1 * 32) / 32 - 0.1), 0.00625), "0.1 in Q2.5 = 3/32 = 0.09375: rounding error 0.00625 (step 1/32)")
    s = 0.02; w = np.array([0.31, -0.07, 1.2]); q = np.clip(np.round(w / s), -128, 127)
    ok(list(q) == [16, -4, 60] and np.allclose(q * s, [0.32, -0.08, 1.2]),
       "int8 quantization = fixed point with any scale: w ≈ 0.02 × [16, −4, 60]")


def s5_float():
    print("§5 Floating point (IEEE 754)")
    b = f32_bits(0.15625)
    sign, exp, man = b >> 31, (b >> 23) & 0xFF, b & 0x7FFFFF
    ok((sign, exp, man) == (0, 124, 0x200000), "0.15625 = 0 | 01111100 | 0100…0  → (+1) × 2^(124−127) × 1.25")
    ok(1.25 * 2 ** -3 == 0.15625, "1.25 × 2⁻³ = 0.15625")
    ok(0.1 + 0.2 != 0.3 and abs(0.1 + 0.2 - 0.3) < 1e-16, "0.1 + 0.2 ≠ 0.3 (0.1 has no exact binary form)")
    ok(np.finfo(np.float32).eps == 2 ** -23, f"float32 epsilon = 2⁻²³ ≈ {np.finfo(np.float32).eps:.2e} (≈ 7 decimal digits)")
    ok(np.finfo(np.float16).eps == 2 ** -10 and np.finfo(np.float16).max == 65504, "float16: eps 2⁻¹⁰ ≈ 1e-3, max 65,504")
    with np.errstate(over="ignore"):
        big = np.float32(3e38) * np.float32(10)
    ok(np.isinf(big) and abs(float(np.finfo(np.float32).max) - 3.4e38) < 1e37, "float32 max ≈ 3.4e38; beyond it → inf")
    ok(float(np.float32(16777216) + np.float32(1)) == 16777216.0, "float32: 2²⁴ + 1 = 2²⁴ (the 1 is lost: spacing there is 2)")
    bf16 = lambda x: bits_f32(f32_bits(x) & 0xFFFF0000)
    ok(abs(bf16(3.14159265) - 3.140625) < 1e-9 and bf16(1e38) > 9e37,
       "bfloat16 = float32's top 16 bits: π → 3.140625 (less precise) but keeps the range up to ~3e38")


def s6_flips():
    print("§6 Bit flips")
    w = 0.05; b = f32_bits(w)
    flipped = {i: bits_f32(b ^ (1 << i)) for i in range(32)}
    ok(flipped[31] == -float(np.float32(0.05)), "float32 0.05, flip bit 31 (sign) → −0.05")
    ok(flipped[30] > 1e36, f"float32 0.05, flip bit 30 (top exponent bit) → {flipped[30]:.2e}: one flip, a giant weight")
    ok(abs(flipped[0] - 0.05) < 1e-8, "float32 0.05, flip bit 0 (lowest mantissa) → change < 1e-8: harmless")
    q = np.array([round(0.05 / 0.02)], np.int8).view(np.uint8)[0]          # 0.05 with scale 0.02 → integer 2 (≈0.04)
    vals = [int(np.array([q ^ (1 << i)], np.uint8).view(np.int8)[0]) * 0.02 for i in range(8)]
    ok(max(abs(v - 0.04) for v in vals) == 2.56, "int8 (scale 0.02): the worst single flip (bit 7) changes the weight by 2.56: bounded")
    n, ber = 13002 * 32, 1e-6
    ok(abs(n * ber - 0.416) < 1e-3, f"13,002 float32 weights = {n:,} bits; at bit-error rate 1e-6 expect {n * ber:.3f} flips")
    ok(abs((1 - ber) ** n - np.exp(-n * ber)) < 1e-4,
       f"P(no flip at all) = (1 − p)ⁿ ≈ e^(−np) = {(1 - ber) ** n:.3f}")


for s in [s1_binary, s2_unsigned, s3_twos, s4_fixed, s5_float, s6_flips]:
    s()
print("\nAll claims checked. ✓" if ok_all else "\nSOME CLAIMS FAILED ✗")
