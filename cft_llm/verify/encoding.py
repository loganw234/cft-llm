"""Exact IEEE 754 encoding/decoding bridge to cft_golden.

Uses cft_golden's exact integer arithmetic and 5.12 character conversions so
fp32, fp64, fp128, and fp256 values never pass through lossy host float64
unless explicitly requested.
"""

from __future__ import annotations

from fractions import Fraction
import importlib

import mpmath

from ..authority import Authority


def _formats_mod(auth: Authority):
    return importlib.import_module("cft_golden.formats")


def _chars_mod(auth: Authority):
    return importlib.import_module("cft_golden.chars")


def get_format(auth: Authority, fmt_name: str):
    formats = _formats_mod(auth).FORMATS
    if fmt_name not in formats:
        raise ValueError(f"unknown format {fmt_name!r}; expected one of {tuple(formats)}")
    return formats[fmt_name]


def get_rounding(auth: Authority, rnd_name: str) -> int:
    sf = auth.softfloat
    by_name = {name: code for code, name in sf.RND_NAMES.items()}
    if rnd_name not in by_name:
        raise ValueError(f"unknown rounding {rnd_name!r}; expected one of {tuple(by_name)}")
    return by_name[rnd_name]


def encode_exact(
    auth: Authority,
    fmt_name: str,
    value: int | Fraction | str,
    rnd_name: str = "rne",
) -> int:
    """Encode an exact int, Fraction, or decimal/hex string into format bit pattern.

    Refuses bare Python floats so callers never silently inject float64 rounding
    errors into fp128/fp256 values.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(
            f"encode_exact refuses {type(value).__name__} ({value!r}); pass int, Fraction, or str"
        )
    fmt = get_format(auth, fmt_name)
    rnd = get_rounding(auth, rnd_name)
    chars = _chars_mod(auth)
    sf = auth.softfloat

    if isinstance(value, str):
        text = value.strip()
        if "/" in text and not text.lower().startswith(("0x", "-0x", "+0x")):
            value = Fraction(text)
        elif text.lower().startswith(("0x", "-0x", "+0x")) and "p" in text.lower():
            bits, _flags = chars.from_hex(fmt, text, rnd)
            return bits
        else:
            bits, _flags = chars.from_decimal(fmt, text, rnd)
            return bits

    if isinstance(value, int):
        bits, _flags = chars.from_decimal(fmt, str(value), rnd)
        return bits

    if isinstance(value, Fraction):
        lang_const = importlib.import_module("cft_golden.lang.constants")
        bits, _flags = lang_const.round_once(fmt, rnd, value)
        return bits

    raise TypeError(f"unsupported exact value type: {type(value).__name__}")


def classify(auth: Authority, fmt_name: str, bits: int) -> str:
    """Return one of 'zero', 'sub', 'norm', 'inf', 'nan'."""
    fmt = get_format(auth, fmt_name)
    return auth.softfloat.unpack(fmt, bits).kind


def is_finite(auth: Authority, fmt_name: str, bits: int) -> bool:
    """True iff bits represent zero, subnormal, or normal (not inf or nan)."""
    return classify(auth, fmt_name, bits) in ("zero", "sub", "norm")


def decode_to_fraction(auth: Authority, fmt_name: str, bits: int) -> Fraction | None:
    """Decode finite encoding to its exact dyadic Fraction; None for inf/nan."""
    fmt = get_format(auth, fmt_name)
    u = auth.softfloat.unpack(fmt, bits)
    if u.kind in ("inf", "nan"):
        return None
    if u.kind == "zero":
        return Fraction(0)
    val = Fraction(u.m, 1) * (Fraction(1 << u.e) if u.e >= 0 else Fraction(1, 1 << (-u.e)))
    return -val if u.sign else val


def decode_to_mpf(auth: Authority, fmt_name: str, bits: int, dps: int = 85) -> mpmath.mpf:
    """Decode encoding to an mpmath.mpf with sufficient precision for fp256."""
    fmt = get_format(auth, fmt_name)
    u = auth.softfloat.unpack(fmt, bits)
    with mpmath.workdps(dps):
        if u.kind == "nan":
            return mpmath.nan
        if u.kind == "inf":
            return -mpmath.inf if u.sign else mpmath.inf
        if u.kind == "zero":
            return mpmath.mpf("-0.0") if u.sign else mpmath.mpf("0.0")
        val = mpmath.ldexp(mpmath.mpf(u.m), u.e)
        return -val if u.sign else val


def flag_names(auth: Authority, flags: int) -> list[str]:
    """Decode 5-bit sticky IEEE exception mask into ordered flag names."""
    sf = auth.softfloat
    mapping = (
        (sf.FLAG_INVALID, "invalid"),
        (sf.FLAG_DIVZERO, "divzero"),
        (sf.FLAG_OVERFLOW, "overflow"),
        (sf.FLAG_UNDERFLOW, "underflow"),
        (sf.FLAG_INEXACT, "inexact"),
    )
    return [name for bit, name in mapping if flags & bit]


def flags_from_names(auth: Authority, names: tuple[str, ...] | list[str]) -> int:
    sf = auth.softfloat
    by_name = {
        "invalid": sf.FLAG_INVALID,
        "divzero": sf.FLAG_DIVZERO,
        "overflow": sf.FLAG_OVERFLOW,
        "underflow": sf.FLAG_UNDERFLOW,
        "inexact": sf.FLAG_INEXACT,
    }
    mask = 0
    for name in names:
        if name not in by_name:
            raise ValueError(f"unknown IEEE flag name {name!r}; expected subset of {tuple(by_name)}")
        mask |= by_name[name]
    return mask
