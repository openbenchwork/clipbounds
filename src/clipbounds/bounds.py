"""Bounds validation, classification and detection for ClipBounds."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

FLOAT_MAX: dict[str, float] = {
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "float32": 3.4028234663852886e38,
    "float64": 1.7976931348623157e308,
}
INT_RANGE: dict[str, tuple[int, int]] = {
    "int8": (-128, 127),
    "int16": (-32768, 32767),
    "int32": (-2147483648, 2147483647),
    "int64": (-9223372036854775808, 9223372036854775807),
    "uint8": (0, 255),
    "uint16": (0, 65535),
    "uint32": (0, 4294967295),
    "uint64": (0, 18446744073709551615),
}
SUPPORTED_DTYPES: frozenset[str] = frozenset(FLOAT_MAX) | frozenset(INT_RANGE)

_NP_DTYPE_MAP: dict[str, str] = {
    "float16": "float16",
    "float32": "float32",
    "float64": "float64",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "uint8": "uint8",
    "uint16": "uint16",
    "uint32": "uint32",
    "uint64": "uint64",
}
_TORCH_DTYPE_MAP: dict[torch.dtype, str] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.uint8: "uint8",
}
_TORCH_STRING_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
}
_TORCH_NAME_MAP: dict[str, str] = {str(k): v for k, v in _TORCH_DTYPE_MAP.items()}


class BoundsError(ValueError):
    """Structured refusal for invalid bounds or unsupported safe_clip input."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        dtype: str | None = None,
        bounds: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.dtype = dtype
        self.bounds = bounds
        super().__init__(f"{code}: {message}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_type": "BoundsError",
            "error_code": self.code,
            "message": self.message,
            "dtype": self.dtype,
        }


def canonical_dtype(dtype: Any) -> str | None:
    """Return canonical dtype name, or an unsupported marker string."""
    if dtype is None:
        return None
    if isinstance(dtype, np.dtype):
        return _NP_DTYPE_MAP.get(dtype.name, f"unsupported:{dtype.name}")
    if isinstance(dtype, torch.dtype):
        return _TORCH_DTYPE_MAP.get(dtype, f"unsupported:{dtype}")
    if isinstance(dtype, str):
        name = dtype.strip()
        if name in SUPPORTED_DTYPES:
            return name
        if name in _TORCH_NAME_MAP:
            return _TORCH_NAME_MAP[name]
        if name.startswith("torch."):
            short = name[len("torch.") :]
            if short in SUPPORTED_DTYPES or short == "bfloat16":
                return short
        if name.startswith("numpy."):
            short = name[len("numpy.") :]
            if short in SUPPORTED_DTYPES:
                return short
        return f"unsupported:{dtype}"
    return f"unsupported:{type(dtype).__name__}"


def torch_dtype_for(name: str) -> torch.dtype:
    if name not in _TORCH_STRING_MAP:
        raise BoundsError("unsupported_dtype", f"unsupported dtype: {name}", dtype=name)
    return _TORCH_STRING_MAP[name]


def numpy_dtype_for(name: str) -> np.dtype:
    if name not in _NP_DTYPE_MAP:
        raise BoundsError("unsupported_dtype", f"unsupported dtype: {name}", dtype=name)
    return np.dtype(_NP_DTYPE_MAP[name])


def dtype_kind(name: str) -> str:
    return "float" if name in FLOAT_MAX else "int"


def _coerce_bound(value: Any, side: str) -> int | float:
    if isinstance(value, (bool, np.bool_)):
        raise BoundsError(
            "invalid_bound_type",
            f"bound {side} is not a real numeric scalar (bool)",
        )
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    raise BoundsError(
        "invalid_bound_type",
        f"bound {side} is not a real numeric scalar ({type(value).__name__})",
    )


def analyze_bounds(
    min_value: Any,
    max_value: Any,
    dtype: Any = None,
    *,
    require_both: bool = False,
) -> dict[str, Any]:
    """Validate bounds and classify them as valid/equal/inverted/nan/... status."""
    dtype_name = canonical_dtype(dtype) if dtype is not None else None
    dtype_supported = dtype_name is None or dtype_name in SUPPORTED_DTYPES
    base: dict[str, Any] = {
        "kind": "valid",
        "valid": True,
        "code": None,
        "message": "valid finite ordered bounds",
        "finite": True,
        "ordered": True,
        "dtype": dtype_name,
        "dtype_compatible": True if dtype_name is None else dtype_supported,
    }

    def fail(kind: str, code: str, message: str, **extra: Any) -> dict[str, Any]:
        result = dict(base)
        result.update({"kind": kind, "valid": False, "code": code, "message": message})
        result.update(extra)
        return result

    if require_both and (min_value is None or max_value is None):
        return fail(
            "missing",
            "missing_bound",
            "both min and max bounds are required",
            finite=False,
            ordered=None,
        )
    if min_value is None and max_value is None:
        return fail(
            "missing",
            "missing_bound",
            "at least one bound is required",
            finite=False,
            ordered=None,
        )

    try:
        lo = _coerce_bound(min_value, "min") if min_value is not None else None
        hi = _coerce_bound(max_value, "max") if max_value is not None else None
    except BoundsError as exc:
        return fail("invalid_type", exc.code, exc.message, finite=False, ordered=None)

    present = [v for v in (lo, hi) if v is not None]
    if any(isinstance(v, float) and math.isnan(v) for v in present):
        sides = []
        if isinstance(lo, float) and math.isnan(lo):
            sides.append("min")
        if isinstance(hi, float) and math.isnan(hi):
            sides.append("max")
        side_text = " and ".join(sides) if sides else "bound"
        return fail(
            "nan",
            "nan_bound",
            f"{side_text} bound is NaN",
            finite=False,
            ordered=None,
        )
    if any(isinstance(v, float) and math.isinf(v) for v in present):
        sides = []
        if isinstance(lo, float) and math.isinf(lo):
            sides.append("min")
        if isinstance(hi, float) and math.isinf(hi):
            sides.append("max")
        side_text = " and ".join(sides) if sides else "bound"
        return fail(
            "non_finite",
            "non_finite_bound",
            f"{side_text} bound is not finite",
            finite=False,
            ordered=None,
        )

    if lo is not None and hi is not None and lo > hi:
        return fail(
            "inverted",
            "inverted_bounds",
            f"inverted bounds: min {lo} > max {hi}",
            ordered=False,
        )

    if dtype_name is not None and not dtype_supported:
        return fail(
            "unsupported_dtype",
            "unsupported_dtype",
            f"unsupported dtype: {dtype_name}",
            dtype_compatible=False,
        )

    if dtype_name is not None:
        if dtype_kind(dtype_name) == "float":
            limit = FLOAT_MAX[dtype_name]
            for side, value in (("min", lo), ("max", hi)):
                if value is not None and abs(value) > limit:
                    return fail(
                        "out_of_dtype_range",
                        "out_of_dtype_range",
                        f"bound {side} {value} is outside dtype {dtype_name} finite range",
                        dtype_compatible=False,
                    )
        else:
            low_limit, high_limit = INT_RANGE[dtype_name]
            for side, value in (("min", lo), ("max", hi)):
                if value is None:
                    continue
                if isinstance(value, float) and not value.is_integer():
                    return fail(
                        "incompatible_dtype",
                        "incompatible_bound_dtype",
                        f"bound {side} must be integral for dtype {dtype_name}",
                        dtype_compatible=False,
                    )
                int_value = int(value)
                if int_value < low_limit or int_value > high_limit:
                    return fail(
                        "out_of_dtype_range",
                        "out_of_dtype_range",
                        f"bound {side} {int_value} is outside dtype {dtype_name} range",
                        dtype_compatible=False,
                    )

    if lo is not None and hi is not None and lo == hi:
        base.update({"kind": "equal", "message": "valid finite equal bounds"})
    return base


def detect_bounds(min_value: Any, max_value: Any, dtype: Any = None) -> dict[str, Any]:
    """Detector report: flags invalid bounds and collapse risk severity."""
    analysis = analyze_bounds(min_value, max_value, dtype)
    kind = analysis["kind"]
    valid = analysis["valid"]
    collapse_risk = kind in ("inverted", "nan")
    if kind == "non_finite":
        if isinstance(min_value, (int, float)) and min_value == math.inf and max_value is None:
            collapse_risk = True
        if isinstance(max_value, (int, float)) and max_value == -math.inf and min_value is None:
            collapse_risk = True
    flags: list[str] = []
    if not valid:
        flags.append(f"invalid_bounds:{kind}")
    severity = "none"
    if not valid:
        severity = "critical" if kind in ("inverted", "nan") else "high"
    return {
        "bounds": {"min": min_value, "max": max_value},
        "analysis": analysis,
        "flagged": not valid,
        "severity": severity,
        "collapse_risk": collapse_risk,
        "risk_kind": None if valid else kind,
        "reason": analysis["message"],
        "flags": flags,
    }
