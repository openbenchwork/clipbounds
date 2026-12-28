"""Bounds-validated clipping for NumPy/PyTorch and audit reporting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .bounds import (
    SUPPORTED_DTYPES,
    BoundsError,
    analyze_bounds,
    canonical_dtype,
    detect_bounds,
    dtype_kind,
    numpy_dtype_for,
    torch_dtype_for,
)

_SUPPORTED_INPUT_SHAPES = (1, 2)


def encode_value(value: Any) -> Any:
    """Encode nested values into strict-JSON-safe forms (non-finite as strings)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f):
            return "NaN"
        if math.isinf(f):
            return "Infinity" if f > 0 else "-Infinity"
        return f
    if isinstance(value, complex):
        return {
            "real": encode_value(float(value.real)),
            "imag": encode_value(float(value.imag)),
        }
    if isinstance(value, (list, tuple)):
        return [encode_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return encode_value(value.tolist())
    if isinstance(value, torch.Tensor):
        return encode_value(value.detach().cpu().tolist())
    return value


def decode_value(value: Any) -> Any:
    """Decode strict-JSON-safe non-finite markers back to Python floats."""
    if isinstance(value, str):
        if value == "NaN":
            return float("nan")
        if value == "Infinity":
            return float("inf")
        if value == "-Infinity":
            return float("-inf")
        return value
    if isinstance(value, list):
        return [decode_value(v) for v in value]
    if isinstance(value, dict) and set(value) == {"real", "imag"}:
        return complex(decode_value(value["real"]), decode_value(value["imag"]))
    return value


def _validate_input(x: Any) -> tuple[str, str, tuple[int, ...]]:
    if isinstance(x, np.ndarray):
        if x.ndim not in _SUPPORTED_INPUT_SHAPES:
            raise BoundsError(
                "unsupported_shape",
                f"safe_clip supports 1D/2D arrays, got ndim={x.ndim}",
            )
        if x.size == 0:
            raise BoundsError("unsupported_shape", "safe_clip does not accept empty arrays")
        dtype_name = canonical_dtype(x.dtype)
        if dtype_name not in SUPPORTED_DTYPES:
            raise BoundsError(
                "unsupported_dtype",
                f"safe_clip does not support NumPy dtype {x.dtype}",
                dtype=str(x.dtype),
            )
        return "numpy", dtype_name, tuple(int(d) for d in x.shape)
    if isinstance(x, torch.Tensor):
        if x.device.type != "cpu":
            raise BoundsError("unsupported_device", "safe_clip accepts CPU tensors only")
        if x.dim() not in _SUPPORTED_INPUT_SHAPES:
            raise BoundsError(
                "unsupported_shape",
                f"safe_clip supports 1D/2D tensors, got ndim={x.dim()}",
            )
        if x.numel() == 0:
            raise BoundsError("unsupported_shape", "safe_clip does not accept empty tensors")
        dtype_name = canonical_dtype(x.dtype)
        if dtype_name not in SUPPORTED_DTYPES:
            raise BoundsError(
                "unsupported_dtype",
                f"safe_clip does not support torch dtype {x.dtype}",
                dtype=str(x.dtype),
            )
        return "torch", dtype_name, tuple(int(d) for d in x.shape)
    raise BoundsError(
        "unsupported_input",
        f"safe_clip supports numpy.ndarray and torch.Tensor, got {type(x).__name__}",
    )


def _cast_bounds_for_dtype(lo: Any, hi: Any, dtype_name: str) -> tuple[Any, Any]:
    if dtype_kind(dtype_name) == "int":
        return int(lo), int(hi)
    return float(lo), float(hi)


def safe_clip(x: Any, min: Any = None, max: Any = None) -> Any:
    """Clip a 1D/2D NumPy array or CPU torch tensor after validating bounds.

    Bounds must be finite real numeric scalars with ``min <= max`` and
    compatible with the input dtype. Returns a new object of the same library,
    shape, and dtype with exact clipped values. Raises structured
    ``BoundsError`` on invalid/unsupported inputs without mutating ``x``.
    """
    library, dtype_name, _shape = _validate_input(x)
    analysis = analyze_bounds(min, max, dtype_name, require_both=True)
    if not analysis["valid"]:
        raise BoundsError(
            analysis["code"] or "invalid_bounds",
            analysis["message"],
            dtype=dtype_name,
            bounds={"min": min, "max": max},
        )
    lo, hi = _cast_bounds_for_dtype(min, max, dtype_name)
    if library == "numpy":
        return np.clip(x, lo, hi)
    return torch.clamp(x, min=lo, max=hi)


def reference_clip(
    values: Any,
    min_value: Any,
    max_value: Any,
    dtype: str = "float64",
) -> Any:
    """Pure-Python elementwise clip oracle for valid finite ordered bounds."""
    analysis = analyze_bounds(min_value, max_value, dtype, require_both=True)
    if not analysis["valid"]:
        raise ValueError(f"invalid bounds: {analysis['message']}")
    is_int = dtype_kind(dtype) == "int"
    lo = int(min_value) if is_int else float(min_value)
    hi = int(max_value) if is_int else float(max_value)

    def clip_scalar(value: Any) -> Any:
        if value is None:
            return None
        if is_int:
            v = int(value)
            return max(lo, min(v, hi))
        f = float(value)
        if math.isnan(f):
            return float("nan")
        return max(lo, min(f, hi))

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]
        return clip_scalar(node)

    return walk(values)


def _flatten(node: Any) -> list[Any]:
    if isinstance(node, list):
        out: list[Any] = []
        for item in node:
            out.extend(_flatten(item))
        return out
    return [node]


def _collapse_kind(values: Any) -> tuple[bool, str | None]:
    flat = _flatten(decode_value(values))
    if not flat:
        return False, None
    non_nan = []
    all_nan = True
    for value in flat:
        if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
            continue
        all_nan = False
        non_nan.append(value)
    if all_nan:
        return True, "all_nan"
    unique: list[Any] = []
    for value in non_nan:
        if not any(value == seen for seen in unique):
            unique.append(value)
    if len(unique) <= 1:
        return True, "constant_non_nan"
    return False, None


def _make_input(
    values: Any, library: str, dtype_name: str
) -> tuple[Any, str, tuple[int, ...]]:
    if library == "numpy":
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().tolist()
        arr = np.asarray(values, dtype=numpy_dtype_for(dtype_name))
        return arr, canonical_dtype(arr.dtype) or dtype_name, tuple(int(d) for d in arr.shape)
    if isinstance(values, np.ndarray):
        values = values.tolist()
    tensor = torch.tensor(values, dtype=torch_dtype_for(dtype_name))
    return tensor, canonical_dtype(tensor.dtype) or dtype_name, tuple(int(d) for d in tensor.shape)


def _default_call(
    arr: Any,
    library: str,
    min_value: Any,
    max_value: Any,
) -> dict[str, Any]:
    op = "np.clip" if library == "numpy" else "torch.clamp"
    if library == "numpy":
        y = np.clip(arr, min_value, max_value)
        return {
            "operation": op,
            "outcome": "returned",
            "values": encode_value(y),
            "shape": [int(d) for d in y.shape],
            "dtype": canonical_dtype(y.dtype),
        }
    if min_value is not None and max_value is not None:
        y = torch.clamp(arr, min=min_value, max=max_value)
        op = "torch.clamp"
    elif min_value is not None:
        y = torch.clamp_min(arr, min_value)
        op = "torch.clamp_min"
    elif max_value is not None:
        y = torch.clamp_max(arr, max_value)
        op = "torch.clamp_max"
    else:
        raise BoundsError("missing_bound", "at least one bound is required")
    return {
        "operation": op,
        "outcome": "returned",
        "values": encode_value(y),
        "shape": [int(d) for d in y.shape],
        "dtype": canonical_dtype(y.dtype),
    }


def scan_clip(
    values: Any,
    min: Any = None,
    max: Any = None,
    *,
    library: str = "numpy",
    dtype: Any = None,
) -> dict[str, Any]:
    """Audit a score-like array and bounds using real NumPy/PyTorch clip paths."""
    if library not in ("numpy", "torch"):
        raise BoundsError("unsupported_library", f"unsupported library: {library}")
    if isinstance(values, np.ndarray):
        inferred = canonical_dtype(values.dtype) or "float64"
    elif isinstance(values, torch.Tensor):
        inferred = canonical_dtype(values.dtype) or "float64"
    else:
        inferred = None
    dtype_name = canonical_dtype(dtype) if dtype is not None else inferred
    if dtype_name is None:
        dtype_name = "float64"
    if not isinstance(values, (list, tuple, np.ndarray, torch.Tensor)):
        raise BoundsError(
            "unsupported_input",
            f"scan_clip values must be a nested list or array/tensor, got {type(values).__name__}",
        )
    if dtype_name not in SUPPORTED_DTYPES:
        raise BoundsError("unsupported_dtype", f"unsupported dtype: {dtype_name}", dtype=dtype_name)
    try:
        arr, actual_dtype, shape = _make_input(values, library, dtype_name)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise BoundsError("invalid_values", f"could not construct input array: {exc}") from exc
    if len(shape) not in _SUPPORTED_INPUT_SHAPES:
        raise BoundsError(
            "unsupported_shape",
            f"scan_clip supports 1D/2D arrays, got shape {list(shape)}",
        )
    if math.prod(shape) == 0:
        raise BoundsError("unsupported_shape", "scan_clip does not accept empty arrays")

    detection = detect_bounds(min, max, actual_dtype)
    analysis = detection["analysis"]
    bounds_valid = bool(analysis["valid"])
    default_path: dict[str, Any]
    try:
        default_path = _default_call(arr, library, decode_value(min), decode_value(max))
    except Exception as exc:  # expected library refusal for out-of-range torch bounds
        default_path = {
            "operation": "torch.clamp/min/max",
            "outcome": "raised",
            "raised_type": type(exc).__name__,
            "values": None,
            "shape": None,
            "dtype": None,
        }
    collapsed = False
    collapse_kind: str | None = None
    if default_path["outcome"] == "returned" and not bounds_valid:
        collapsed, collapse_kind = _collapse_kind(default_path["values"])

    expected_valid = None
    if bounds_valid and min is not None and max is not None:
        plain_input = encode_value(
            arr.detach().cpu().tolist() if isinstance(arr, torch.Tensor) else arr.tolist()
        )
        try:
            expected_valid = encode_value(
                reference_clip(
                    decode_value(plain_input),
                    decode_value(min),
                    decode_value(max),
                    actual_dtype,
                )
            )
        except (ValueError, TypeError):
            expected_valid = None
    safe_report: dict[str, Any]
    try:
        clipped = safe_clip(arr, decode_value(min), decode_value(max))
        safe_report = {
            "outcome": "ok",
            "values": encode_value(
                clipped.detach().cpu().tolist() if isinstance(clipped, torch.Tensor) else clipped
            ),
            "shape": [int(d) for d in clipped.shape],
            "dtype": canonical_dtype(clipped.dtype),
        }
    except BoundsError as exc:
        safe_report = {
            "outcome": "refused",
            "error_type": "BoundsError",
            "error_code": exc.code,
            "reason": exc.message,
        }

    return {
        "status": "ok",
        "library": library,
        "shape": list(shape),
        "dtype": actual_dtype,
        "bounds": {
            "min": encode_value(decode_value(min)),
            "max": encode_value(decode_value(max)),
        },
        "bounds_analysis": {
            "kind": analysis["kind"],
            "valid": analysis["valid"],
            "code": analysis["code"],
            "message": analysis["message"],
        },
        "flagged": detection["flagged"],
        "severity": detection["severity"],
        "collapse_risk": detection["collapse_risk"],
        "flags": detection["flags"],
        "oracle": {
            "bounds_valid": bounds_valid,
            "expected_values": expected_valid,
            "expected_outcome": (
                "returned" if bounds_valid and expected_valid is not None else "invalid_bounds"
            ),
        },
        "default_path": default_path,
        "collapsed": bool(collapsed),
        "collapse_kind": collapse_kind,
        "safe_clip": safe_report,
    }
