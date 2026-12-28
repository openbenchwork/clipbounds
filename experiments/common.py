"""Shared deterministic fixtures, independent oracle and encoding helpers for ClipBounds."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REPORTS = ROOT / "reports"
EVIDENCE_FILES = ("calls.json", "repairs.json", "findings.md")
MANIFEST_NAME = "evidence-sha256.json"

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
SUPPORTED_DTYPES = frozenset(FLOAT_MAX) | frozenset(INT_RANGE)
SUPPORTED_INPUT_KINDS = frozenset({"numpy_ndarray", "torch_tensor"})

NAN = float("nan")
INF = float("inf")
NINF = float("-inf")

ARRAYS: list[dict[str, Any]] = [
    {
        "array_id": "array-f64-1d-finite",
        "dtype": "float64",
        "shape": [4],
        "values": [-2.0, 0.0, 0.5, 4.0],
    },
    {
        "array_id": "array-f64-1d-special",
        "dtype": "float64",
        "shape": [5],
        "values": [-2.0, NAN, 0.5, INF, NINF],
    },
    {
        "array_id": "array-f64-2d-finite",
        "dtype": "float64",
        "shape": [2, 3],
        "values": [[-1.5, 0.25, 3.0], [2.0, -3.0, 1.25]],
    },
    {
        "array_id": "array-f64-2d-special",
        "dtype": "float64",
        "shape": [2, 3],
        "values": [[-2.0, NAN, 4.0], [INF, NINF, 0.5]],
    },
    {
        "array_id": "array-f32-1d-finite",
        "dtype": "float32",
        "shape": [4],
        "values": [-2.0, 0.0, 0.5, 4.0],
    },
    {
        "array_id": "array-f32-1d-special",
        "dtype": "float32",
        "shape": [5],
        "values": [-2.0, NAN, 0.5, INF, NINF],
    },
    {
        "array_id": "array-f32-2d-special",
        "dtype": "float32",
        "shape": [2, 3],
        "values": [[-2.0, NAN, 4.0], [INF, NINF, 0.5]],
    },
    {
        "array_id": "array-f64-1d-seeded",
        "dtype": "float64",
        "shape": [6],
        "values": [-0.75, 0.125, 2.5, -1.25, 3.75, 0.0],
    },
    {
        "array_id": "array-i32-1d-finite",
        "dtype": "int32",
        "shape": [4],
        "values": [-5, 0, 3, 10],
    },
    {
        "array_id": "array-i32-2d-finite",
        "dtype": "int32",
        "shape": [2, 2],
        "values": [[-2, 5], [0, 9]],
    },
]
ARRAYS_BY_ID = {item["array_id"]: item for item in ARRAYS}
FLOAT_ARRAY_IDS = [
    item["array_id"] for item in ARRAYS if item["dtype"] in ("float32", "float64")
]
FLOAT32_ARRAY_IDS = [item["array_id"] for item in ARRAYS if item["dtype"] == "float32"]
INT_ARRAY_IDS = [item["array_id"] for item in ARRAYS if item["dtype"] == "int32"]


def encode_value(value: Any) -> Any:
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
        return {"real": encode_value(float(value.real)), "imag": encode_value(float(value.imag))}
    if isinstance(value, (list, tuple)):
        return [encode_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return encode_value(value.tolist())
    if isinstance(value, torch.Tensor):
        return encode_value(value.detach().cpu().tolist())
    return value


def decode_value(value: Any) -> Any:
    if isinstance(value, str):
        if value == "NaN":
            return NAN
        if value == "Infinity":
            return INF
        if value == "-Infinity":
            return NINF
        return value
    if isinstance(value, list):
        return [decode_value(v) for v in value]
    if isinstance(value, dict) and set(value) == {"real", "imag"}:
        return complex(decode_value(value["real"]), decode_value(value["imag"]))
    return value


def flatten_values(node: Any) -> list[Any]:
    if isinstance(node, list):
        out: list[Any] = []
        for item in node:
            out.extend(flatten_values(item))
        return out
    return [node]


def nested_map(node: Any, fn: Any) -> Any:
    if isinstance(node, list):
        return [nested_map(item, fn) for item in node]
    return fn(node)


def _is_bound_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def classify_bounds_oracle(
    min_value: Any,
    max_value: Any,
    dtype: str | None,
    *,
    require_both: bool = False,
) -> dict[str, Any]:
    """Independent bounds classifier used by evidence checks and runner summaries."""
    if require_both and (min_value is None or max_value is None):
        return {"kind": "missing", "valid": False, "code": "missing_bound"}
    if min_value is None and max_value is None:
        return {"kind": "missing", "valid": False, "code": "missing_bound"}
    for value in (min_value, max_value):
        if value is not None and not _is_bound_number(value):
            return {"kind": "invalid_type", "valid": False, "code": "invalid_bound_type"}
    present = [v for v in (min_value, max_value) if v is not None]
    if any(isinstance(v, float) and math.isnan(v) for v in present):
        return {"kind": "nan", "valid": False, "code": "nan_bound"}
    if any(isinstance(v, float) and math.isinf(v) for v in present):
        return {"kind": "non_finite", "valid": False, "code": "non_finite_bound"}
    if min_value is not None and max_value is not None and min_value > max_value:
        return {"kind": "inverted", "valid": False, "code": "inverted_bounds"}
    if dtype is not None and dtype not in SUPPORTED_DTYPES:
        return {"kind": "unsupported_dtype", "valid": False, "code": "unsupported_dtype"}
    if dtype is not None:
        if dtype in FLOAT_MAX:
            limit = FLOAT_MAX[dtype]
            for value in present:
                if abs(value) > limit:
                    return {
                        "kind": "out_of_dtype_range",
                        "valid": False,
                        "code": "out_of_dtype_range",
                    }
        else:
            low, high = INT_RANGE[dtype]
            for value in present:
                if isinstance(value, float) and not value.is_integer():
                    return {
                        "kind": "incompatible_dtype",
                        "valid": False,
                        "code": "incompatible_bound_dtype",
                    }
                int_value = int(value)
                if int_value < low or int_value > high:
                    return {
                        "kind": "out_of_dtype_range",
                        "valid": False,
                        "code": "out_of_dtype_range",
                    }
    if min_value is not None and max_value is not None and min_value == max_value:
        return {"kind": "equal", "valid": True, "code": None}
    return {"kind": "valid", "valid": True, "code": None}


def expected_call(spec: dict[str, Any]) -> dict[str, Any]:
    """Independent expected outcome for one real NumPy/PyTorch call spec."""
    library = spec["library"]
    dtype = spec["dtype"]
    input_values = decode_value(spec["input_values"])
    min_value = decode_value(spec["bounds"]["min"])
    max_value = decode_value(spec["bounds"]["max"])
    shape = list(spec["shape"])
    bounds_info = classify_bounds_oracle(min_value, max_value, dtype)
    kind = bounds_info["kind"]
    has_min = min_value is not None
    has_max = max_value is not None

    if library == "torch" and kind == "out_of_dtype_range":
        allowed = ["RuntimeError"] if dtype in FLOAT_MAX else ["OverflowError", "RuntimeError"]
        return {
            "outcome": "raised",
            "allowed_types": allowed,
            "bounds_kind": kind,
            "bounds_valid": False,
        }

    eff_min = min_value
    eff_max = max_value
    eff_has_min = has_min
    eff_has_max = has_max
    if kind == "out_of_dtype_range" and library == "numpy":
        if dtype in FLOAT_MAX:
            limit = FLOAT_MAX[dtype]
            if eff_min is not None and abs(eff_min) > limit:
                eff_min = NINF if eff_min < 0 else INF
            if eff_max is not None and abs(eff_max) > limit:
                eff_max = NINF if eff_max < 0 else INF
        else:
            low, high = INT_RANGE[dtype]
            if eff_min is not None and eff_min < low:
                eff_has_min = False
            if eff_max is not None and eff_max > high:
                eff_has_max = False

    is_nan_bound = kind == "nan"

    def clip_scalar(value: Any) -> Any:
        if is_nan_bound:
            return NAN if dtype in FLOAT_MAX else value
        if dtype in FLOAT_MAX:
            f = float(value)
            if math.isnan(f):
                return NAN
            if eff_has_min:
                lo = float(eff_min)
                f = max(f, lo)
            if eff_has_max:
                hi = float(eff_max)
                f = min(f, hi)
            return f
        v = int(value)
        if eff_has_min:
            v = max(v, int(eff_min))
        if eff_has_max:
            v = min(v, int(eff_max))
        return v

    expected_values = nested_map(input_values, clip_scalar)
    return {
        "outcome": "returned",
        "values": encode_value(expected_values),
        "shape": shape,
        "dtype": dtype,
        "bounds_kind": kind,
        "bounds_valid": bool(bounds_info["valid"]),
    }


def compare_call_row(row: dict[str, Any]) -> dict[str, Any]:
    """Recompute oracle agreement and independent classification for one call row."""
    spec = {
        "library": row["library"],
        "operation": row["operation"],
        "dtype": row["dtype"],
        "shape": row["shape"],
        "input_values": row["input"],
        "bounds": row["bounds"],
    }
    expected = expected_call(spec)
    bounds_kind = expected["bounds_kind"]
    bounds_valid = expected["bounds_valid"]
    outcome = row.get("outcome")
    if expected["outcome"] == "raised":
        oracle_agrees = outcome == "raised" and row.get("raised_type") in expected["allowed_types"]
        collapse_kind = None
        collapsed = False
    else:
        oracle_agrees = bool(
            outcome == "returned"
            and row.get("output") == expected["values"]
            and row.get("output_shape") == expected["shape"]
            and row.get("output_dtype") == expected["dtype"]
        )
        collapsed = False
        collapse_kind = None
        if outcome == "returned" and not bounds_valid:
            collapse_kind = collapse_kind_of(row.get("output"))
            collapsed = collapse_kind is not None
    return {
        "expected": expected,
        "bounds_kind": bounds_kind,
        "bounds_valid": bounds_valid,
        "oracle_agrees": bool(oracle_agrees),
        "collapsed": bool(collapsed),
        "collapse_kind": collapse_kind,
    }


def collapse_kind_of(values: Any) -> str | None:
    flat = flatten_values(values)
    if not flat:
        return None
    non_nan: list[Any] = []
    all_nan = True
    for value in flat:
        decoded = decode_value(value)
        if isinstance(decoded, float) and math.isnan(decoded):
            continue
        all_nan = False
        non_nan.append(decoded)
    if all_nan:
        return "all_nan"
    unique: list[Any] = []
    for value in non_nan:
        if not any(value == seen for seen in unique):
            unique.append(value)
    if len(unique) <= 1:
        return "constant_non_nan"
    return None


def generate_call_specs() -> list[dict[str, Any]]:
    """Deterministic call matrix over real NumPy/PyTorch clip/clamp operations."""
    float_scenarios: list[tuple[str, Any, Any]] = [
        ("valid", -1.0, 2.0),
        ("valid-low", 0.0, 1.0),
        ("equal", 1.0, 1.0),
        ("equal-zero", 0.0, 0.0),
        ("inverted", 2.0, -1.0),
        ("inverted-wide", 3.0, -2.0),
        ("inverted-narrow", 1.0, 0.0),
        ("inverted-half", 0.5, -0.5),
        ("nan-min", NAN, 2.0),
        ("nan-max", -1.0, NAN),
        ("nan-both", NAN, NAN),
        ("nonfinite-low", NINF, 2.0),
        ("nonfinite-high", 0.0, INF),
        ("nonfinite-both", NINF, INF),
    ]
    int_scenarios: list[tuple[str, Any, Any]] = [
        ("valid", -2, 4),
        ("valid-2", 0, 5),
        ("equal", 3, 3),
        ("equal-zero", 0, 0),
        ("inverted", 4, -2),
        ("inverted-2", 8, 2),
        ("out-of-range", -10**20, 10**20),
    ]
    f32_out_scenarios: list[tuple[str, Any, Any]] = [
        ("out-of-range-high", -1e40, 1e40),
        ("out-of-range-one-side", -1e40, 1.0),
    ]
    one_sided_arrays = [
        "array-f64-1d-finite",
        "array-f64-2d-special",
        "array-f32-1d-finite",
        "array-f32-1d-special",
    ]
    min_bounds: list[tuple[str, Any]] = [
        ("valid-zero", 0.0),
        ("valid-neg", -1.0),
        ("nan", NAN),
        ("pos-inf", INF),
    ]
    max_bounds: list[tuple[str, Any]] = [
        ("valid-two", 2.0),
        ("valid-one", 1.0),
        ("nan", NAN),
        ("neg-inf", NINF),
    ]
    specs: list[dict[str, Any]] = []

    def add(
        array_id: str,
        library: str,
        operation: str,
        scenario: str,
        min_value: Any,
        max_value: Any,
    ) -> None:
        arr = ARRAYS_BY_ID[array_id]
        specs.append(
            {
                "array_id": array_id,
                "library": library,
                "operation": operation,
                "scenario": scenario,
                "dtype": arr["dtype"],
                "shape": arr["shape"],
                "input_values": encode_value(arr["values"]),
                "bounds": {
                    "min": encode_value(min_value),
                    "max": encode_value(max_value),
                },
            }
        )

    for array_id in FLOAT_ARRAY_IDS:
        for scenario, lo, hi in float_scenarios:
            add(array_id, "numpy", "np.clip", scenario, lo, hi)
            add(array_id, "torch", "torch.clamp", scenario, lo, hi)
    for array_id in FLOAT32_ARRAY_IDS:
        for scenario, lo, hi in f32_out_scenarios:
            add(array_id, "numpy", "np.clip", scenario, lo, hi)
            add(array_id, "torch", "torch.clamp", scenario, lo, hi)
    for array_id in INT_ARRAY_IDS:
        for scenario, lo, hi in int_scenarios:
            add(array_id, "numpy", "np.clip", scenario, lo, hi)
            add(array_id, "torch", "torch.clamp", scenario, lo, hi)
    for array_id in one_sided_arrays:
        for scenario, lo in min_bounds:
            add(array_id, "numpy", "np.clip", f"min-{scenario}", lo, None)
            add(array_id, "torch", "torch.clamp_min", f"min-{scenario}", lo, None)
        for scenario, hi in max_bounds:
            add(array_id, "numpy", "np.clip", f"max-{scenario}", None, hi)
            add(array_id, "torch", "torch.clamp_max", f"max-{scenario}", None, hi)

    for index, spec in enumerate(specs):
        spec["call_id"] = f"call-{index:04d}"
    return specs


def _valid_scenarios_for_array(array_id: str) -> list[tuple[str, Any, Any]]:
    arr = ARRAYS_BY_ID[array_id]
    if arr["dtype"] in FLOAT_MAX:
        return [("valid", -1.0, 2.0), ("valid-low", 0.0, 1.0), ("equal", 1.0, 1.0), ("equal-zero", 0.0, 0.0)]
    return [("valid", -2, 4), ("valid-2", 0, 5), ("equal", 3, 3), ("equal-zero", 0, 0)]


def generate_repair_cases() -> list[dict[str, Any]]:
    """Deterministic valid controls and invalid/unsupported safe_clip refusals."""
    cases: list[dict[str, Any]] = []
    counter = 0

    def add_supported(
        case_kind: str,
        array_id: str,
        library: str,
        min_value: Any,
        max_value: Any,
    ) -> None:
        nonlocal counter
        arr = ARRAYS_BY_ID[array_id]
        cases.append(
            {
                "repair_id": f"repair-{counter:04d}",
                "case_kind": case_kind,
                "library": library,
                "input_kind": "numpy_ndarray" if library == "numpy" else "torch_tensor",
                "dtype": arr["dtype"],
                "shape": arr["shape"],
                "input_values": encode_value(arr["values"]),
                "bounds": {"min": encode_value(min_value), "max": encode_value(max_value)},
            }
        )
        counter += 1

    for array_id in ARRAYS_BY_ID:
        for _scenario, lo, hi in _valid_scenarios_for_array(array_id):
            add_supported("valid", array_id, "numpy", lo, hi)
            add_supported("valid", array_id, "torch", lo, hi)

    inverted_arrays = [
        "array-f64-1d-finite",
        "array-f64-2d-special",
        "array-f32-1d-finite",
        "array-i32-1d-finite",
    ]
    for array_id in inverted_arrays:
        arr = ARRAYS_BY_ID[array_id]
        variants = (
            [(2.0, -1.0), (3.0, -2.0)]
            if arr["dtype"] in FLOAT_MAX
            else [(4, -2), (8, 2)]
        )
        for lo, hi in variants:
            add_supported("invalid_bounds", array_id, "numpy", lo, hi)
            add_supported("invalid_bounds", array_id, "torch", lo, hi)

    nan_arrays = [
        "array-f64-1d-finite",
        "array-f64-2d-special",
        "array-f32-1d-finite",
        "array-f32-1d-special",
    ]
    for array_id in nan_arrays:
        for lo, hi in [(NAN, 2.0), (-1.0, NAN), (NAN, NAN)]:
            add_supported("invalid_bounds", array_id, "numpy", lo, hi)
            add_supported("invalid_bounds", array_id, "torch", lo, hi)

    nonfinite_arrays = ["array-f64-1d-finite", "array-f32-2d-special"]
    for array_id in nonfinite_arrays:
        for lo, hi in [(NINF, 2.0), (0.0, INF)]:
            add_supported("invalid_bounds", array_id, "numpy", lo, hi)
            add_supported("invalid_bounds", array_id, "torch", lo, hi)

    for array_id in ["array-f32-1d-finite", "array-f32-2d-special"]:
        add_supported("invalid_bounds", array_id, "numpy", -1e40, 1e40)
        add_supported("invalid_bounds", array_id, "torch", -1e40, 1e40)
    for array_id in ["array-i32-1d-finite"]:
        add_supported("invalid_bounds", array_id, "numpy", -10**20, 10**20)
        add_supported("invalid_bounds", array_id, "torch", -10**20, 10**20)

    for library in ("numpy", "torch"):
        for bad_lo, bad_hi in [
            ("1.0", 2.0),
            (True, 2.0),
            (1 + 2j, 2.0),
            (None, 2.0),
            (0.0, None),
            (None, None),
        ]:
            add_supported("invalid_bounds", "array-f64-1d-finite", library, bad_lo, bad_hi)
        add_supported("invalid_bounds", "array-i32-1d-finite", library, 1.5, 3.0)

    unsupported_inputs: list[tuple[str, str, str, Any, Any]] = [
        ("python_list", "numpy", "float64", [-1.0, 2.0], 1.0),
        ("python_tuple", "torch", "float64", (-1.0, 2.0), 1.0),
        ("python_scalar", "numpy", "float64", 3.0, 1.0),
        ("numpy_3d", "numpy", "float64", [[[-1.0, 2.0], [0.0, 1.0]]], 1.0),
        ("torch_3d", "torch", "float32", [[[-1.0, 2.0], [0.0, 1.0]]], 1.0),
        ("numpy_complex", "numpy", "complex64", [1 + 2j, 3 + 0j], 1.0),
        ("torch_complex", "torch", "complex64", [1 + 2j, 3 + 0j], 1.0),
        ("numpy_bool", "numpy", "bool", [True, False], 1.0),
        ("torch_bool", "torch", "bool", [True, False], 1.0),
        ("numpy_object", "numpy", "object", ["a", "b"], 1.0),
        ("numpy_string", "numpy", "str", ["a", "b"], 1.0),
        ("numpy_empty", "numpy", "float64", [], 1.0),
        ("torch_empty", "torch", "float32", [], 1.0),
        ("numpy_scalar", "numpy", "float64", 3.0, 1.0),
        ("torch_scalar", "torch", "float32", 3.0, 1.0),
        ("python_none", "numpy", "float64", None, 1.0),
    ]
    for kind, library, dtype, raw_values, bound in unsupported_inputs:
        cases.append(
            {
                "repair_id": f"repair-{counter:04d}",
                "case_kind": "unsupported_input",
                "library": library,
                "input_kind": kind,
                "dtype": dtype,
                "shape": list(np.asarray(raw_values).shape) if raw_values is not None else [],
                "input_values": encode_value(raw_values),
                "bounds": {"min": encode_value(-bound), "max": encode_value(bound)},
            }
        )
        counter += 1
    return cases


def build_repair_input(case: dict[str, Any]) -> Any:
    """Build the actual Python/NumPy/Torch object used for one safe_clip repair row."""
    kind = case["input_kind"]
    values = decode_value(case["input_values"])
    dtype = case["dtype"]
    if kind == "numpy_ndarray":
        np_dtype = {"float16": np.float16, "float32": np.float32, "float64": np.float64,
                    "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
                    "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64}[dtype]
        return np.array(values, dtype=np_dtype)
    if kind == "torch_tensor":
        torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                       "float32": torch.float32, "float64": torch.float64,
                       "int8": torch.int8, "int16": torch.int16, "int32": torch.int32,
                       "int64": torch.int64, "uint8": torch.uint8}[dtype]
        return torch.tensor(values, dtype=torch_dtype)
    if kind == "python_list":
        return values
    if kind == "python_tuple":
        return tuple(values)
    if kind == "python_scalar":
        return values
    if kind == "numpy_3d":
        return np.array(values, dtype=np.float64)
    if kind == "torch_3d":
        return torch.tensor(values, dtype=torch.float32)
    if kind == "numpy_complex":
        return np.array(values, dtype=np.complex64)
    if kind == "torch_complex":
        return torch.tensor(values, dtype=torch.complex64)
    if kind == "numpy_bool":
        return np.array(values, dtype=bool)
    if kind == "torch_bool":
        return torch.tensor(values, dtype=torch.bool)
    if kind == "numpy_object":
        return np.array(values, dtype=object)
    if kind == "numpy_string":
        return np.array(values, dtype=str)
    if kind == "numpy_empty":
        return np.array([], dtype=np.float64)
    if kind == "torch_empty":
        return torch.tensor([], dtype=torch.float32)
    if kind == "numpy_scalar":
        return np.array(3.0, dtype=np.float64)
    if kind == "torch_scalar":
        return torch.tensor(3.0, dtype=torch.float32)
    if kind == "python_none":
        return None
    raise ValueError(f"unknown repair input kind: {kind}")


def snapshot_input(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return encode_value(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return encode_value(obj.detach().cpu().tolist())
    if isinstance(obj, tuple):
        return encode_value(list(obj))
    if isinstance(obj, list):
        return encode_value(obj)
    return encode_value(obj)


def expected_repair_case(case: dict[str, Any]) -> dict[str, Any]:
    """Independently classify expected safe_clip outcome for a repair case row."""
    input_kind = case.get("input_kind")
    dtype = case.get("dtype")
    shape = case.get("shape") or []
    library = case.get("library")
    bounds = case.get("bounds") or {}
    min_value = decode_value(bounds.get("min"))
    max_value = decode_value(bounds.get("max"))
    supported_kind = input_kind in SUPPORTED_INPUT_KINDS
    namespace_ok = (
        (input_kind == "numpy_ndarray" and library == "numpy")
        or (input_kind == "torch_tensor" and library == "torch")
    )
    shape_ok = len(shape) in (1, 2) and math.prod(shape) > 0
    dtype_ok = dtype in SUPPORTED_DTYPES
    bounds_info = classify_bounds_oracle(min_value, max_value, dtype, require_both=True)
    supported = supported_kind and namespace_ok and shape_ok and dtype_ok
    if not supported:
        return {
            "expected_outcome": "refused",
            "reason": "unsupported_input",
            "bounds_info": bounds_info,
            "values": None,
        }
    if not bounds_info["valid"]:
        return {
            "expected_outcome": "refused",
            "reason": bounds_info["code"],
            "bounds_info": bounds_info,
            "values": None,
        }
    input_values = decode_value(case.get("input_values"))
    is_int = dtype in INT_RANGE
    lo = int(min_value) if is_int else float(min_value)
    hi = int(max_value) if is_int else float(max_value)

    def clip_scalar(value: Any) -> Any:
        if is_int:
            return max(lo, min(int(value), hi))
        f = float(value)
        if math.isnan(f):
            return NAN
        return max(lo, min(f, hi))

    expected_values = nested_map(input_values, clip_scalar)
    return {
        "expected_outcome": "returned",
        "reason": None,
        "bounds_info": bounds_info,
        "values": encode_value(expected_values),
        "shape": shape,
        "dtype": dtype,
    }


def write_report(name: str, payload: Any) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
