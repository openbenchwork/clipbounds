"""Unit and live tests for ClipBounds bounds validation, safe_clip, detector and scan."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch

from clipbounds import (
    BoundsError,
    analyze_bounds,
    detect_bounds,
    reference_clip,
    safe_clip,
    scan_clip,
)


@pytest.mark.parametrize(
    ("min_value", "max_value", "dtype", "kind", "valid"),
    [
        (-1.0, 2.0, "float64", "valid", True),
        (1.0, 1.0, "float32", "equal", True),
        (2.0, -1.0, "float64", "inverted", False),
        (float("nan"), 2.0, "float64", "nan", False),
        (0.0, float("nan"), "float32", "nan", False),
        (float("-inf"), 2.0, "float64", "non_finite", False),
        (0.0, float("inf"), "float32", "non_finite", False),
        (-1e40, 1e40, "float32", "out_of_dtype_range", False),
        (-10**20, 10**20, "int32", "out_of_dtype_range", False),
        (1.5, 3.0, "int32", "incompatible_dtype", False),
        ("1.0", 2.0, "float64", "invalid_type", False),
        (True, 2.0, "float64", "invalid_type", False),
        (1 + 2j, 2.0, "float64", "invalid_type", False),
        (None, 2.0, "float64", "valid", True),
    ],
)
def test_analyze_bounds_classifies_kinds(
    min_value: Any,
    max_value: Any,
    dtype: str,
    kind: str,
    valid: bool,
) -> None:
    result = analyze_bounds(min_value, max_value, dtype)
    assert result["kind"] == kind
    assert result["valid"] is valid
    if not valid:
        assert result["code"]


def test_analyze_bounds_requires_both_for_missing() -> None:
    for lo, hi in [(None, 2.0), (0.0, None), (None, None)]:
        result = analyze_bounds(lo, hi, "float64", require_both=True)
        assert result["kind"] == "missing"
        assert result["valid"] is False
        assert result["code"] == "missing_bound"


def test_detect_bounds_flags_invalid_but_not_valid_or_equal() -> None:
    valid = detect_bounds(-1.0, 2.0, "float64")
    assert valid["flagged"] is False
    assert valid["severity"] == "none"
    assert valid["flags"] == []
    equal = detect_bounds(1.0, 1.0, "float64")
    assert equal["flagged"] is False
    assert analyze_bounds(1.0, 1.0, "float64")["kind"] == "equal"
    inverted = detect_bounds(2.0, -1.0, "float64")
    assert inverted["flagged"] is True
    assert inverted["severity"] == "critical"
    assert inverted["collapse_risk"] is True
    assert inverted["analysis"]["code"] == "inverted_bounds"
    nan_bound = detect_bounds(float("nan"), 1.0, "float64")
    assert nan_bound["flagged"] is True
    assert nan_bound["severity"] == "critical"
    assert nan_bound["analysis"]["code"] == "nan_bound"
    out_range = detect_bounds(-1e40, 1e40, "float32")
    assert out_range["flagged"] is True
    assert out_range["severity"] == "high"
    assert out_range["analysis"]["kind"] == "out_of_dtype_range"
    nonfinite = detect_bounds(float("-inf"), 2.0, "float64")
    assert nonfinite["flagged"] is True
    assert nonfinite["collapse_risk"] is False


@pytest.mark.parametrize(
    ("dtype", "lo", "hi", "valid"),
    [
        ("uint8", 0, 255, True),
        ("uint8", -1, 255, False),
        ("int32", 2.0, 4.0, True),
        ("int32", 2.5, 4.0, False),
        ("float64", 1e40, 2e40, True),
        ("float32", 1e40, 2e40, False),
        ("bfloat16", -1.0, 1.0, True),
    ],
)
def test_bounds_dtype_compatibility(
    dtype: str, lo: Any, hi: Any, valid: bool
) -> None:
    assert analyze_bounds(lo, hi, dtype)["valid"] is valid


def test_library_bounds_agree_with_independent_oracle() -> None:
    from common import classify_bounds_oracle, decode_value  # type: ignore

    cases = [
        (-1.0, 2.0, "float64"),
        (1.0, 1.0, "float32"),
        (2.0, -1.0, "float64"),
        (float("nan"), 2.0, "float64"),
        (0.0, float("nan"), "float32"),
        (float("inf"), 2.0, "float64"),
        (-1e40, 1e40, "float32"),
        (-10**20, 10**20, "int32"),
        (1.5, 3.0, "int32"),
        ("1.0", 2.0, "float64"),
        (True, 2.0, "float64"),
        (1 + 2j, 2.0, "float64"),
        (None, 2.0, "float64"),
    ]
    for lo, hi, dtype in cases:
        lib = analyze_bounds(lo, hi, dtype)
        oracle = classify_bounds_oracle(decode_value(lo), decode_value(hi), dtype)
        assert lib["kind"] == oracle["kind"], (lo, hi, dtype)
        assert lib["valid"] == oracle["valid"]


@pytest.mark.parametrize(
    ("dtype", "values", "lo", "hi", "np_dtype", "torch_dtype"),
    [
        ("float64", [-2.0, 0.0, 0.5, 4.0], -1.0, 2.0, np.float64, torch.float64),
        ("float64", [[-2.0, math.nan], [math.inf, -math.inf]], 0.0, 2.0, np.float64, torch.float64),
        ("float32", [-2.0, 0.0, 0.5, 4.0], 0.0, 1.0, np.float32, torch.float32),
        ("int32", [-5, 0, 3, 10], -2, 4, np.int32, torch.int32),
        ("int32", [[-2, 5], [0, 9]], 2.0, 7.0, np.int32, torch.int32),
    ],
)
def test_safe_clip_numpy_and_torch_valid_exact(
    dtype: str,
    values: Any,
    lo: Any,
    hi: Any,
    np_dtype: Any,
    torch_dtype: Any,
) -> None:
    expected = reference_clip(values, lo, hi, dtype)
    arr = np.array(values, dtype=np_dtype)
    arr_before = arr.copy()
    out = safe_clip(arr, lo, hi)
    assert isinstance(out, np.ndarray)
    assert out is not arr
    assert out.shape == arr.shape
    assert out.dtype == arr.dtype == np_dtype
    assert _values_equal(out.tolist(), expected)
    np.testing.assert_array_equal(arr, arr_before)

    tensor = torch.tensor(values, dtype=torch_dtype)
    tensor_before = tensor.clone()
    tout = safe_clip(tensor, lo, hi)
    assert isinstance(tout, torch.Tensor)
    assert tout is not tensor
    assert tuple(tout.shape) == tuple(tensor.shape)
    assert tout.dtype == tensor.dtype == torch_dtype
    assert _values_equal(tout.tolist(), expected)
    assert _values_equal(tensor.tolist(), tensor_before.tolist())


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, list):
        return isinstance(expected, list) and len(actual) == len(expected) and all(
            _values_equal(a, e) for a, e in zip(actual, expected, strict=True)
        )
    if isinstance(actual, float) and math.isnan(actual):
        return isinstance(expected, float) and math.isnan(expected)
    return type(actual) is type(expected) and actual == expected


@pytest.mark.parametrize(
    ("lo", "hi", "code", "array_dtype"),
    [
        (2.0, -1.0, "inverted_bounds", "float32"),
        (float("nan"), 2.0, "nan_bound", "float32"),
        (0.0, float("nan"), "nan_bound", "float32"),
        (float("-inf"), 2.0, "non_finite_bound", "float32"),
        (0.0, float("inf"), "non_finite_bound", "float32"),
        (-1e40, 1e40, "out_of_dtype_range", "float32"),
        (1.5, 3.0, "incompatible_bound_dtype", "int32"),
        ("1.0", 2.0, "invalid_bound_type", "float32"),
        (True, 2.0, "invalid_bound_type", "float32"),
        (1 + 2j, 2.0, "invalid_bound_type", "float32"),
        (None, 2.0, "missing_bound", "float32"),
        (0.0, None, "missing_bound", "float32"),
        (None, None, "missing_bound", "float32"),
    ],
)
def test_safe_clip_refuses_invalid_bounds_numpy_and_torch(
    lo: Any, hi: Any, code: str, array_dtype: str
) -> None:
    if array_dtype == "int32":
        arrays = [
            np.array([-2, 0, 3, 4], dtype=np.int32),
            torch.tensor([-2, 0, 3, 4], dtype=torch.int32),
        ]
    else:
        arrays = [
            np.array([-2.0, 0.0, 0.5, 4.0], dtype=np.float32),
            torch.tensor([-2.0, 0.0, 0.5, 4.0], dtype=torch.float32),
        ]
    for obj in arrays:
        before = obj.copy() if isinstance(obj, np.ndarray) else obj.clone()
        with pytest.raises(BoundsError) as excinfo:
            safe_clip(obj, lo, hi)
        err = excinfo.value
        assert err.code == code
        assert err.message
        assert err.to_dict()["error_type"] == "BoundsError"
        if isinstance(obj, np.ndarray):
            np.testing.assert_array_equal(obj, before)
        else:
            assert torch.equal(obj, before)


@pytest.mark.parametrize(
    ("input_kind", "values", "library"),
    [
        ("python_list", [-1.0, 2.0], "numpy"),
        ("python_tuple", (-1.0, 2.0), "torch"),
        ("python_scalar", 3.0, "numpy"),
        ("numpy_3d", np.zeros((1, 2, 2)), "numpy"),
        ("torch_3d", torch.zeros((1, 2, 2)), "torch"),
        ("numpy_complex", np.array([1 + 2j], dtype=np.complex64), "numpy"),
        ("torch_complex", torch.tensor([1 + 2j], dtype=torch.complex64), "torch"),
        ("numpy_bool", np.array([True, False]), "numpy"),
        ("torch_bool", torch.tensor([True, False]), "torch"),
        ("numpy_object", np.array(["a", "b"], dtype=object), "numpy"),
        ("numpy_empty", np.array([], dtype=np.float64), "numpy"),
        ("torch_empty", torch.tensor([], dtype=torch.float32), "torch"),
        ("numpy_scalar", np.array(3.0), "numpy"),
        ("torch_scalar", torch.tensor(3.0), "torch"),
        ("none", None, "numpy"),
    ],
)
def test_safe_clip_refuses_unsupported_inputs(
    input_kind: str, values: Any, library: str
) -> None:
    before = None
    if isinstance(values, np.ndarray):
        before = values.copy()
    elif isinstance(values, torch.Tensor):
        before = values.clone()
    elif isinstance(values, list):
        before = list(values)
    with pytest.raises(BoundsError) as excinfo:
        if library == "numpy":
            safe_clip(values, -1.0, 2.0)
        else:
            safe_clip(values, -1.0, 2.0)
    assert excinfo.value.code in (
        "unsupported_input",
        "unsupported_shape",
        "unsupported_dtype",
        "unsupported_device",
    )
    assert input_kind
    if isinstance(values, np.ndarray):
        np.testing.assert_array_equal(values, before)
    elif isinstance(values, torch.Tensor):
        assert torch.equal(values, before)
    elif isinstance(values, list):
        assert values == before


@pytest.mark.live
def test_live_numpy_inverted_and_nan_collapse() -> None:
    x = np.array([-2.0, 0.0, 0.5, 4.0])
    before = x.copy()
    inverted = np.clip(x, 2.0, -1.0)
    assert inverted.tolist() == [-1.0, -1.0, -1.0, -1.0]
    assert inverted.shape == x.shape and inverted.dtype == x.dtype
    nan_bounds = np.clip(x, float("nan"), 2.0)
    assert np.all(np.isnan(nan_bounds))
    with pytest.raises(BoundsError) as excinfo:
        safe_clip(x, 2.0, -1.0)
    assert excinfo.value.code == "inverted_bounds"
    np.testing.assert_array_equal(x, before)


@pytest.mark.live
def test_live_torch_inverted_nan_and_one_sided_collapse() -> None:
    x = torch.tensor([-2.0, 0.0, 0.5, 4.0], dtype=torch.float32)
    before = x.clone()
    inverted = torch.clamp(x, min=2.0, max=-1.0)
    assert inverted.tolist() == [-1.0, -1.0, -1.0, -1.0]
    assert inverted.dtype == x.dtype and tuple(inverted.shape) == tuple(x.shape)
    nan_bounds = torch.clamp(x, min=0.0, max=float("nan"))
    assert torch.isnan(nan_bounds).all()
    min_nan = torch.clamp_min(x, float("nan"))
    assert torch.isnan(min_nan).all()
    min_inf = torch.clamp_min(x, float("inf"))
    assert min_inf.tolist() == [float("inf")] * 4
    max_ninf = torch.clamp_max(x, float("-inf"))
    assert max_ninf.tolist() == [float("-inf")] * 4
    with pytest.raises(BoundsError):
        safe_clip(x, 2.0, -1.0)
    assert torch.equal(x, before)


def test_scan_clip_valid_and_inverted_and_nan_reports() -> None:
    valid = scan_clip([-2.0, 0.0, 0.5, 4.0], -1.0, 2.0, library="numpy")
    assert valid["status"] == "ok"
    assert valid["flagged"] is False
    assert valid["collapsed"] is False
    assert valid["default_path"]["values"] == [-1.0, 0.0, 0.5, 2.0]
    assert valid["oracle"]["expected_values"] == [-1.0, 0.0, 0.5, 2.0]
    assert valid["safe_clip"]["outcome"] == "ok"
    assert valid["safe_clip"]["values"] == [-1.0, 0.0, 0.5, 2.0]

    inverted = scan_clip([[-2.0, 0.0], [0.5, 4.0]], 2.0, -1.0, library="numpy")
    assert inverted["flagged"] is True
    assert inverted["bounds_analysis"]["kind"] == "inverted"
    assert inverted["collapse_risk"] is True
    assert inverted["collapsed"] is True
    assert inverted["collapse_kind"] == "constant_non_nan"
    assert inverted["default_path"]["values"] == [[-1.0, -1.0], [-1.0, -1.0]]
    assert inverted["safe_clip"]["outcome"] == "refused"
    assert inverted["safe_clip"]["error_code"] == "inverted_bounds"

    nan_bound = scan_clip([1.0, 2.0, 3.0], float("nan"), 2.0, library="torch")
    assert nan_bound["flagged"] is True
    assert nan_bound["bounds_analysis"]["kind"] == "nan"
    assert nan_bound["collapsed"] is True
    assert nan_bound["collapse_kind"] == "all_nan"
    assert nan_bound["safe_clip"]["error_code"] == "nan_bound"

    out_of_range = scan_clip([1.0, 2.0], -1e40, 1e40, library="torch", dtype="float32")
    assert out_of_range["flagged"] is True
    assert out_of_range["bounds_analysis"]["kind"] == "out_of_dtype_range"
    assert out_of_range["default_path"]["outcome"] == "raised"
    assert out_of_range["safe_clip"]["outcome"] == "refused"


def test_scan_clip_supports_one_sided_ops() -> None:
    result = scan_clip([-2.0, 0.0, 4.0], 0.0, None, library="torch", dtype="float64")
    assert result["flagged"] is False
    assert result["default_path"]["outcome"] == "returned"
    assert result["default_path"]["values"] == [0.0, 0.0, 4.0]
    refused = scan_clip([-2.0, 0.0, 4.0], float("nan"), None, library="numpy")
    assert refused["flagged"] is True
    assert refused["collapsed"] is True
    assert refused["safe_clip"]["error_code"] == "missing_bound"
