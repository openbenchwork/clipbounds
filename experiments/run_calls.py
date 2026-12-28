#!/usr/bin/env python3
"""Execute the deterministic real NumPy/PyTorch clip/clamp matrix and write calls.json."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import (  # noqa: E402
    compare_call_row,
    decode_value,
    encode_value,
    generate_call_specs,
    write_report,
)

from clipbounds import detect_bounds  # noqa: E402

_NP_DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
}
_TORCH_DTYPES = {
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


def _build_input(spec: dict[str, Any]) -> Any:
    values = decode_value(spec["input_values"])
    if spec["library"] == "numpy":
        return np.array(values, dtype=_NP_DTYPES[spec["dtype"]])
    return torch.tensor(values, dtype=_TORCH_DTYPES[spec["dtype"]])


def _run_call(arr: Any, spec: dict[str, Any]) -> dict[str, Any]:
    lo = decode_value(spec["bounds"]["min"])
    hi = decode_value(spec["bounds"]["max"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            if spec["operation"] == "np.clip":
                y = np.clip(arr, lo, hi)
                out_values = encode_value(y)
                out_shape = [int(d) for d in y.shape]
                out_dtype = str(y.dtype)
                return {
                    "outcome": "returned",
                    "raised_type": None,
                    "output": out_values,
                    "output_shape": out_shape,
                    "output_dtype": out_dtype,
                }
            if spec["operation"] == "torch.clamp":
                y = torch.clamp(arr, min=lo, max=hi)
            elif spec["operation"] == "torch.clamp_min":
                y = torch.clamp_min(arr, lo)
            elif spec["operation"] == "torch.clamp_max":
                y = torch.clamp_max(arr, hi)
            else:  # pragma: no cover
                raise ValueError(f"unknown operation: {spec['operation']}")
            out_values = encode_value(y)
            out_shape = [int(d) for d in y.shape]
            out_dtype = str(y.dtype).replace("torch.", "")
            return {
                "outcome": "returned",
                "raised_type": None,
                "output": out_values,
                "output_shape": out_shape,
                "output_dtype": out_dtype,
            }


def main() -> int:
    rows: list[dict[str, Any]] = []
    for spec in generate_call_specs():
        arr = _build_input(spec)
        row: dict[str, Any] = {
            "call_id": spec["call_id"],
            "array_id": spec["array_id"],
            "library": spec["library"],
            "operation": spec["operation"],
            "scenario": spec["scenario"],
            "dtype": spec["dtype"],
            "shape": spec["shape"],
            "input": spec["input_values"],
            "bounds": spec["bounds"],
            "executed": True,
            "outcome": None,
            "raised_type": None,
            "error": None,
            "output": None,
            "output_shape": None,
            "output_dtype": None,
        }
        try:
            result = _run_call(arr, spec)
            row.update(result)
        except Exception as exc:
            row.update(
                {
                    "outcome": "raised",
                    "raised_type": type(exc).__name__,
                    "error": None,
                    "output": None,
                    "output_shape": None,
                    "output_dtype": None,
                }
            )
        analysis = compare_call_row(row)
        expected = analysis["expected"]
        if expected["outcome"] == "raised":
            if row["outcome"] != "raised" or row["raised_type"] not in expected["allowed_types"]:
                row["error"] = (
                    f"expected raised {expected['allowed_types']}, got {row['outcome']}:"
                    f"{row['raised_type']}"
                )
        elif row["outcome"] != "returned":
            row["error"] = f"unexpected raised {row['raised_type']}"
        bounds_lo = decode_value(spec["bounds"]["min"])
        bounds_hi = decode_value(spec["bounds"]["max"])
        detection = detect_bounds(bounds_lo, bounds_hi, dtype=spec["dtype"])
        row.update(
            {
                "bounds_kind": analysis["bounds_kind"],
                "bounds_valid": analysis["bounds_valid"],
                "collapsed": analysis["collapsed"],
                "collapse_kind": analysis["collapse_kind"],
                "oracle_agrees": analysis["oracle_agrees"],
                "detector_flagged": bool(detection["flagged"]),
                "detector_flags": list(detection["flags"]),
            }
        )
        rows.append(row)

    recomputed = [compare_call_row(row) for row in rows]
    executed = sum(1 for row in rows if row["executed"] is True and row["error"] is None)
    errors = sum(1 for row in rows if row["error"] is not None)
    oracle_agreements = sum(1 for item in recomputed if item["oracle_agrees"])
    findings = {
        "collapsed_cases": sum(1 for item in recomputed if item["collapsed"]),
        "inverted_bound_cases": sum(
            1
            for item in recomputed
            if item["bounds_kind"] == "inverted" and item["collapsed"]
        ),
        "nan_bound_cases": sum(
            1
            for item in recomputed
            if item["bounds_kind"] == "nan" and item["collapsed"]
        ),
        "nonfinite_bound_cases": sum(
            1 for item in recomputed if item["bounds_kind"] == "non_finite"
        ),
        "out_of_dtype_range_cases": sum(
            1 for item in recomputed if item["bounds_kind"] == "out_of_dtype_range"
        ),
        "incompatible_dtype_cases": sum(
            1 for item in recomputed if item["bounds_kind"] == "incompatible_dtype"
        ),
        "equal_bound_cases": sum(
            1 for item in recomputed if item["bounds_kind"] == "equal"
        ),
        "valid_bound_cases": sum(
            1 for item in recomputed if item["bounds_kind"] == "valid"
        ),
    }
    invalid_cases = sum(1 for item in recomputed if not item["bounds_valid"])
    flagged_invalid = sum(
        1
        for row, item in zip(rows, recomputed, strict=True)
        if not item["bounds_valid"] and row["detector_flagged"] is True
    )
    controls_valid = [row for row, item in zip(rows, recomputed, strict=True) if item["bounds_valid"]]
    false_positives = sum(1 for row in controls_valid if row["detector_flagged"] is True)
    policy_mismatches = sum(
        1
        for row, item in zip(rows, recomputed, strict=True)
        if row["detector_flagged"] != (not item["bounds_valid"])
    )
    payload = {
        "schema": "clipbounds.calls/v1",
        "scope": "numpy_torch_clip_bounds_audit",
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "rows": rows,
        "calls": {
            "total": len(rows),
            "executed": executed,
            "errors": errors,
            "returned": sum(1 for row in rows if row["outcome"] == "returned"),
            "raised_expected": sum(
                1 for row in rows if row["outcome"] == "raised" and row["error"] is None
            ),
        },
        "oracle": {"checks": len(rows), "agreements": oracle_agreements},
        "findings": findings,
        "detector": {
            "invalid_cases": invalid_cases,
            "flagged_invalid": flagged_invalid,
            "missed": invalid_cases - flagged_invalid,
            "recall": flagged_invalid / invalid_cases if invalid_cases else 0.0,
            "policy_mismatches": policy_mismatches,
        },
        "controls": {
            "total": len(controls_valid),
            "false_positives": false_positives,
            "false_positive_rate": false_positives / len(controls_valid) if controls_valid else 1.0,
        },
    }
    write_report("calls.json", payload)
    print(
        json.dumps(
            {
                "calls": payload["calls"],
                "oracle": payload["oracle"],
                "findings": findings,
                "detector": payload["detector"],
                "controls": payload["controls"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
