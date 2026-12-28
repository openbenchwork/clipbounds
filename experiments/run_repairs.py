#!/usr/bin/env python3
"""Verify safe_clip on valid controls, invalid bounds and unsupported inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import (  # noqa: E402
    build_repair_input,
    decode_value,
    encode_value,
    expected_repair_case,
    generate_repair_cases,
    snapshot_input,
    write_report,
)

from clipbounds import BoundsError, safe_clip  # noqa: E402


def _returned_fields(obj: Any) -> tuple[Any, list[int], str]:
    if isinstance(obj, np.ndarray):
        return encode_value(obj.tolist()), [int(d) for d in obj.shape], str(obj.dtype)
    if isinstance(obj, torch.Tensor):
        return (
            encode_value(obj.detach().cpu().tolist()),
            [int(d) for d in obj.shape],
            str(obj.dtype).replace("torch.", ""),
        )
    return encode_value(obj), [], type(obj).__name__


def main() -> int:
    rows: list[dict[str, Any]] = []
    for case in generate_repair_cases():
        obj = build_repair_input(case)
        before = snapshot_input(obj)
        lo = decode_value(case["bounds"]["min"])
        hi = decode_value(case["bounds"]["max"])
        row: dict[str, Any] = {
            "repair_id": case["repair_id"],
            "case_kind": case["case_kind"],
            "library": case["library"],
            "input_kind": case["input_kind"],
            "dtype": case["dtype"],
            "shape": case["shape"],
            "input_values": case["input_values"],
            "bounds": case["bounds"],
            "input_before": before,
            "outcome": None,
            "error_type": None,
            "error_code": None,
            "error_message": None,
            "returned_values": None,
            "returned_shape": None,
            "returned_dtype": None,
        }
        try:
            out = safe_clip(obj, lo, hi)
            values, shape, dtype = _returned_fields(out)
            row.update(
                {
                    "outcome": "returned",
                    "returned_values": values,
                    "returned_shape": shape,
                    "returned_dtype": dtype,
                }
            )
        except BoundsError as exc:
            row.update(
                {
                    "outcome": "refused",
                    "error_type": "BoundsError",
                    "error_code": exc.code,
                    "error_message": exc.message,
                }
            )
        except Exception as exc:  # unexpected exception recorded for gate failure
            row.update(
                {
                    "outcome": "error",
                    "error_type": type(exc).__name__,
                    "error_code": None,
                    "error_message": str(exc),
                }
            )
        row["input_after"] = snapshot_input(obj)
        rows.append(row)

    valid_total = 0
    valid_exact = 0
    value_shape_changed = 0
    input_changed = 0
    refused = 0
    structured_refusals = 0
    errors = 0
    invalid_bound_cases = 0
    unsupported_input_cases = 0
    abstain_total = 0
    incorrectly_accepted = 0

    for row in rows:
        expected = expected_repair_case(row)
        if row["input_before"] != row["input_after"]:
            input_changed += 1
        if expected["expected_outcome"] == "returned":
            valid_total += 1
            values_ok = row["returned_values"] == expected["values"]
            shape_ok = row["returned_shape"] == expected["shape"]
            dtype_ok = row["returned_dtype"] == expected["dtype"]
            if row["outcome"] == "returned" and values_ok and shape_ok and dtype_ok:
                valid_exact += 1
            if row["outcome"] == "returned" and not (values_ok and shape_ok and dtype_ok):
                value_shape_changed += 1
            if row["outcome"] != "returned":
                errors += 1
        else:
            abstain_total += 1
            if expected["reason"] == "unsupported_input":
                unsupported_input_cases += 1
            else:
                invalid_bound_cases += 1
            if row["outcome"] == "refused":
                refused += 1
                if row["error_type"] == "BoundsError" and row["error_code"]:
                    structured_refusals += 1
                else:
                    errors += 1
            elif row["outcome"] == "returned":
                incorrectly_accepted += 1
                errors += 1
            else:
                errors += 1

    repair_summary = {
        "valid_total": valid_total,
        "valid_exact": valid_exact,
        "value_shape_changed": value_shape_changed,
        "input_changed": input_changed,
        "refused": refused,
        "structured_refusals": structured_refusals,
        "invalid_bound_cases": invalid_bound_cases,
        "unsupported_input_cases": unsupported_input_cases,
        "errors": errors,
    }
    abstain_summary = {
        "total": abstain_total,
        "refused": refused,
        "structured_refusals": structured_refusals,
        "incorrectly_accepted": incorrectly_accepted,
    }
    payload = {
        "schema": "clipbounds.repairs/v1",
        "scope": "safe_clip_valid_controls_and_invalid_unsupported_refusals",
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "rows": rows,
        "repair": repair_summary,
        "abstain": abstain_summary,
    }
    write_report("repairs.json", payload)
    print(json.dumps({"repair": repair_summary, "abstain": abstain_summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
