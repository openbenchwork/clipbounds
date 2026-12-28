#!/usr/bin/env python3
"""Evaluate the pre-registered ClipBounds gate from checked-in evidence.

Reads reports/calls.json, reports/repairs.json, reports/findings.md and the
pinned SHA-256 manifest reports/evidence-sha256.json. Every observed value is
recomputed from per-row raw inputs/outputs with an independent pure-Python
bounds/clip oracle. Missing, malformed, hash-mismatched, summary-inconsistent
or stale evidence fails closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = Path(__file__).resolve().parent
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

from common import (  # noqa: E402
    EVIDENCE_FILES,
    MANIFEST_NAME,
    SUPPORTED_DTYPES,
    compare_call_row,
    expected_repair_case,
)

REPORTS = ROOT / "reports"
SCHEMAS = {
    "calls.json": "clipbounds.calls/v1",
    "repairs.json": "clipbounds.repairs/v1",
}
EVIDENCE = EVIDENCE_FILES
ALLOWED_OPS = {
    "numpy": {"np.clip"},
    "torch": {"torch.clamp", "torch.clamp_min", "torch.clamp_max"},
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_manifest(issues: list[str]) -> None:
    manifest_path = REPORTS / MANIFEST_NAME
    if not manifest_path.is_file():
        issues.append(f"missing:reports/{MANIFEST_NAME}")
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        issues.append(f"malformed:reports/{MANIFEST_NAME}")
        return
    if not isinstance(manifest, dict) or manifest.get("schema") != "clipbounds.evidence-sha256/v1":
        issues.append(f"bad-schema:reports/{MANIFEST_NAME}")
        return
    files = manifest.get("files")
    if not isinstance(files, dict):
        issues.append(f"bad-files:reports/{MANIFEST_NAME}")
        return
    if set(files.keys()) != set(EVIDENCE):
        issues.append("manifest:file-set-mismatch")
    for name in EVIDENCE:
        path = REPORTS / name
        if not path.is_file():
            issues.append(f"missing:reports/{name}")
            continue
        recorded = files.get(name)
        if not isinstance(recorded, str):
            issues.append(f"manifest:missing-hash:{name}")
        elif _sha(path) != recorded:
            issues.append(f"hash-mismatch:reports/{name}")
    findings_path = REPORTS / "findings.md"
    if findings_path.is_file() and findings_path.stat().st_size == 0:
        issues.append("empty:reports/findings.md")


def _load_json(name: str, issues: list[str]) -> dict[str, Any] | None:
    path = REPORTS / name
    if not path.is_file():
        issues.append(f"missing:reports/{name}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        issues.append(f"malformed:reports/{name}")
        return None
    if not isinstance(data, dict):
        issues.append(f"malformed:reports/{name}")
        return None
    if data.get("schema") != SCHEMAS[name]:
        issues.append(f"bad-schema:reports/{name}")
    return data


def _check_summary(
    issues: list[str], section: str, stored: Any, expected: dict[str, Any]
) -> None:
    if not isinstance(stored, dict):
        issues.append(f"summary-missing:{section}")
        return
    for key, value in expected.items():
        if key not in stored:
            issues.append(f"summary-missing:{section}.{key}")
            continue
        actual = stored[key]
        if isinstance(value, float):
            if (
                isinstance(actual, bool)
                or not isinstance(actual, (int, float))
                or abs(float(actual) - value) > 1e-12
            ):
                issues.append(f"summary-mismatch:{section}.{key}")
        elif isinstance(value, bool):
            if actual is not value:
                issues.append(f"summary-mismatch:{section}.{key}")
        elif isinstance(value, int):
            if isinstance(actual, bool) or actual != value:
                issues.append(f"summary-mismatch:{section}.{key}")
        elif actual != value:
            issues.append(f"summary-mismatch:{section}.{key}")


def _missing_section(reason: str) -> dict[str, Any]:
    return {"present": False, "reason": reason}


def _valid_call_row(row: dict[str, Any]) -> bool:
    library = row.get("library")
    operation = row.get("operation")
    dtype = row.get("dtype")
    shape = row.get("shape")
    bounds = row.get("bounds")
    return bool(
        row.get("executed") is True
        and row.get("error") is None
        and library in ALLOWED_OPS
        and operation in ALLOWED_OPS[library]
        and isinstance(dtype, str)
        and dtype in SUPPORTED_DTYPES
        and isinstance(shape, list)
        and len(shape) in (1, 2)
        and all(_is_int(d) and d > 0 for d in shape)
        and isinstance(row.get("input"), list)
        and isinstance(bounds, dict)
        and "min" in bounds
        and "max" in bounds
        and row.get("outcome") in ("returned", "raised")
        and isinstance(row.get("detector_flagged"), bool)
        and isinstance(row.get("bounds_kind"), str)
        and isinstance(row.get("bounds_valid"), bool)
        and isinstance(row.get("collapsed"), bool)
        and isinstance(row.get("oracle_agrees"), bool)
    )


def _evaluate_calls(data: dict[str, Any] | None, issues: list[str]) -> dict[str, Any]:
    if data is None or not isinstance(data.get("rows"), list):
        issues.append("calls:missing-or-malformed-rows")
        return _missing_section("reports/calls.json missing or malformed")
    rows = data["rows"]
    total = len(rows)
    executed = 0
    errors = 0
    oracle_agreements = 0
    findings = {
        "collapsed_cases": 0,
        "inverted_bound_cases": 0,
        "nan_bound_cases": 0,
        "nonfinite_bound_cases": 0,
        "out_of_dtype_range_cases": 0,
        "incompatible_dtype_cases": 0,
        "equal_bound_cases": 0,
        "valid_bound_cases": 0,
    }
    invalid_cases = 0
    flagged_invalid = 0
    policy_mismatches = 0
    consistency_mismatches = 0
    controls_total = 0
    controls_fp = 0
    returned = 0
    raised_expected = 0

    for row in rows:
        if not isinstance(row, dict) or not _valid_call_row(row):
            errors += 1
            continue
        try:
            comparison = compare_call_row(row)
        except Exception:
            errors += 1
            continue
        executed += 1
        if row["outcome"] == "returned":
            returned += 1
        elif row["outcome"] == "raised" and comparison["expected"]["outcome"] == "raised":
            raised_expected += 1
        if comparison["oracle_agrees"]:
            oracle_agreements += 1
        kind = comparison["bounds_kind"]
        valid = comparison["bounds_valid"]
        collapsed = comparison["collapsed"]
        if row["bounds_kind"] != kind or row["bounds_valid"] != valid or row["collapsed"] != collapsed:
            consistency_mismatches += 1
        if row["oracle_agrees"] != comparison["oracle_agrees"]:
            consistency_mismatches += 1
        expected_detector = not valid
        if row["detector_flagged"] != expected_detector:
            policy_mismatches += 1
        findings["collapsed_cases"] += int(collapsed)
        findings["inverted_bound_cases"] += int(kind == "inverted" and collapsed)
        findings["nan_bound_cases"] += int(kind == "nan" and collapsed)
        findings["nonfinite_bound_cases"] += int(kind == "non_finite")
        findings["out_of_dtype_range_cases"] += int(kind == "out_of_dtype_range")
        findings["incompatible_dtype_cases"] += int(kind == "incompatible_dtype")
        findings["equal_bound_cases"] += int(kind == "equal")
        findings["valid_bound_cases"] += int(kind == "valid")
        if not valid:
            invalid_cases += 1
            if row["detector_flagged"] is True:
                flagged_invalid += 1
        else:
            controls_total += 1
            if row["detector_flagged"] is True:
                controls_fp += 1

    if consistency_mismatches:
        issues.append(f"calls:row-consistency-mismatches={consistency_mismatches}")
    if policy_mismatches:
        issues.append(f"calls:detector-policy-mismatches={policy_mismatches}")
    expected_calls = {
        "total": total,
        "executed": executed,
        "errors": errors,
        "returned": returned,
        "raised_expected": raised_expected,
    }
    expected_detector = {
        "invalid_cases": invalid_cases,
        "flagged_invalid": flagged_invalid,
        "missed": invalid_cases - flagged_invalid,
        "recall": flagged_invalid / invalid_cases if invalid_cases else 0.0,
        "policy_mismatches": policy_mismatches,
    }
    expected_controls = {
        "total": controls_total,
        "false_positives": controls_fp,
        "false_positive_rate": controls_fp / controls_total if controls_total else 1.0,
    }
    expected_oracle = {"checks": total, "agreements": oracle_agreements}
    _check_summary(issues, "calls", data.get("calls"), expected_calls)
    _check_summary(issues, "oracle", data.get("oracle"), expected_oracle)
    _check_summary(issues, "findings", data.get("findings"), findings)
    _check_summary(issues, "detector", data.get("detector"), expected_detector)
    _check_summary(issues, "controls", data.get("controls"), expected_controls)
    return {
        "present": True,
        "total": total,
        "executed": executed,
        "errors": errors,
        "oracle_agreements": oracle_agreements,
        "findings": findings,
        "invalid_cases": invalid_cases,
        "flagged_invalid": flagged_invalid,
        "recall": expected_detector["recall"],
        "controls_total": controls_total,
        "controls_fp": controls_fp,
        "controls_fpr": expected_controls["false_positive_rate"],
        "observed": {
            "calls": expected_calls,
            "oracle": expected_oracle,
            "findings": findings,
            "detector": expected_detector,
            "controls": expected_controls,
        },
    }


def _valid_repair_row(row: dict[str, Any]) -> bool:
    return bool(
        isinstance(row.get("library"), str)
        and isinstance(row.get("input_kind"), str)
        and isinstance(row.get("shape"), list)
        and isinstance(row.get("bounds"), dict)
        and "min" in row["bounds"]
        and "max" in row["bounds"]
        and "input_values" in row
        and "input_before" in row
        and "input_after" in row
        and row.get("outcome") in ("returned", "refused", "error")
    )


def _evaluate_repairs(data: dict[str, Any] | None, issues: list[str]) -> dict[str, Any]:
    if data is None or not isinstance(data.get("rows"), list):
        issues.append("repairs:missing-or-malformed-rows")
        return _missing_section("reports/repairs.json missing or malformed")
    rows = data["rows"]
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
        if not isinstance(row, dict) or not _valid_repair_row(row):
            errors += 1
            continue
        try:
            expected = expected_repair_case(row)
        except Exception:
            errors += 1
            continue
        if row["input_before"] != row["input_after"]:
            input_changed += 1
        if expected["expected_outcome"] == "returned":
            valid_total += 1
            values_ok = row.get("returned_values") == expected["values"]
            shape_ok = row.get("returned_shape") == expected["shape"]
            dtype_ok = row.get("returned_dtype") == expected["dtype"]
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
                if row.get("error_type") == "BoundsError" and row.get("error_code"):
                    structured_refusals += 1
                else:
                    errors += 1
            elif row["outcome"] == "returned":
                incorrectly_accepted += 1
                errors += 1
            else:
                errors += 1

    expected_repair = {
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
    expected_abstain = {
        "total": abstain_total,
        "refused": refused,
        "structured_refusals": structured_refusals,
        "incorrectly_accepted": incorrectly_accepted,
    }
    _check_summary(issues, "repair", data.get("repair"), expected_repair)
    _check_summary(issues, "abstain", data.get("abstain"), expected_abstain)
    return {
        "present": True,
        **expected_repair,
        "abstain_total": abstain_total,
        "incorrectly_accepted": incorrectly_accepted,
        "observed": {
            "repair": expected_repair,
            "abstain": expected_abstain,
        },
    }


def build_gate() -> dict[str, Any]:
    issues: list[str] = []
    _check_manifest(issues)
    calls = _load_json("calls.json", issues)
    repairs = _load_json("repairs.json", issues)
    calls_stats = _evaluate_calls(calls, issues)
    repairs_stats = _evaluate_repairs(repairs, issues)

    calls_ok = bool(calls_stats["present"])
    repairs_ok = bool(repairs_stats["present"])
    findings = calls_stats["findings"] if calls_ok else {
        "collapsed_cases": 0,
        "inverted_bound_cases": 0,
        "nan_bound_cases": 0,
        "nonfinite_bound_cases": 0,
        "out_of_dtype_range_cases": 0,
        "incompatible_dtype_cases": 0,
        "equal_bound_cases": 0,
        "valid_bound_cases": 0,
    }
    executed = calls_stats.get("executed", 0) if calls_ok else 0
    call_errors = calls_stats.get("errors", 0) if calls_ok else 1
    oracle_agreements = calls_stats.get("oracle_agreements", 0) if calls_ok else 0
    recall = calls_stats.get("recall", 0.0) if calls_ok else 0.0
    controls_total = calls_stats.get("controls_total", 0) if calls_ok else 0
    controls_fp = calls_stats.get("controls_fp", 0) if calls_ok else 0
    controls_fpr = calls_stats.get("controls_fpr", 1.0) if calls_ok else 1.0
    valid_total = repairs_stats.get("valid_total", 0) if repairs_ok else 0
    valid_exact = repairs_stats.get("valid_exact", 0) if repairs_ok else 0
    value_shape_changed = repairs_stats.get("value_shape_changed", 0) if repairs_ok else 0
    input_changed = repairs_stats.get("input_changed", 0) if repairs_ok else 0
    refused = repairs_stats.get("refused", 0) if repairs_ok else 0
    structured_refusals = repairs_stats.get("structured_refusals", 0) if repairs_ok else 0
    repair_errors = repairs_stats.get("errors", 0) if repairs_ok else 1
    abstain_total = repairs_stats.get("abstain_total", 0) if repairs_ok else 0
    incorrectly_accepted = repairs_stats.get("incorrectly_accepted", 0) if repairs_ok else 1

    s1 = bool(
        calls_ok
        and executed >= 180
        and call_errors == 0
        and oracle_agreements >= 180
    )
    s2 = bool(
        calls_ok
        and findings["collapsed_cases"] >= 60
        and findings["inverted_bound_cases"] >= 40
        and findings["nan_bound_cases"] >= 20
    )
    s3 = bool(
        calls_ok
        and recall == 1.0
        and controls_total >= 60
        and controls_fpr <= 0.02
    )
    s4 = bool(
        repairs_ok
        and valid_total > 0
        and valid_exact >= 60
        and value_shape_changed == 0
        and input_changed == 0
        and refused >= 25
        and structured_refusals == refused
        and repair_errors == 0
        and abstain_total > 0
        and incorrectly_accepted == 0
    )

    criteria = [
        {
            "id": "S1",
            "description": (
                "Execute at least 180 real NumPy/PyTorch clip/clamp calls over "
                "valid/invalid bounds with independent oracle"
            ),
            "threshold": (
                "calls.executed >= 180 and calls.errors == 0 and oracle.agreements >= 180"
            ),
            "observed": {
                "calls": {
                    "total": calls_stats.get("total", 0) if calls_ok else 0,
                    "executed": executed,
                    "errors": call_errors,
                },
                "oracle": {
                    "agreements": oracle_agreements,
                    "checks": calls_stats.get("total", 0) if calls_ok else 0,
                },
            },
            "passed": s1,
        },
        {
            "id": "S2",
            "description": (
                "Reproduce at least 60 silent inverted/NaN-bound calls that collapse "
                "outputs to a constant/upper bound instead of erroring"
            ),
            "threshold": (
                "findings.collapsed_cases >= 60 and findings.inverted_bound_cases >= 40 "
                "and findings.nan_bound_cases >= 20"
            ),
            "observed": {"findings": findings},
            "passed": s2,
        },
        {
            "id": "S3",
            "description": (
                "Detect all collapsed/invalid-bound cases with false alarms <=2% on "
                "at least 60 valid-bound controls"
            ),
            "threshold": (
                "detector.recall == 1.0 and controls.total >= 60 "
                "and controls.false_positive_rate <= 0.02"
            ),
            "observed": {
                "detector": {
                    "invalid_cases": calls_stats.get("invalid_cases", 0) if calls_ok else 0,
                    "flagged_invalid": calls_stats.get("flagged_invalid", 0) if calls_ok else 0,
                    "missed": (
                        calls_stats.get("invalid_cases", 0) - calls_stats.get("flagged_invalid", 0)
                        if calls_ok
                        else 0
                    ),
                    "recall": recall,
                },
                "controls": {
                    "total": controls_total,
                    "false_positives": controls_fp,
                    "false_positive_rate": controls_fpr,
                },
            },
            "passed": s3,
        },
        {
            "id": "S4",
            "description": (
                "Safe clip matches the oracle exactly/shape/dtype on at least 60 "
                "valid-bound controls and refuses/raises on at least 25 invalid-bound/"
                "unsupported cases with zero input mutation"
            ),
            "threshold": (
                "repair.valid_exact >= 60 and repair.value_shape_changed == 0 "
                "and repair.refused >= 25 and abstain.incorrectly_accepted == 0"
            ),
            "observed": {
                "repair": {
                    "valid_total": valid_total,
                    "valid_exact": valid_exact,
                    "value_shape_changed": value_shape_changed,
                    "input_changed": input_changed,
                    "refused": refused,
                    "structured_refusals": structured_refusals,
                    "errors": repair_errors,
                },
                "abstain": {
                    "total": abstain_total,
                    "refused": refused,
                    "incorrectly_accepted": incorrectly_accepted,
                },
            },
            "passed": s4,
        },
    ]

    k1_triggered = not calls_ok or not (
        findings["collapsed_cases"] > 0
        and findings["inverted_bound_cases"] > 0
        and findings["nan_bound_cases"] > 0
    )
    k2_triggered = not repairs_ok or not (
        valid_total > 0
        and valid_exact == valid_total
        and value_shape_changed == 0
        and input_changed == 0
        and repair_errors == 0
    )
    k3_triggered = not repairs_ok or not (
        abstain_total > 0
        and refused > 0
        and incorrectly_accepted == 0
        and repair_errors == 0
    )
    k4_triggered = bool(issues)

    kills = [
        {
            "id": "K1",
            "description": (
                "No silent inverted/NaN bound collapse is reproduced on pinned NumPy/PyTorch"
            ),
            "observed": {
                "findings": {
                    "collapsed_cases": findings["collapsed_cases"],
                    "inverted_bound_cases": findings["inverted_bound_cases"],
                    "nan_bound_cases": findings["nan_bound_cases"],
                }
            },
            "triggered": bool(k1_triggered),
        },
        {
            "id": "K2",
            "description": (
                "Any safe_clip changes a valid value/shape/dtype or leaves the input mutated"
            ),
            "observed": {
                "repair": {
                    "valid_total": valid_total,
                    "valid_exact": valid_exact,
                    "value_shape_changed": value_shape_changed,
                    "input_changed": input_changed,
                }
            },
            "triggered": bool(k2_triggered),
        },
        {
            "id": "K3",
            "description": (
                "An invalid/unsupported bound or input receives a definitive clipped tensor"
            ),
            "observed": {
                "abstain": {
                    "total": abstain_total,
                    "refused": refused,
                    "incorrectly_accepted": incorrectly_accepted,
                }
            },
            "triggered": bool(k3_triggered),
        },
        {
            "id": "K4",
            "description": (
                "Checked-in evidence is missing, malformed, hash-mismatched, or "
                "summary-inconsistent; gate fails closed"
            ),
            "observed": {"integrity": {"ok": not issues, "issues": issues}},
            "triggered": bool(k4_triggered),
        },
    ]

    all_success = all(criterion["passed"] for criterion in criteria)
    any_kill = any(kill["triggered"] for kill in kills)
    flags = {
        "silent_collapse_reproduced": bool(
            calls_ok
            and findings["collapsed_cases"] > 0
            and findings["inverted_bound_cases"] > 0
            and findings["nan_bound_cases"] > 0
        ),
        "collapsed_cases_threshold_met": bool(
            calls_ok and findings["collapsed_cases"] >= 60
        ),
        "inverted_bound_cases_threshold_met": bool(
            calls_ok and findings["inverted_bound_cases"] >= 40
        ),
        "nan_bound_cases_threshold_met": bool(
            calls_ok and findings["nan_bound_cases"] >= 20
        ),
        "oracle_agreements_threshold_met": bool(
            calls_ok and executed >= 180 and call_errors == 0 and oracle_agreements >= 180
        ),
        "detector_recall_one": bool(calls_ok and recall == 1.0),
        "controls_fpr_threshold_met": bool(
            calls_ok and controls_total >= 60 and controls_fpr <= 0.02
        ),
        "repair_valid_exact_threshold_met": bool(repairs_ok and valid_exact >= 60),
        "repair_value_shape_unchanged": bool(
            repairs_ok and value_shape_changed == 0 and input_changed == 0
        ),
        "abstention_enforced": bool(
            repairs_ok
            and refused >= 25
            and structured_refusals == refused
            and abstain_total > 0
            and incorrectly_accepted == 0
            and repair_errors == 0
        ),
        "evidence_integrity_ok": not issues,
        "gate_passed": bool(all_success and not any_kill),
    }
    return {
        "schema": "clipbounds.gate/v1",
        "gate_source": (
            "GATE.md (pre-registered, copied from proposals/batch-12-local.md "
            "section 15 clipbounds)"
        ),
        "criteria": criteria,
        "kill_criteria": kills,
        "flags": flags,
        "all_success_passed": bool(all_success),
        "kill_triggered": bool(any_kill),
        "gate_passed": bool(all_success and not any_kill),
    }


def render_gate(gate: dict[str, Any]) -> str:
    payload = dict(gate)
    payload["evidence_sha256"] = {
        name: _sha(REPORTS / name)
        for name in sorted(EVIDENCE)
        if (REPORTS / name).is_file()
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _write_manifest() -> None:
    files = {
        name: _sha(REPORTS / name)
        for name in sorted(EVIDENCE)
        if (REPORTS / name).is_file()
    }
    payload = {"schema": "clipbounds.evidence-sha256/v1", "files": files}
    (REPORTS / MANIFEST_NAME).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    out = REPORTS / "gate.json"
    if args.check:
        if not out.is_file():
            print("reports/gate.json missing", file=sys.stderr)
            return 1
        gate = build_gate()
        text = render_gate(gate)
        if out.read_text(encoding="utf-8") != text:
            print("reports/gate.json is stale relative to reports", file=sys.stderr)
            return 1
        if not gate["gate_passed"]:
            print("gate is fresh but gate_passed=false", file=sys.stderr)
            return 1
        print(json.dumps({"fresh": True, "gate_passed": True}))
        return 0
    if all((REPORTS / name).is_file() for name in EVIDENCE):
        _write_manifest()
    gate = build_gate()
    text = render_gate(gate)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_passed": gate["gate_passed"],
                "all_success_passed": gate["all_success_passed"],
                "kill_triggered": gate["kill_triggered"],
            }
        )
    )
    for criterion in gate["criteria"]:
        observed = json.dumps(criterion["observed"], sort_keys=True)
        print(f"  {criterion['id']}: passed={criterion['passed']} observed={observed}")
    for kill in gate["kill_criteria"]:
        observed = json.dumps(kill["observed"], sort_keys=True)
        print(f"  {kill['id']}: triggered={kill['triggered']} observed={observed}")
    return 0 if gate["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
