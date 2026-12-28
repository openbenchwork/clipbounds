"""Gate freshness, tamper detection, manifest integrity and fail-closed tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
EVIDENCE = ["calls.json", "findings.md", "repairs.json"]
MANIFEST = "evidence-sha256.json"


def _load_gate_module() -> ModuleType:
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("clipbounds_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_reports(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in EVIDENCE + [MANIFEST, "gate.json"]:
        shutil.copy2(REPORTS / name, tmp_path / name)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rewrite_manifest(tmp_path: Path) -> None:
    files = {}
    for name in EVIDENCE:
        files[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    _write(
        tmp_path / MANIFEST,
        {"schema": "clipbounds.evidence-sha256/v1", "files": files},
    )


def test_gate_fresh_passed_and_expected_observations() -> None:
    module = _load_gate_module()
    gate = module.build_gate()
    assert module.render_gate(gate) == (REPORTS / "gate.json").read_text(encoding="utf-8")
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert gate["schema"] == "clipbounds.gate/v1"
    assert [c["id"] for c in gate["criteria"]] == ["S1", "S2", "S3", "S4"]
    assert [k["id"] for k in gate["kill_criteria"]] == ["K1", "K2", "K3", "K4"]
    assert all(c["passed"] for c in gate["criteria"])
    assert all(not k["triggered"] for k in gate["kill_criteria"])
    assert gate["flags"]["evidence_integrity_ok"] is True
    assert gate["flags"]["gate_passed"] is True
    assert module.main(["--check"]) == 0

    observed = {c["id"]: c["observed"] for c in gate["criteria"]}
    assert observed["S1"]["calls"]["executed"] == 328
    assert observed["S1"]["calls"]["errors"] == 0
    assert observed["S1"]["oracle"]["agreements"] == 328
    assert observed["S2"]["findings"]["collapsed_cases"] == 152
    assert observed["S2"]["findings"]["inverted_bound_cases"] == 72
    assert observed["S2"]["findings"]["nan_bound_cases"] == 64
    assert observed["S3"]["detector"]["recall"] == 1.0
    assert observed["S3"]["controls"]["total"] >= 60
    assert observed["S3"]["controls"]["false_positive_rate"] == 0.0
    assert observed["S4"]["repair"]["valid_exact"] == observed["S4"]["repair"]["valid_total"]
    assert observed["S4"]["repair"]["value_shape_changed"] == 0
    assert observed["S4"]["repair"]["refused"] >= 25
    assert observed["S4"]["abstain"]["incorrectly_accepted"] == 0
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K1"]["triggered"] is False
    assert kills["K2"]["triggered"] is False
    assert kills["K3"]["triggered"] is False
    assert kills["K4"]["observed"]["integrity"]["issues"] == []


def test_reports_path_free_strict_json_and_hashes_match() -> None:
    gate_json = _read(REPORTS / "gate.json")
    manifest = _read(REPORTS / MANIFEST)
    for name in EVIDENCE + ["gate.json", MANIFEST]:
        path = REPORTS / name
        assert path.is_file(), name
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text
        assert "/workspaces/" not in text
        assert "/tmp/" not in text
        assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", text)
        assert 0 < len(text)
        if name.endswith(".json"):
            assert ": NaN" not in text
            assert ": Infinity" not in text
            assert ": -Infinity" not in text
            json.loads(text)
    for name in EVIDENCE:
        digest = hashlib.sha256((REPORTS / name).read_bytes()).hexdigest()
        assert manifest["files"][name] == digest
        assert gate_json["evidence_sha256"][name] == digest
    assert gate_json["schema"] == "clipbounds.gate/v1"


def test_tampered_call_error_fails_s1_and_k4(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "calls.json")
    data["rows"][0]["error"] = "tampered"
    _write(tmp_path / "calls.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S1"]["passed"] is False
    assert crit["S1"]["observed"]["calls"]["errors"] == 1
    assert crit["S1"]["observed"]["calls"]["executed"] == 327
    assert kills["K4"]["triggered"] is True
    assert gate["flags"]["evidence_integrity_ok"] is False


def test_removing_invalid_rows_fails_s2_and_triggers_k1(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "calls.json")
    data["rows"] = [row for row in data["rows"] if row["bounds_valid"] is True]
    _write(tmp_path / "calls.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S2"]["passed"] is False
    assert crit["S2"]["observed"]["findings"]["collapsed_cases"] == 0
    assert kills["K1"]["triggered"] is True


def test_tampered_detector_flags_fail_s3(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "calls.json")
    for row in data["rows"]:
        row["detector_flagged"] = False
    _write(tmp_path / "calls.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S3"]["passed"] is False
    assert crit["S3"]["observed"]["detector"]["recall"] == 0.0


def test_control_false_positives_fail_s3(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "calls.json")
    valid_rows = [row for row in data["rows"] if row["bounds_valid"] is True]
    assert len(valid_rows) == 112
    for row in valid_rows[:3]:
        row["detector_flagged"] = True
    _write(tmp_path / "calls.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S3"]["passed"] is False
    assert crit["S3"]["observed"]["controls"]["false_positives"] == 3
    assert crit["S3"]["observed"]["controls"]["false_positive_rate"] > 0.02


def test_tampered_repair_value_fails_s4_and_k2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "repairs.json")
    row = next(item for item in data["rows"] if item["outcome"] == "returned")
    row["returned_values"][0] = row["returned_values"][0] + 1.0
    _write(tmp_path / "repairs.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S4"]["passed"] is False
    assert crit["S4"]["observed"]["repair"]["value_shape_changed"] == 1
    assert crit["S4"]["observed"]["repair"]["valid_exact"] == 79
    assert kills["K2"]["triggered"] is True


def test_tampered_repair_dtype_fails_s4_and_k2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "repairs.json")
    row = next(item for item in data["rows"] if item["outcome"] == "returned")
    row["returned_dtype"] = "float32"
    _write(tmp_path / "repairs.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S4"]["passed"] is False
    assert crit["S4"]["observed"]["repair"]["value_shape_changed"] == 1
    assert kills["K2"]["triggered"] is True


def test_tampered_input_mutation_fails_s4_and_k2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "repairs.json")
    row = next(item for item in data["rows"] if item["outcome"] == "returned")
    row["input_after"][0] = 999.0
    _write(tmp_path / "repairs.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S4"]["passed"] is False
    assert crit["S4"]["observed"]["repair"]["input_changed"] == 1
    assert kills["K2"]["triggered"] is True


def test_tampered_abstain_acceptance_fails_s4_and_k3(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "repairs.json")
    row = next(item for item in data["rows"] if item["input_kind"] == "python_list")
    row["outcome"] = "returned"
    row["error_type"] = None
    row["error_code"] = None
    row["returned_values"] = [0.0, 0.0]
    row["returned_shape"] = [2]
    row["returned_dtype"] = "float64"
    _write(tmp_path / "repairs.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S4"]["passed"] is False
    assert crit["S4"]["observed"]["abstain"]["incorrectly_accepted"] == 1
    assert kills["K3"]["triggered"] is True


def test_missing_reports_fail_closed(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    assert gate["all_success_passed"] is False
    assert gate["kill_triggered"] is True
    assert all(not c["passed"] for c in gate["criteria"])
    assert all(k["triggered"] for k in gate["kill_criteria"])
    assert gate["flags"]["evidence_integrity_ok"] is False


def test_manifest_hash_mismatch_fails_closed_even_with_valid_rows(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    with (tmp_path / "findings.md").open("a", encoding="utf-8") as handle:
        handle.write("\ntampered\n")
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is True
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K4"]["triggered"] is True
    assert any("hash-mismatch" in issue for issue in kills["K4"]["observed"]["integrity"]["issues"])
    assert module.main(["--check"]) != 0


def test_summary_mismatch_fails_closed_even_with_updated_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "calls.json")
    data["findings"]["collapsed_cases"] = 999
    _write(tmp_path / "calls.json", data)
    _rewrite_manifest(tmp_path)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K4"]["triggered"] is True
    assert any(
        "summary-mismatch:findings.collapsed_cases" in issue
        for issue in kills["K4"]["observed"]["integrity"]["issues"]
    )


def test_check_mode_detects_stale_gate_json(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    assert module.main(["--check"]) == 0
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(gate_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert module.main(["--check"]) != 0
    gate_path.unlink()
    assert module.main(["--check"]) != 0
