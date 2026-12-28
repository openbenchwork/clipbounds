"""CLI tests for clipbounds scan and clip over JSON arrays/bounds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clipbounds.cli import main


def _write(tmp_path: Path, name: str, payload: object) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_scan_valid_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(
        tmp_path,
        "valid.json",
        {"values": [-2.0, 0.0, 0.5, 4.0], "min": -1.0, "max": 2.0},
    )
    code = main(["scan", str(path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["flagged"] is False
    assert payload["bounds_analysis"]["kind"] == "valid"
    assert payload["default_path"]["outcome"] == "returned"
    assert payload["default_path"]["values"] == [-1.0, 0.0, 0.5, 2.0]
    assert payload["safe_clip"]["outcome"] == "ok"
    assert payload["safe_clip"]["values"] == [-1.0, 0.0, 0.5, 2.0]
    assert payload["collapsed"] is False


def test_cli_scan_inverted_2d_collapse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(
        tmp_path,
        "inverted.json",
        {"values": [[-2.0, 0.0], [0.5, 4.0]], "bounds": {"min": 2.0, "max": -1.0}},
    )
    code = main(["scan", str(path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["flagged"] is True
    assert payload["severity"] == "critical"
    assert payload["collapse_risk"] is True
    assert payload["bounds_analysis"]["kind"] == "inverted"
    assert payload["collapsed"] is True
    assert payload["collapse_kind"] == "constant_non_nan"
    assert payload["default_path"]["values"] == [[-1.0, -1.0], [-1.0, -1.0]]
    assert payload["safe_clip"]["outcome"] == "refused"
    assert payload["safe_clip"]["error_code"] == "inverted_bounds"


def test_cli_scan_nan_bound_all_nan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "nan.json", {"values": [1.0, 2.0], "min": "NaN", "max": 2.0})
    code = main(["scan", str(path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["flagged"] is True
    assert payload["bounds_analysis"]["kind"] == "nan"
    assert payload["collapsed"] is True
    assert payload["collapse_kind"] == "all_nan"
    assert payload["default_path"]["values"] == ["NaN", "NaN"]
    assert payload["safe_clip"]["error_code"] == "nan_bound"


def test_cli_scan_torch_out_of_range_raises(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(
        tmp_path,
        "range.json",
        {"values": [1.0, 2.0], "min": -1e40, "max": 1e40, "dtype": "float32", "library": "torch"},
    )
    code = main(["scan", str(path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["flagged"] is True
    assert payload["bounds_analysis"]["kind"] == "out_of_dtype_range"
    assert payload["default_path"]["outcome"] == "raised"
    assert payload["default_path"]["raised_type"] in ("RuntimeError", "OverflowError")
    assert payload["safe_clip"]["outcome"] == "refused"


def test_cli_scan_malformed_and_missing_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert main(["scan", str(broken)]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert "input error" in payload["error"]
    missing = _write(tmp_path, "missing.json", {"min": 0, "max": 1})
    assert main(["scan", str(missing)]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert "values" in payload["error"]


def test_cli_clip_valid_numpy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "valid.json", {"values": [-2.0, 0.0, 4.0], "min": -1.0, "max": 2.0})
    code = main(["clip", str(path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "bounds_valid": True,
        "dtype": "float64",
        "library": "numpy",
        "shape": [3],
        "status": "ok",
        "values": [-1.0, 0.0, 2.0],
    }


def test_cli_clip_valid_torch_2d(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(
        tmp_path,
        "valid_torch.json",
        {"values": [[-2.0, 0.0], [0.5, 4.0]], "min": -1.0, "max": 2.0, "library": "torch", "dtype": "float32"},
    )
    code = main(["clip", str(path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["library"] == "torch"
    assert payload["dtype"] == "float32"
    assert payload["shape"] == [2, 2]
    assert payload["values"] == [[-1.0, 0.0], [0.5, 2.0]]


def test_cli_clip_encodes_nonfinite_values(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(
        tmp_path,
        "special.json",
        {"values": [-2.0, "NaN", "Infinity", "-Infinity"], "min": -1.0, "max": 2.0},
    )
    code = main(["clip", str(path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["values"] == [-1.0, "NaN", 2.0, -1.0]


def test_cli_clip_refuses_inverted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "inverted.json", {"values": [1.0, 2.0], "min": 2.0, "max": -1.0})
    code = main(["clip", str(path)])
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "refused"
    assert payload["error_type"] == "BoundsError"
    assert payload["error_code"] == "inverted_bounds"
    assert payload["bounds"] == {"min": 2.0, "max": -1.0}


def test_cli_clip_refuses_nan_and_missing_bounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, "nan.json", {"values": [1.0], "min": "NaN", "max": 2.0})
    assert main(["clip", str(path)]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "refused"
    assert payload["error_code"] == "nan_bound"
    missing = _write(tmp_path, "one.json", {"values": [1.0], "min": 0.0})
    assert main(["clip", str(missing)]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "missing_bound"


def test_cli_clip_refuses_unsupported_shape(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(
        tmp_path,
        "3d.json",
        {"values": [[[1.0, 2.0], [3.0, 4.0]]], "min": 0.0, "max": 1.0},
    )
    code = main(["clip", str(path)])
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "refused"
    assert payload["error_code"] == "unsupported_shape"


def test_cli_library_and_dtype_flags_override(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(
        tmp_path,
        "flags.json",
        {"values": [-2.0, 0.0, 4.0], "min": -1.0, "max": 2.0, "library": "numpy", "dtype": "float64"},
    )
    assert main(["clip", str(path), "--library", "torch", "--dtype", "float32"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["library"] == "torch"
    assert payload["dtype"] == "float32"


def test_cli_deterministic_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "scores.json", {"values": [4.0, 4.0, 0.0], "min": 2.0, "max": 1.0})
    assert main(["scan", str(path)]) == 0
    first_scan = capsys.readouterr().out
    assert main(["scan", str(path)]) == 0
    second_scan = capsys.readouterr().out
    assert first_scan == second_scan
    assert main(["clip", str(path)]) == 2
    first_clip = capsys.readouterr().out
    assert main(["clip", str(path)]) == 2
    second_clip = capsys.readouterr().out
    assert first_clip == second_clip


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "clipbounds 0.1.0" in capsys.readouterr().out
