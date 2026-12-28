#!/usr/bin/env python3
"""Render deterministic path-free reports/findings.md from checked-in evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from common import REPORTS  # noqa: E402


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def main() -> int:
    calls = _load("calls.json")
    repairs = _load("repairs.json")
    c = calls["calls"]
    o = calls["oracle"]
    f = calls["findings"]
    d = calls["detector"]
    ctl = calls["controls"]
    r = repairs["repair"]
    a = repairs["abstain"]

    lines = [
        "# ClipBounds — findings",
        "",
        "Generated deterministically from checked-in evidence by `experiments/render_findings.py`.",
        f"Pinned environment: NumPy `{calls['numpy_version']}`, PyTorch `{calls['torch_version']}`, Python 3.12, CPU-only.",
        "",
        "## Observed metrics",
        "",
        "| Metric | Observed |",
        "|---|---|",
        f"| Real NumPy/PyTorch calls executed / total | {c['executed']} / {c['total']} |",
        f"| Calls returned / raised expected | {c['returned']} / {c['raised_expected']} |",
        f"| Call errors | {c['errors']} |",
        f"| Independent oracle agreements | {o['agreements']} / {o['checks']} |",
        f"| Collapsed cases (invalid bounds) | {f['collapsed_cases']} |",
        f"| Inverted-bound collapsed cases | {f['inverted_bound_cases']} |",
        f"| NaN-bound collapsed cases | {f['nan_bound_cases']} |",
        f"| Non-finite-bound cases | {f['nonfinite_bound_cases']} |",
        f"| Out-of-dtype-range cases | {f['out_of_dtype_range_cases']} |",
        f"| Equal-bound valid cases | {f['equal_bound_cases']} |",
        f"| Valid-bound cases | {f['valid_bound_cases']} |",
        f"| Detector invalid cases flagged / invalid | {d['flagged_invalid']} / {d['invalid_cases']} (recall {d['recall']}) |",
        f"| Valid-bound controls | {ctl['total']} |",
        f"| Control false positives | {ctl['false_positives']} (FPR {ctl['false_positive_rate']}) |",
        f"| Safe clip valid exact | {r['valid_exact']} / {r['valid_total']} |",
        f"| Safe clip value/shape/dtype changes | {r['value_shape_changed']} |",
        f"| Safe clip input mutations | {r['input_changed']} |",
        f"| Safe clip refused rows (structured refusals) | {r['refused']} ({r['structured_refusals']}) |",
        f"| Invalid-bound refusal fixtures | {r['invalid_bound_cases']} |",
        f"| Unsupported-input refusal fixtures | {r['unsupported_input_cases']} |",
        f"| Refusal errors | {r['errors']} |",
        f"| Abstain rows incorrectly accepted | {a['incorrectly_accepted']} |",
        "",
        "## Example silent collapse",
        "",
        "- For `np.clip(x, min=2.0, max=-1.0)` and `torch.clamp(x, min=2.0, max=-1.0)`, both",
        "  return `-1.0` for every non-NaN element instead of raising: inverted bounds collapse",
        "  the tensor to the upper bound.",
        "- For NaN bounds (for example `max=NaN`), both return all-NaN outputs without raising.",
        "- `safe_clip` validates bounds first, raises structured `BoundsError` (`inverted_bounds`,",
        "  `nan_bound`, `non_finite_bound`, `out_of_dtype_range`, ...), and leaves inputs unchanged.",
        "",
        "## Notes and limitations",
        "",
        "- All counts are recomputed by `experiments/check_gate.py` from per-call raw inputs/outputs",
        "  and per-repair rows with an independent pure-Python oracle; summaries and hashes are",
        "  verified and the gate fails closed on missing/malformed/tampered evidence.",
        "- Fixtures are synthetic deterministic 1D/2D arrays over float64/float32/int32 with",
        "  finite/NaN/Inf elements, covering valid, equal, inverted, NaN, non-finite and",
        "  out-of-dtype-range bounds; no model weights, GPU, or network at runtime.",
        "- Torch out-of-dtype-range calls raise RuntimeError/OverflowError as expected; these are",
        "  recorded as expected raised outcomes, while NumPy versions silently cast/ignore bounds.",
        "- `safe_clip` in 0.1.0 requires both finite ordered bounds and supports 1D/2D non-empty",
        "  NumPy arrays and CPU torch tensors of real numeric dtypes; one-sided bounds and unsupported",
        "  shapes/dtypes/devices refuse with `BoundsError`.",
        "- Reports contain no host paths or timestamps; non-finite floats are encoded as the strings",
        "  `NaN`, `Infinity`, `-Infinity` for strict deterministic JSON.",
        "",
    ]
    text = "\n".join(lines)
    (REPORTS / "findings.md").write_text(text, encoding="utf-8")
    print("wrote reports/findings.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
