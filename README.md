# ClipBounds

**Detect silently inverted or NaN clipping bounds in NumPy/PyTorch `clip`/`clamp` — where outputs collapse to the upper bound or all-NaN — and provide a bounds-validated `safe_clip` wrapper.**

`np.clip(x, min, max)` and `torch.clamp(x, min=..., max=...)` do not require `min <= max` and do not reject NaN bounds. A swapped calibration or misconfigured percentile silently collapses an entire tensor to the upper bound (or all NaN) while shapes and training continue. `clipbounds` audits real NumPy/PyTorch clipping paths against an independent bounds/clipping oracle, detects invalid-bound collapse, and provides `safe_clip` for NumPy and CPU PyTorch that validates finite ordered dtype-compatible bounds, preserves exact clipped values/shape/dtype for valid inputs, and raises structured `BoundsError` on invalid/unsupported inputs with zero mutation.

## Gate result — PASS

Pre-registered criteria in [`GATE.md`](GATE.md) were copied verbatim from `proposals/batch-12-local.md` section `## 15. clipbounds` before implementation; no threshold was weakened. Checked-in evidence comes from real pinned NumPy/PyTorch executions and is recomputed by [`experiments/check_gate.py`](experiments/check_gate.py); `reports/gate.json` has `gate_passed=true`, `all_success_passed=true`, `kill_triggered=false` on pinned `numpy==2.5.5` / `torch==2.9.1+cpu` / Python 3.12, CPU-only.

| Criterion | Requirement | Observed |
|---|---|---|
| S1 | Execute at least 180 real NumPy/PyTorch clip/clamp calls over valid/invalid bounds with independent oracle (`calls.executed >= 180`, `calls.errors == 0`, `oracle.agreements >= 180`) | **328/328** real calls executed (**320** returned + **8** expected Torch out-of-dtype-range raises), **0** errors; independent pure-Python oracle agreements **328/328**. Covers `np.clip` (both/one-sided), `torch.clamp`, `torch.clamp_min`, `torch.clamp_max` across 10 deterministic 1D/2D float64/float32/int32 arrays with finite/NaN/Inf values and valid/equal/inverted/NaN/non-finite/out-of-dtype-range bounds. |
| S2 | Reproduce at least 60 silent inverted/NaN-bound calls that collapse outputs to a constant/upper bound instead of erroring (`findings.collapsed_cases >= 60`, `findings.inverted_bound_cases >= 40`, `findings.nan_bound_cases >= 20`) | **152** collapsed cases: **72** inverted-bound collapses (non-NaN elements become the upper bound) and **64** NaN-bound collapses (all-NaN output); plus 64 non-finite-bound cases, 16 out-of-dtype-range cases, 40 equal-bound valid cases and 72 valid-bound cases. |
| S3 | Detect all collapsed/invalid-bound cases with false alarms <=2% on at least 60 valid-bound controls (`detector.recall == 1.0`, `controls.total >= 60`, `controls.false_positive_rate <= 0.02`) | Recall **216/216 = 1.0** (0 missed); **112** valid-bound controls (72 valid + 40 equal), **0** false positives (**0.0%**). |
| S4 | Safe clip matches oracle exactly/shape/dtype on at least 60 valid-bound controls and refuses/raises on at least 25 invalid-bound/unsupported cases with zero input mutation (`repair.valid_exact >= 60`, `repair.value_shape_changed == 0`, `repair.refused >= 25`, `abstain.incorrectly_accepted == 0`) | `safe_clip` exact **80/80** valid controls (values + shape + dtype), **0** value/shape/dtype changes, **0** input mutations; **84/84** invalid-bound (68) or unsupported-input (16) cases refused with structured `BoundsError` non-empty codes, **0** incorrectly accepted. |
| Kills K1–K3 | No silent inverted/NaN collapse observed; safe clip changes valid value/shape/dtype; invalid/unsupported receives definitive clipping | All clear: 152 collapses observed (72 inverted, 64 NaN); 80/80 exact with 0 input mutation; 0 incorrectly accepted. |
| Integrity K4 | Missing/malformed/hash-mismatched/summary-inconsistent evidence (fail-closed enforcement added on top of proposal kills) | Clear: manifest hashes and recomputed summaries match, 0 issues. |

## Install

```bash
uv sync --locked --extra dev
```

Requires Python `>=3.12,<3.13` and [uv](https://docs.astral.sh/uv/). Runtime dependencies are pinned `numpy==2.5.5` and `torch==2.9.1` resolved to CPU wheel `2.9.1+cpu` from the PyTorch CPU index (`https://download.pytorch.org/whl/cpu`), configured in `pyproject.toml` like other CPU-only packages. No GPU, model weights, paid APIs or network at runtime.

## CLI

`clipbounds scan` audits bounds and real default NumPy/PyTorch clipping paths; `clipbounds clip` runs `safe_clip` on a JSON array. Input JSON is an object with `values` (1D or 2D nested array), bounds (`min`/`max` at top level or under `bounds`), optional `dtype` (default `float64`), optional `library` (`numpy` default or `torch`). Non-finite values/bounds can be supplied as JSON strings `"NaN"`, `"Infinity"`, `"-Infinity"` (or Python JSON `NaN`/`Infinity` tokens); outputs use the strict strings.

```bash
uv run clipbounds scan examples/valid.json
uv run clipbounds scan examples/inverted.json
uv run clipbounds scan examples/nan_bound.json
uv run clipbounds clip examples/valid.json
uv run clipbounds clip examples/torch_valid.json
uv run clipbounds clip examples/inverted.json   # exits 2, status "refused", BoundsError
```

`scan` exits 0 when a report is produced (even for flagged invalid bounds), printing deterministic JSON with `bounds_analysis`, `flagged`, `severity`, `collapse_risk`, `flags`, `oracle`, `default_path` (real library output or expected raised type), `collapsed`, `collapse_kind`, and `safe_clip` outcome/refusal. `clip` exits 0 with `{status:"ok", library, shape, dtype, values, bounds_valid:true}` or 2 with `{status:"refused", error_type:"BoundsError", error_code, reason, bounds}`; malformed JSON exits 2 with `status:"error"`. Outputs contain no host paths or timestamps.

## Python API

```python
import numpy as np
import torch
from clipbounds import BoundsError, analyze_bounds, detect_bounds, safe_clip, scan_clip

x = np.array([[-2.0, 0.0, 4.0], [0.5, np.nan, 1.0]])
y = safe_clip(x, -1.0, 2.0)
assert y.shape == x.shape and y.dtype == x.dtype
assert np.array_equal(y, np.clip(x, -1.0, 2.0), equal_nan=True)

t = torch.tensor([-2.0, 0.0, 4.0], dtype=torch.float32)
yt = safe_clip(t, min=-1.0, max=2.0)
assert yt.dtype == torch.float32 and yt.tolist() == [-1.0, 0.0, 2.0]

print(detect_bounds(2.0, -1.0, "float64")["flags"])
# ['invalid_bounds:inverted']

try:
    safe_clip(x, 2.0, -1.0)
except BoundsError as exc:
    print(exc.code, exc.message)   # inverted_bounds inverted bounds: min 2.0 > max -1.0

report = scan_clip([-2.0, 0.0, 4.0], 2.0, -1.0, library="numpy")
assert report["flagged"] and report["collapsed"]
assert report["safe_clip"]["outcome"] == "refused"

assert analyze_bounds(float("nan"), 2.0, "float32")["kind"] == "nan"
```

- `safe_clip(x, min, max)` accepts 1D/2D non-empty NumPy arrays or CPU torch tensors of supported real numeric dtypes (NumPy float16/32/64, signed/unsigned ints; torch additionally bfloat16). Requires both finite real numeric bounds with `min <= max`, dtype-compatible (integral/in-range for ints; finite representable for floats). Returns a new object with exact clipped values, same shape and dtype, including NaN/Inf input semantics; never mutates `x`. Raises `BoundsError(code, message, dtype, bounds)` with `code` in `inverted_bounds`, `nan_bound`, `non_finite_bound`, `out_of_dtype_range`, `incompatible_bound_dtype`, `invalid_bound_type`, `missing_bound`, `unsupported_dtype`, `unsupported_shape`, `unsupported_input`, `unsupported_device`.
- `analyze_bounds(min, max, dtype=None, require_both=False)` and `detect_bounds(min, max, dtype=None)` classify bounds and report detector flags, severity (`critical` for inverted/NaN, `high` otherwise), collapse risk.
- `scan_clip(values, min, max, library="numpy", dtype=None)` runs real NumPy/PyTorch default clipping, classifies collapse/oracle outcome, and reports what `safe_clip` would do.
- `reference_clip(values, min, max, dtype)` is a pure-Python elementwise clip for valid finite ordered bounds.

## Prior art and gap

Bounded local documentation review found no standalone audit/repair utility that flags inverted/NaN/out-of-range clipping bounds, measures silent constant collapse across real NumPy and PyTorch calls, and emits a verified bounds-checked replacement. Adjacent documentation:

- NumPy [`np.clip`](https://numpy.org/doc/stable/reference/generated/numpy.clip.html) documents `a_min`/`a_max` values but does not require `a_min <= a_max` or reject NaN/out-of-range bounds; inversion clamps to the upper bound.
- PyTorch [`torch.clamp`](https://pytorch.org/docs/stable/generated/torch.clamp.html) / [`clamp_min`](https://pytorch.org/docs/stable/generated/torch.clamp_min.html) / [`clamp_max`](https://pytorch.org/docs/stable/generated/torch.clamp_max.html) document elementwise clamping; inverted bounds silently collapse to the upper bound and NaN bounds produce all-NaN outputs, while out-of-range bounds raise on CPU.
- SciPy/NumPy `clip` parameters and generic config validators check config types/ranges but do not inspect runtime tensor bounds, classify silent collapse per call, or produce a verified bounds-checked wrapper report. Bounded search did not find an equivalent NumPy+PyTorch audit/detector plus `safe_clip` replacement.

The contribution here is the cross-runtime audit-and-repair package: deterministic 1D/2D fixtures with finite/NaN/Inf and valid/equal/inverted/NaN/non-finite/out-of-dtype-range bounds, real NumPy/PyTorch `clip`/`clamp`/`clamp_min`/`clamp_max` execution, independent pure-Python oracle, collapse/detector reports, safe clip with exact values/shape/dtype and structured refusals, deterministic CLI/API, and a recomputable fail-closed gate.

## Evidence and reproduction

Checked-in deterministic evidence (no timestamps or host paths; non-finite floats encoded as strict-JSON strings):

- `reports/calls.json`: 328 real calls with raw input/bounds, actual output/shape/dtype or expected raised type, independent recomputation-facing fields, call/oracle/findings/detector/controls summaries.
- `reports/repairs.json`: 80 valid `safe_clip` controls, 68 invalid-bound refusals, 16 unsupported-input refusals with before/after input snapshots, returned outputs, error type/code, summaries.
- `reports/findings.md`: deterministic rendered summary.
- `reports/evidence-sha256.json`: pinned SHA-256 manifest of evidence files.
- `reports/gate.json`: per-criterion/kill observations, flags, evidence hashes, `gate_passed=true`.

`experiments/check_gate.py` never trusts stored booleans or summaries: it recomputes the independent pure-Python bounds classifier, expected clip outputs/raises, collapse classification, detector recall/FPR and repair exactness from raw rows, verifies summary consistency and every SHA-256 hash, and fails closed (all gates false / K4 triggered) on missing, malformed, tampered or stale evidence. `--check` verifies `gate.json` is byte-identical to a fresh recomputation and passing.

```bash
make gate                                   # rerun all real calls/repairs + gate + freshness
uv run python experiments/check_gate.py --check
uv run pytest -q                            # unit, live NumPy/PyTorch, CLI, tamper/freshness tests
uv run ruff check .
uv build
git diff --exit-code -- reports/            # deterministic byte-for-byte reports
```

See [`docs/methodology.md`](docs/methodology.md) for exact fixture matrix, definitions, oracle formulas, integrity rules and limitations; [`GATE.md`](GATE.md) holds the verbatim pre-registered gate; [`CHANGELOG.md`](CHANGELOG.md) records 0.1.0.

## Limitations and caveats

- **Synthetic fixtures only.** Counts come from deterministic tiny 1D/2D arrays and are not a production prevalence estimate.
- **Pinned versions/dtypes.** Observed behavior is specific to NumPy 2.5.5 and PyTorch 2.9.1+cpu on x86-64 Linux; out-of-range bound behavior differs between libraries (NumPy silently casts/ignores, Torch raises `RuntimeError`/`OverflowError`) and may change across versions.
- **Expected raises.** Eight out-of-dtype-range Torch calls raise as expected; they are recorded with `outcome:"raised"`, counted as executed calls with 0 errors, and oracle agreement verifies the expected exception type.
- **Equal bounds are valid.** `min == max` intentionally produces constant output and is a valid control, not flagged as invalid collapse. NaN/Inf inputs with valid bounds are clipped per library semantics (NaNs preserved).
- **Strict finite bounds.** `safe_clip` requires both bounds present and finite; `+/-Inf` and one-sided bounds are refused for safety (`non_finite_bound`/`missing_bound`), even though raw NumPy/PyTorch accept `+/-Inf`/one-sided clipping meaningfully. Audit/scan paths still analyze one-sided and infinite bounds.
- **Input scope.** `safe_clip` supports 1D/2D non-empty real numeric NumPy arrays and CPU torch tensors only; complex/bool/object/string, 0D/3D+, empty arrays/tensors, non-array Python containers, non-CPU tensors and unsupported dtypes raise structured `BoundsError`. No autograd/backward, GPU, performance or large-tensor claims.
- **Report size.** Reports retain raw arrays/rows so every gate value is recomputable from checked-in evidence.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
