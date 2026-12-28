# ClipBounds methodology

## Scope and environment

`clipbounds` audits clipping bounds for NumPy and PyTorch and provides a
bounds-validated `safe_clip` replacement. Runtime dependencies are pinned
`numpy==2.5.5` and `torch==2.9.1` resolved to the CPU wheel `2.9.1+cpu` from
`https://download.pytorch.org/whl/cpu` (Python 3.12.13, CPU-only, no network
at package runtime). All evidence is synthetic and deterministic: tiny 1D/2D
arrays, no model weights, no paid APIs.

## Bounds semantics

For a 1D/2D real numeric input array and optional lower/upper bounds:

- `valid`: both present bounds are finite real numeric scalars, `min <= max`,
  and representable in the input dtype (finite float range; integral within
  integer dtype range).
- `equal`: valid with `min == max`; clipping legitimately returns a constant
  bound for non-NaN elements. Equal bounds are valid controls and are not
  flagged as invalid.
- `inverted`: finite numeric `min > max`. Real `np.clip` and `torch.clamp`
  do not raise; every non-NaN element becomes the upper bound `max` and NaN
  elements remain NaN. This is silent constant collapse.
- `nan`: either bound is NaN. Real `np.clip` and `torch.clamp` return all-NaN
  outputs without raising (no collapse to a finite upper bound, but silent
  total information loss). Also silent collapse.
- `non_finite`: either bound is `+/-Inf`. Real libraries often accept these
  with ordinary clamp semantics, but the proposal and `safe_clip` require
  finite bounds; detector flags them as invalid and `safe_clip` refuses them.
- `out_of_dtype_range`: finite bound outside the target dtype range (e.g.
  `+/-1e40` for float32, `+/-10**20` for int32). NumPy silently casts float
  bounds to `+/-inf` for float dtype or ignores out-of-range integer bounds;
  PyTorch raises `RuntimeError`/`OverflowError`. Both are flagged invalid and
  refused by `safe_clip`.
- `incompatible_dtype`: non-integral bound for an integer dtype.
- `invalid_type` / `missing`: non-numeric/boolean/complex bound, or missing
  required bound (`safe_clip` requires both min and max).

The independent oracle in `experiments/common.py` implements this classifier
and the expected real-call behavior in pure Python; it does not call NumPy or
PyTorch. `experiments/check_gate.py` recomputes every gate metric from stored
raw inputs/bounds/outputs using this oracle.

## Fixtures

### Real call matrix (`reports/calls.json`)

10 deterministic arrays (`experiments/common.py`): 8 float arrays (1D/2D,
float64/float32, finite/NaN/Inf elements including a seeded-looking finite 1D
vector) and 2 int32 arrays (1D/2D finite).

- Float arrays x 14 both-bound scenarios x 2 libraries:
  valid (`-1,2`), valid-low (`0,1`), equal (`1,1`), equal-zero (`0,0`),
  4 inverted variants, `nan-min`, `nan-max`, `nan-both`, 3 non-finite variants
  (`-inf,2`, `0,inf`, `-inf,inf`).
- float32 arrays x 2 out-of-dtype-range scenarios (`-1e40,1e40`;
  `-1e40,1.0`) x 2 libraries.
- int32 arrays x 7 both-bound scenarios (valid, valid-2, equal, equal-zero,
  inverted, inverted-2, out-of-range `-10**20,10**20`) x 2 libraries.
- 4 representative float arrays x one-sided bounds x 2 libraries:
  np.clip with `min` and `max=None`; torch.clamp_min; np.clip with `max` and
  `min=None`; torch.clamp_max; bounds valid/NaN/`+inf` min/`-inf` max.

Total: 328 real calls (320 returned, 8 expected Torch out-of-range raises).
Executed calls count both returned and expected-raised outcomes; `errors`
counts unexpected exceptions only. Oracle agreement checks returned
values/shape/dtype exactly (strict encoded equality) or expected raised type
for expected raises.

Independent collapsing rule: a call is a collapsed case if its bounds are
invalid and the returned output has either all-NaN values or a single unique
non-NaN value. `inverted_bound_cases` and `nan_bound_cases` count collapsed
calls of those kinds; `collapsed_cases` counts all invalid-bound collapses
(including non-finite one-sided `clamp_min(+inf)` / `clamp_max(-inf)`
collapses).

Detector: `detect_bounds` flags `not valid` (inverted, NaN, non-finite,
out-of-dtype-range, incompatible dtype, invalid type, missing, unsupported
dtype) and reports severity (`critical` for inverted/NaN, `high` otherwise)
and collapse risk. `detector.recall = flagged invalid / invalid`; controls are
valid/equal-bound call rows, `controls.false_positive_rate = flagged valid /
valid`. Observed: 216 invalid calls all flagged (recall 1.0), 112 valid
controls all unflagged (FPR 0.0).

### Safe clip evidence (`reports/repairs.json`)

`experiments/run_repairs.py` builds actual objects and calls `safe_clip`:

- 80 valid controls: all arrays x 4 valid/equal both-bound scenarios x 2
  libraries (64 float + 16 int32). Each input is snapshotted before/after;
  output values/shape/dtype are compared against the independent oracle.
- 68 invalid-bound refusal fixtures across NumPy/Torch: inverted, NaN
  min/max/both, `+/-Inf`, out-of-dtype-range (float32/int32), invalid bound
  types (string, bool, complex), missing bounds, non-integral int bound.
- 16 unsupported-input fixtures: Python list/tuple/scalar/None, 3D
  NumPy/Torch, complex/bool/object/string/empty/0D arrays/tensors.

`safe_clip` raises `BoundsError` with fields `code`, `message`, `dtype`; all
84 expected-refused rows refused with `BoundsError` and a non-empty code,
zero mutation (`input_before == input_after`), and no invalid/unsupported input
returned a clipped tensor.

## Pre-registered thresholds

Verbatim in `GATE.md`. Evaluated:

- S1: `calls.executed >= 180`, `calls.errors == 0`, `oracle.agreements >= 180`.
- S2: `findings.collapsed_cases >= 60`, `findings.inverted_bound_cases >= 40`,
  `findings.nan_bound_cases >= 20`.
- S3: `detector.recall == 1.0`, `controls.total >= 60`,
  `controls.false_positive_rate <= 0.02`.
- S4: `repair.valid_exact >= 60`, `repair.value_shape_changed == 0`,
  `repair.refused >= 25`, `abstain.incorrectly_accepted == 0` (also requires
  zero input mutation, all refusals structured `BoundsError`, zero errors).
- Kills K1–K3 from the proposal; K4 is the protocol fail-closed evidence
  integrity check (missing/malformed/hash-mismatched/summary-inconsistent
  evidence). K4 does not weaken any threshold.

## Evidence integrity

`reports/evidence-sha256.json` pins SHA-256 of `calls.json`, `repairs.json`,
`findings.md`. `experiments/check_gate.py` recomputes observations from raw
rows, verifies summary blocks equal recomputed values, verifies hashes,
includes `evidence_sha256` in `reports/gate.json`, and fails closed on any
issue. `--check` verifies `gate.json` is byte-identical to a fresh computation
and passing. Reports are path-free and timestamp-free; JSON non-finite numbers
are encoded as strings `NaN`, `Infinity`, `-Infinity`.

## Reproduction

```bash
uv sync --locked --extra dev
make gate
uv run python experiments/check_gate.py --check
git diff --exit-code -- reports/
```

`make gate` reruns all 328 real calls and 164 safe_clip rows. Consecutive runs
must produce byte-identical reports.

## Limitations

- Synthetic tiny arrays only; counts are not a production prevalence claim.
- Pinned NumPy 2.5.5 / PyTorch 2.9.1+cpu behavior only; out-of-range bound
  handling differs between libraries and could change in other versions.
- Equal bounds (`min == max`) are valid and intentionally produce constant
  outputs; they are controls, not defects.
- `safe_clip` 0.1.0 requires both finite ordered bounds; one-sided finite
  bounds are supported in audit/scan paths but refused by `safe_clip`. It
  supports 1D/2D non-empty real numeric dtypes (float16/32/64 and signed/
  unsigned ints; torch also bfloat16) on CPU only.
- Non-finite `+/-Inf` bounds are refused per strict finite-bound requirement
  even though raw libraries accept them with meaningful semantics.
- No autograd/backward, GPU, performance or large-tensor claims; torch inputs
  are CPU tensors only.
- Reports store raw arrays/rows (about 500 KB) so every gate value is
  recomputable from checked-in evidence.
