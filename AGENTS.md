# AGENTS.md — clipbounds

## Project

Detect silent inverted/NaN/out-of-range clipping-bound collapse in NumPy and
PyTorch `clip`/`clamp`/`clamp_min`/`clamp_max`, and provide bounds-validated
`safe_clip` with structured `BoundsError` refusals. Public repo
`openbenchwork/clipbounds` (Apache-2.0), Python 3.12, pinned `numpy==2.5.5`
and `torch==2.9.1` (CPU wheel from the PyTorch CPU index), CPU-only.

## Rules

- Work only in this repo. No model weights, GPU, paid APIs, secrets, or network
  at package runtime. PyTorch must resolve from the pinned CPU index in
  `pyproject.toml`/`uv.lock`.
- Pre-registered gate is `GATE.md` (copied verbatim from
  `proposals/batch-12-local.md` section `15. clipbounds` before
  implementation). Never weaken S1–S4 or kills K1–K3; K4 is the fail-closed
  evidence-integrity enforcement.
- Evidence must come from real NumPy/PyTorch calls in `experiments/`.
  `experiments/check_gate.py` recomputes every observed value from per-row raw
  inputs/outputs with an independent pure-Python oracle, verifies the SHA-256
  manifest and summaries, and fails closed on missing/malformed/tampered/stale
  evidence.
- Keep reports path-free and deterministic (no timestamps/runtime randomness).
  Non-finite floats in reports/CLI are encoded as strict-JSON strings `NaN`,
  `Infinity`, `-Infinity`. CI regenerates every report and runs
  `git diff --exit-code -- reports/`.
- `safe_clip` must validate finite real numeric bounds (`min <= max`,
  dtype-compatible), preserve exact clipped values/shape/dtype on valid 1D/2D
  CPU NumPy arrays/torch tensors, never mutate inputs, and raise structured
  `BoundsError` for invalid bounds or unsupported inputs (one-sided bounds,
  NaN/Inf/out-of-range/invalid bounds, mismatched dtype, empty/3D, non-numeric
  dtypes, non-array/tensor objects).

## Commands

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q
uv run python experiments/check_gate.py --check
uv build
make gate                 # regenerate evidence + manifest + gate and verify freshness
```

## Snapshot (checked-in reports, NumPy 2.5.5, PyTorch 2.9.1+cpu)

- S1: 328/328 real calls executed (320 returned + 8 expected Torch
  out-of-dtype-range raises), 0 errors; independent oracle agreements 328/328.
- S2: 152 collapsed cases; 72 inverted-bound collapsed, 64 NaN-bound collapsed
  (plus 64 non-finite-bound cases, 16 out-of-dtype-range cases, 40 equal-bound
  and 72 valid-bound cases).
- S3: detector recall 216/216 = 1.0; 112 valid-bound controls (72 valid + 40
  equal), 0 false positives (FPR 0.0).
- S4: safe_clip valid exact 80/80, value_shape_changed 0, input_changed 0;
  refused 84/84 structured (68 invalid-bound + 16 unsupported-input);
  abstain.incorrectly_accepted 0.
- K1–K3 clear; K4 integrity issues empty (`gate_passed=true`).

Limitations: synthetic deterministic fixtures; pinned CPU NumPy/PyTorch only;
safe_clip requires both finite ordered bounds and 1D/2D non-empty supported
real numeric dtypes (bfloat16 supported for torch input, no NumPy bfloat16);
no autograd/training verification; reports store raw arrays to make all gate
values recomputable.
