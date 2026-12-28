# Changelog

## 0.1.0 — 2026-12-28

Initial release.

- Added real NumPy/PyTorch clip/clamp audit evidence: 328 calls across
  `np.clip`, `torch.clamp`, `torch.clamp_min`, `torch.clamp_max` on
  deterministic 1D/2D float64/float32/int32 arrays with finite/NaN/Inf values
  and valid/equal/inverted/NaN/non-finite/out-of-dtype-range bounds.
- Added independent pure-Python bounds/clipping oracle and `detect_bounds`
  detector flags for inverted, NaN, non-finite, out-of-dtype-range and invalid
  bounds, with collapse risk/severity; observed 152 silent collapsed cases
  (72 inverted, 64 NaN) and detector recall 216/216 = 1.0 on 112 valid-bound
  controls (0 false positives).
- Added `safe_clip` for 1D/2D NumPy arrays and CPU torch tensors validating
  finite ordered dtype-compatible bounds, preserving exact clipped
  values/shape/dtype with zero input mutation, and raising structured
  `BoundsError` (`error_code`, `message`, `dtype`) on invalid bounds or
  unsupported inputs.
- Added `analyze_bounds`, `detect_bounds`, `reference_clip`, `scan_clip`, and
  CLI `clipbounds scan|clip` over JSON arrays/bounds with deterministic strict
  JSON output (non-finite values encoded as strings) and non-zero exit on
  refusal/error.
- Added pre-registered gate `GATE.md` copied verbatim from
  `proposals/batch-12-local.md` section `15. clipbounds`, recomputed from
  checked-in real-run evidence by `experiments/check_gate.py`, with SHA-256
  manifest, summary consistency and fail-closed integrity checks.
- Gate 0.1.0 result: **PASS** (`gate_passed=true`, `all_success_passed=true`,
  `kill_triggered=false`): 328/328 calls 0 errors and oracle agreements 328/328;
  152 collapsed (72 inverted, 64 NaN); detector recall 1.0 with 0/112 control
  false positives; safe_clip 80/80 exact with 0 value/shape/dtype changes and
  84 structured refusals with 0 incorrectly accepted.
- Dependencies bounded to pinned `numpy==2.5.5` and `torch==2.9.1+cpu`; no
  model weights, GPU, paid APIs or network at runtime.
