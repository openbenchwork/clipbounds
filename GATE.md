# ClipBounds — Pre-registered Gate

Copied verbatim from `/home/moy/workspaces/proposals/batch-12-local.md`
(section `## 15. clipbounds`) before implementation. Thresholds are not weakened.

## 15. `clipbounds`

**Detect silently inverted or NaN clipping bounds in NumPy/PyTorch `clip`/`clamp`, where every value becomes the upper bound, and provide a bounds-validated clip wrapper.**

**AI/ML-related:** Yes — feature preprocessing, gradient/logit clipping and image normalization.

### Problem and impact

`np.clip(x, min, max)` and `torch.clamp(x, min=..., max=...)` accept
`min > max` without error and return the upper bound for every finite value
(and similarly produce constant output for incompatible bounds). A swapped
min/max or misconfigured percentile calibration silently collapses an entire
feature tensor/logit vector to one constant, while shape checks and training
still run. The repair validates bounds before clipping (finite, ordered,
compatible with dtype/device), returns exact results for valid bounds, and
raises/abstains on inverted/NaN bounds.

### Closest prior art and gap

NumPy/PyTorch clip docs describe elementwise clamping but do not require
`a_min <= a_max`; some versions document undefined/upper-bound behavior.
General config validators do not inspect runtime tensor bounds or produce
exact per-tensor clipped-result provenance. Bounded search found no standalone
audit/repair wrapper that detects inverted-bound constant-collapse operations
and emits verified bounds-checked replacements.

### MVP

- Generate deterministic 1D/2D arrays with finite/NaN/Inf values and valid,
  equal, inverted, NaN and out-of-dtype-range bounds; execute real `np.clip`
  and `torch.clamp` / `clamp_min`/`clamp_max`.
- Independent clipping oracle computes valid-bound results and flags
  inverted/NaN bounds; detector reports constant-collapse cases and severity.
- Provide `safe_clip` for NumPy/PyTorch that validates bounds (finite,
  non-NaN, ordered min<=max), returns exact clipped values/shapes/dtypes for
  valid inputs, and raises structured `BoundsError`/abstains on invalid bounds
  with zero input mutation.
- CLI `clipbounds scan|clip` over JSON arrays/bounds; deterministic reports.

### Pre-registered release gate

| Success criterion | Automated verification |
|---|---|
| Execute at least 180 real NumPy/PyTorch clip/clamp calls over valid/invalid bounds with independent oracle | `calls.executed >= 180` and `calls.errors == 0` and `oracle.agreements >= 180` |
| Reproduce at least 60 silent inverted/NaN-bound calls that collapse outputs to a constant/upper bound instead of erroring | `findings.collapsed_cases >= 60` and `findings.inverted_bound_cases >= 40` and `findings.nan_bound_cases >= 20` |
| Detect all collapsed/invalid-bound cases with false alarms <=2% on at least 60 valid-bound controls | `detector.recall == 1.0` and `controls.total >= 60` and `controls.false_positive_rate <= 0.02` |
| Safe clip matches the oracle exactly/shape/dtype on at least 60 valid-bound controls and refuses/raises on at least 25 invalid-bound/unsupported cases with zero input mutation | `repair.valid_exact >= 60` and `repair.value_shape_changed == 0` and `repair.refused >= 25` and `abstain.incorrectly_accepted == 0` |

**Kill criteria.** Kill if no silent inverted/NaN bound collapse is reproduced on
pinned NumPy/PyTorch; if any safe clip changes a valid value/shape/dtype; or if
an invalid/unsupported bound receives a definitive clipped tensor.

### Machine fit

CPU-only pinned NumPy + PyTorch 2.9.1+cpu on tiny synthetic arrays; no model
weights, GPU, paid APIs, or network at runtime.

