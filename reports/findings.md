# ClipBounds — findings

Generated deterministically from checked-in evidence by `experiments/render_findings.py`.
Pinned environment: NumPy `2.5.5`, PyTorch `2.9.1+cpu`, Python 3.12, CPU-only.

## Observed metrics

| Metric | Observed |
|---|---|
| Real NumPy/PyTorch calls executed / total | 328 / 328 |
| Calls returned / raised expected | 320 / 8 |
| Call errors | 0 |
| Independent oracle agreements | 328 / 328 |
| Collapsed cases (invalid bounds) | 152 |
| Inverted-bound collapsed cases | 72 |
| NaN-bound collapsed cases | 64 |
| Non-finite-bound cases | 64 |
| Out-of-dtype-range cases | 16 |
| Equal-bound valid cases | 40 |
| Valid-bound cases | 72 |
| Detector invalid cases flagged / invalid | 216 / 216 (recall 1.0) |
| Valid-bound controls | 112 |
| Control false positives | 0 (FPR 0.0) |
| Safe clip valid exact | 80 / 80 |
| Safe clip value/shape/dtype changes | 0 |
| Safe clip input mutations | 0 |
| Safe clip refused rows (structured refusals) | 84 (84) |
| Invalid-bound refusal fixtures | 68 |
| Unsupported-input refusal fixtures | 16 |
| Refusal errors | 0 |
| Abstain rows incorrectly accepted | 0 |

## Example silent collapse

- For `np.clip(x, min=2.0, max=-1.0)` and `torch.clamp(x, min=2.0, max=-1.0)`, both
  return `-1.0` for every non-NaN element instead of raising: inverted bounds collapse
  the tensor to the upper bound.
- For NaN bounds (for example `max=NaN`), both return all-NaN outputs without raising.
- `safe_clip` validates bounds first, raises structured `BoundsError` (`inverted_bounds`,
  `nan_bound`, `non_finite_bound`, `out_of_dtype_range`, ...), and leaves inputs unchanged.

## Notes and limitations

- All counts are recomputed by `experiments/check_gate.py` from per-call raw inputs/outputs
  and per-repair rows with an independent pure-Python oracle; summaries and hashes are
  verified and the gate fails closed on missing/malformed/tampered evidence.
- Fixtures are synthetic deterministic 1D/2D arrays over float64/float32/int32 with
  finite/NaN/Inf elements, covering valid, equal, inverted, NaN, non-finite and
  out-of-dtype-range bounds; no model weights, GPU, or network at runtime.
- Torch out-of-dtype-range calls raise RuntimeError/OverflowError as expected; these are
  recorded as expected raised outcomes, while NumPy versions silently cast/ignore bounds.
- `safe_clip` in 0.1.0 requires both finite ordered bounds and supports 1D/2D non-empty
  NumPy arrays and CPU torch tensors of real numeric dtypes; one-sided bounds and unsupported
  shapes/dtypes/devices refuse with `BoundsError`.
- Reports contain no host paths or timestamps; non-finite floats are encoded as the strings
  `NaN`, `Infinity`, `-Infinity` for strict deterministic JSON.
