"""Command line interface for ClipBounds: ``clipbounds scan|clip``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .bounds import BoundsError, canonical_dtype
from .clip import decode_value, encode_value, safe_clip, scan_clip


def _read_json_input(path: str | None) -> Any:
    if path is None or path == "-":
        text = sys.stdin.read()
    else:
        text = Path(path).read_text(encoding="utf-8")
    return json.loads(text)


def _extract_payload(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("JSON input must be an object with 'values' and bounds")
    if "values" not in data:
        raise ValueError("JSON object must contain a 'values' field")
    bounds = data.get("bounds")
    if isinstance(bounds, dict):
        min_value = bounds.get("min")
        max_value = bounds.get("max")
    else:
        min_value = data.get("min")
        max_value = data.get("max")
    return {
        "values": decode_value(data["values"]),
        "min": decode_value(min_value),
        "max": decode_value(max_value),
        "dtype": data.get("dtype"),
        "library": data.get("library", "numpy"),
    }


def _emit(payload: dict[str, Any], exit_code: int) -> int:
    print(json.dumps(payload, indent=2, sort_keys=True))
    return exit_code


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clipbounds",
        description=(
            "Audit NumPy/PyTorch clip/clamp bounds and perform bounds-validated clipping."
        ),
    )
    parser.add_argument("--version", action="version", version=f"clipbounds {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="audit bounds and real NumPy/PyTorch clipping paths")
    scan.add_argument("input", nargs="?", default="-", help="JSON input path or '-' for stdin")
    scan.add_argument("--library", choices=("numpy", "torch"), default=None)
    scan.add_argument("--dtype", default=None, help="canonical dtype, default float64")

    clip = sub.add_parser("clip", help="bounds-validated safe_clip over JSON values/bounds")
    clip.add_argument("input", nargs="?", default="-", help="JSON input path or '-' for stdin")
    clip.add_argument("--library", choices=("numpy", "torch"), default=None)
    clip.add_argument("--dtype", default=None, help="canonical dtype, default float64")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        data = _read_json_input(args.input)
        payload = _extract_payload(data)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return _emit({"status": "error", "error": f"input error: {exc}"}, 2)

    library = args.library or payload["library"] or "numpy"
    dtype = args.dtype or payload["dtype"]
    if args.command == "scan":
        try:
            report = scan_clip(
                payload["values"],
                payload["min"],
                payload["max"],
                library=library,
                dtype=dtype,
            )
        except BoundsError as exc:
            return _emit(
                {
                    "status": "refused",
                    "error_type": "BoundsError",
                    "error_code": exc.code,
                    "reason": exc.message,
                    "library": library,
                },
                2,
            )
        except (TypeError, ValueError, RuntimeError) as exc:
            return _emit(
                {
                    "status": "error",
                    "error": f"scan error: {type(exc).__name__}: {exc}",
                },
                2,
            )
        return _emit(report, 0)

    try:
        values = payload["values"]
        dtype_name = canonical_dtype(dtype) if dtype is not None else "float64"
        if dtype_name is None:
            dtype_name = "float64"
        if library == "numpy":
            import numpy as np

            from .bounds import numpy_dtype_for

            if not isinstance(values, (list, tuple)):
                raise ValueError("'values' must be a nested JSON array")
            arr = np.asarray(values, dtype=numpy_dtype_for(dtype_name))
        else:
            import torch

            from .bounds import torch_dtype_for

            if not isinstance(values, (list, tuple)):
                raise ValueError("'values' must be a nested JSON array")
            arr = torch.tensor(values, dtype=torch_dtype_for(dtype_name))
        clipped = safe_clip(arr, payload["min"], payload["max"])
        plain = clipped.detach().cpu().tolist() if library == "torch" else clipped
        result = {
            "status": "ok",
            "library": library,
            "shape": [int(d) for d in clipped.shape],
            "dtype": canonical_dtype(clipped.dtype),
            "values": encode_value(plain),
            "bounds_valid": True,
        }
        return _emit(result, 0)
    except BoundsError as exc:
        return _emit(
            {
                "status": "refused",
                "error_type": "BoundsError",
                "error_code": exc.code,
                "reason": exc.message,
                "library": library,
                "bounds": {
                    "min": encode_value(payload["min"]),
                    "max": encode_value(payload["max"]),
                },
            },
            2,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        return _emit(
            {
                "status": "error",
                "error": f"clip error: {type(exc).__name__}: {exc}",
                "library": library,
            },
            2,
        )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
