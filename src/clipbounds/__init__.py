"""ClipBounds: detect inverted/NaN clip bounds and provide safe_clip."""

from .bounds import BoundsError, analyze_bounds, detect_bounds
from .clip import reference_clip, safe_clip, scan_clip

__version__ = "0.1.0"

__all__ = [
    "BoundsError",
    "__version__",
    "analyze_bounds",
    "detect_bounds",
    "reference_clip",
    "safe_clip",
    "scan_clip",
]
