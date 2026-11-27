"""Scale helpers. RECONSTRUCTED on 2026-11-27 (see tiling.py): only `hist_mode`, the function the
inference code needs (autoscale). The audit-time trace-width measurement functions of the original
module are lost; `pcbdet.infer.autoscale.line_widths` does the same measurement."""
from __future__ import annotations

import numpy as np


def hist_mode(v: np.ndarray, bin_w: float = 1.0) -> float:
    """Centre of the most populated histogram bin of width bin_w (the dominant value of v)."""
    v = np.asarray(v, float).ravel()
    if len(v) == 0:
        return float("nan")
    edges = np.arange(v.min(), v.max() + 2 * bin_w, bin_w)
    h, e = np.histogram(v, bins=edges)
    i = int(h.argmax())
    return float((e[i] + e[i + 1]) / 2)
