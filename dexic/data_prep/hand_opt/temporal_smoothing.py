"""v185-derived SG51 offset smoothing used by the merged hand-opt v8 layer.

The filter definition is copied from scripts/run_temporal_consistency_v185.py
(_savgol_candidate; source was read-only).  v8 applies it once to arm offsets
relative to the v171 lifted source and once to scalar hand-template transitions.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


WINDOW_FRAMES = 31
POLYORDER = 3
SOURCE = "scripts/run_temporal_consistency_v185.py::_savgol_candidate"


def sg_offset(source: np.ndarray, target: np.ndarray, window: int = WINDOW_FRAMES):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim < 1:
        raise ValueError("source and target must have matching time-major shapes")
    n = len(source)
    if n < 5:
        win = max(1, n)
        return target.copy(), {"method": "identity-short-track", "window_frames": win}
    win = min(int(window), n if n % 2 else n - 1)
    win = max(5, win)
    if win % 2 == 0:
        win -= 1
    order = min(POLYORDER, win - 2)
    offsets = target - source
    filtered = savgol_filter(offsets, win, order, axis=0, mode="interp")
    return source + filtered, {
        "method": "zero-phase Savitzky-Golay offset filter",
        "window_frames": int(win), "polyorder": int(order),
        "source": SOURCE,
    }


def smooth_unit_interval(track: np.ndarray, window: int = WINDOW_FRAMES):
    """SG smooth alpha, clip to [0,1], and preserve each monotone segment ramp."""
    x = np.asarray(track, dtype=np.float64)
    smoothed, params = sg_offset(np.zeros_like(x), x, window)
    return np.clip(smoothed, 0.0, 1.0), params

