"""Small, deterministic utilities for v183 grasp-segment parameterization."""
from __future__ import annotations

import math
import os
from typing import Callable

import numpy as np

FPS = 50.0
GAP_SECONDS = 0.30
MIN_SEGMENT_SECONDS = 0.20
RAMP_SECONDS = 0.30
MAX_ALPHA_STEP_PER_FRAME = 0.0275
D_OPEN_M = float(os.environ.get("HAND_OPT_V183_D_OPEN_M", "0.09"))
D_CONTACT_M = float(os.environ.get("HAND_OPT_V183_D_CONTACT_M", "0.007"))
SQUEEZE_MARGIN_M = float(os.environ.get("HAND_OPT_V183_SQUEEZE_MARGIN_M", "0.002"))


def configure(d_open_m: float | None = None, d_contact_m: float | None = None,
              squeeze_margin_m: float | None = None) -> None:
    """Set worker-inherited pilot parameters before starting the clip queue."""
    global D_OPEN_M, D_CONTACT_M, SQUEEZE_MARGIN_M
    if d_open_m is not None:
        D_OPEN_M = float(d_open_m)
    if d_contact_m is not None:
        D_CONTACT_M = float(d_contact_m)
    if squeeze_margin_m is not None:
        SQUEEZE_MARGIN_M = float(squeeze_margin_m)


def contiguous_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    active = np.asarray(mask, dtype=bool)
    if not active.any():
        return []
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).astype(int),
                    np.flatnonzero(edges == -1).astype(int)))


def merge_gaps(mask: np.ndarray, max_gap_frames: int = 15) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Fill strictly shorter-than-300-ms gaps and return merged half-open ranges."""
    merged = np.asarray(mask, dtype=bool).copy()
    ranges = contiguous_segments(merged)
    for (_, previous_end), (next_start, _) in zip(ranges, ranges[1:]):
        gap = next_start - previous_end
        if gap < max_gap_frames:
            merged[previous_end:next_start] = True
    return merged, contiguous_segments(merged)


def smoothstep(x: np.ndarray | float) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def distance_amplitude(distance_m: np.ndarray, d_open_m: float | None = None,
                       d_contact_m: float | None = None) -> np.ndarray:
    d_open_m = D_OPEN_M if d_open_m is None else d_open_m
    d_contact_m = D_CONTACT_M if d_contact_m is None else d_contact_m
    if d_open_m <= d_contact_m:
        raise ValueError("d_open must be larger than d_contact")
    return smoothstep((d_open_m - np.asarray(distance_m, dtype=np.float64)) /
                      (d_open_m - d_contact_m))


def monotone_segment_alpha(distance_m: np.ndarray, start: int, end: int,
                           d_open_m: float | None = None,
                           d_contact_m: float | None = None,
                           ramp_frames: int = 15) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Make the required distance-driven approach/hold/release schedule.

    Segment indices are half-open and refer to the source palm flags after flicker
    merging. The distance cue shapes the approach/release; alpha changes are
    rate-limited, and the hold reaches 1 then remains there. A segment at frame
    zero is initialized closed because it has no scored prehistory.
    """
    d_open_m = D_OPEN_M if d_open_m is None else d_open_m
    d_contact_m = D_CONTACT_M if d_contact_m is None else d_contact_m
    n = len(distance_m)
    alpha = np.zeros(n, dtype=np.float64)
    approach = (max(0, start - ramp_frames), start)
    release = (end, min(n, end + ramp_frames))
    if approach[1] > approach[0]:
        lo, hi = approach
        u = np.linspace(0.0, 1.0, hi - lo, endpoint=False)
        time_ramp = smoothstep(u)
        distance_ramp = distance_amplitude(distance_m[lo:hi], d_open_m, d_contact_m)
        # The distance signal may jump below d_contact in one frame (for
        # example when a clip starts already touching).  Taking its maximum
        # with the time ramp bypasses the required smooth closing interval.
        # The time envelope is an upper bound; distance still controls when
        # the hand begins closing, and monotone accumulation supplies the
        # hold hysteresis.
        part = np.maximum.accumulate(np.minimum(time_ramp, distance_ramp))
        previous = 0.0 if lo == 0 else float(alpha[lo - 1])
        for frame, desired in zip(range(lo, hi), part):
            previous = min(float(desired), previous + MAX_ALPHA_STEP_PER_FRAME)
            alpha[frame] = previous
    # Continue a rate-limited closing ramp through the beginning of the
    # labeled hold when the distance cue reaches contact too late in the
    # available approach window.  A clip beginning in a grasp is initialized
    # closed at frame zero because there is no scored prehistory to ramp over.
    if start == 0:
        alpha[start:end] = 1.0
    else:
        previous = float(alpha[start - 1])
        for frame in range(start, end):
            previous = min(1.0, previous + MAX_ALPHA_STEP_PER_FRAME)
            alpha[frame] = previous
    if release[1] > release[0]:
        lo, hi = release
        u = (np.arange(hi - lo, dtype=np.float64) + 1.0) / max(1, hi - lo)
        time_ramp = 1.0 - smoothstep(u)
        distance_ramp = distance_amplitude(distance_m[lo:hi], d_open_m, d_contact_m)
        part = np.minimum.accumulate(np.minimum(time_ramp, distance_ramp))
        previous = float(alpha[lo - 1]) if lo > 0 else 1.0
        for frame, desired in zip(range(lo, hi), part):
            previous = max(min(previous, float(desired)),
                           previous - MAX_ALPHA_STEP_PER_FRAME)
            alpha[frame] = previous
    return alpha, approach, release


def classify_segment(start: int, end: int, object_pos: np.ndarray,
                     wrist_object_pos: np.ndarray, unsupported: np.ndarray,
                     fps: float = FPS) -> dict:
    """Classify using object motion tied to a quiet object-relative wrist or lack of support."""
    stop = max(start + 1, end)
    obj = np.asarray(object_pos[start:stop], dtype=np.float64)
    wrist = np.asarray(wrist_object_pos[start:stop], dtype=np.float64)
    if len(obj) > 1:
        displacement = np.linalg.norm(obj - obj[0], axis=1)
        object_excursion = float(np.max(displacement))
        vertical_excursion = float(np.max(obj[:, 2]) - np.min(obj[:, 2]))
    else:
        object_excursion = vertical_excursion = 0.0
    if len(wrist) > 1:
        wrist_shift = np.linalg.norm(wrist - wrist[0], axis=1)
        wrist_motion_p95 = float(np.quantile(wrist_shift, 0.95))
    else:
        wrist_motion_p95 = 0.0
    unsupported_fraction = (float(np.mean(unsupported[start:stop]))
                            if len(unsupported) >= stop else 0.0)
    follows = ((object_excursion > 0.03 or vertical_excursion > 0.02)
               and wrist_motion_p95 < 0.025)
    no_support = unsupported_fraction >= 0.20
    kind = "GRASP" if follows or no_support else "TOUCH"
    return {
        "type": kind,
        "start_frame": int(start),
        "end_frame_exclusive": int(end),
        "duration_s": float((end - start) / fps),
        "object_excursion_m": object_excursion,
        "object_vertical_excursion_m": vertical_excursion,
        "wrist_object_motion_p95_m": wrist_motion_p95,
        "unsupported_fraction": unsupported_fraction,
        "object_moves_with_hand": bool(follows),
        "object_unsupported": bool(no_support),
    }


def per_finger_close_cap(eval_min_sdf: Callable[[float], float],
                         margin_m: float | None = None,
                         iterations: int = 10) -> tuple[float, dict]:
    """Find the last safe alpha before first object-surface contact plus margin."""
    margin_m = SQUEEZE_MARGIN_M if margin_m is None else float(margin_m)
    open_sd = float(eval_min_sdf(0.0))
    closed_sd = float(eval_min_sdf(1.0))
    target = -float(margin_m)
    if not np.isfinite(open_sd) or not np.isfinite(closed_sd):
        return 0.0, {"status": "nonfinite_sdf", "open_sdf_m": open_sd,
                     "closed_sdf_m": closed_sd, "target_sdf_m": target}
    if open_sd <= target:
        return 0.0, {"status": "already_penetrating_open", "open_sdf_m": open_sd,
                     "closed_sdf_m": closed_sd, "target_sdf_m": target}
    if closed_sd >= target:
        return 1.0, {"status": "no_margin_binding", "open_sdf_m": open_sd,
                     "closed_sdf_m": closed_sd, "target_sdf_m": target}
    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        value = float(eval_min_sdf(mid))
        if not np.isfinite(value):
            hi = mid
        elif value >= target:
            lo = mid
        else:
            hi = mid
    return lo, {"status": "surface_limited", "open_sdf_m": open_sd,
                "closed_sdf_m": closed_sd, "target_sdf_m": target,
                "final_sdf_m": float(eval_min_sdf(lo))}


def finger_reversals(closure: np.ndarray, threshold: float = 0.002) -> int:
    velocity = np.diff(np.asarray(closure, dtype=np.float64))
    velocity = velocity[np.abs(velocity) > threshold]
    return int(np.sum(np.sign(velocity[1:]) != np.sign(velocity[:-1]))) if len(velocity) > 1 else 0


def closure_total_variation(closure: np.ndarray) -> float:
    return float(np.abs(np.diff(np.asarray(closure, dtype=np.float64))).sum())

