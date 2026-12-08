"""Small, deterministic joint-space speed and position projection for v183."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import osqp
import scipy.sparse as sp


def read_joint_limits(path: Path) -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                out[row["joint_name"]] = (float(row["lower_rad"]), float(row["upper_rad"]),
                                          float(row["velocity_rad_s"]))
            except (KeyError, ValueError):
                continue
    return out


def _effective_limits(names: list[str], limits: dict[str, tuple[float, float, float]],
                      couplings: dict[str, tuple[str, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lower, upper, velocity = [], [], []
    active_couplings: dict[str, list[tuple[float, float, float, float]]] = {}
    for passive, (active, ratio) in couplings.items():
        if active in names and passive in limits:
            active_couplings.setdefault(active, []).append((*limits[passive], float(ratio)))
    for name in names:
        lo, hi, speed = limits[name]
        for plo, phi, pspeed, ratio in active_couplings.get(name, []):
            if ratio > 0:
                lo, hi = max(lo, plo / ratio), min(hi, phi / ratio)
            else:
                lo, hi = max(lo, phi / ratio), min(hi, plo / ratio)
            if pspeed > 0:
                speed = min(speed, pspeed / abs(ratio))
        if lo >= hi:
            raise ValueError(f"empty coupled position range for {name}: [{lo}, {hi}]")
        lower.append(lo)
        upper.append(hi)
        velocity.append(speed)
    return (np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64),
            np.asarray(velocity, dtype=np.float64))


def project_joint_tracks(body_joints: np.ndarray, active_fingers: np.ndarray,
                         body_names: list[str], active_names: list[str],
                         limits: dict[str, tuple[float, float, float]],
                         couplings: dict[str, tuple[str, float]], dt: float,
                         margin_rad_s: float = 0.05) -> tuple[np.ndarray, np.ndarray, dict]:
    """Least-squares project 50 Hz tracks into exact position/speed bounds.

    The optimization variables are all 31 H2 body joints and the 32 active
    Dex5 joints. Coupled passive-joint position and speed limits are folded
    into the corresponding active-joint bounds before the QP is solved.
    """
    body_joints = np.asarray(body_joints, dtype=np.float64)
    active_fingers = np.asarray(active_fingers, dtype=np.float64)
    if (body_joints.ndim != 2 or active_fingers.ndim != 2
            or len(body_joints) != len(active_fingers)):
        raise ValueError("body-joint and active-finger tracks must have the same frame count")
    if body_joints.shape[1] != len(body_names) or active_fingers.shape[1] != len(active_names):
        raise ValueError("joint-name count does not match track width")
    if (len(body_joints) < 2 or not np.isfinite(body_joints).all()
            or not np.isfinite(active_fingers).all()):
        raise ValueError("tracks must have at least two finite frames")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"invalid sample interval: {dt}")

    names = body_names + active_names
    target = np.concatenate((body_joints, active_fingers), axis=1)
    lower, upper, velocity = _effective_limits(names, limits, couplings)
    safety_velocity = np.maximum(velocity - float(margin_rad_s), 0.0)
    n, k = target.shape
    identity = sp.eye(n * k, format="csc")
    first_difference = sp.diags((-np.ones(n - 1), np.ones(n - 1)), (0, 1),
                                shape=(n - 1, n), format="csc")
    velocity_matrix = sp.kron(first_difference, sp.eye(k, format="csc"), format="csc")
    constraint = sp.vstack((identity, velocity_matrix), format="csc")
    speed_bound = np.tile(safety_velocity * float(dt), n - 1)
    lower_bound = np.concatenate((np.tile(lower, n), -speed_bound))
    upper_bound = np.concatenate((np.tile(upper, n), speed_bound))

    solver = osqp.OSQP()
    solver.setup(P=identity, q=-target.reshape(-1), A=constraint,
                 l=lower_bound, u=upper_bound, verbose=False,
                 eps_abs=2e-8, eps_rel=2e-8, max_iter=100000,
                 polishing=True, scaled_termination=True, check_termination=10)
    result = solver.solve()
    status = str(result.info.status).lower()
    if result.x is None or not status.startswith("solved"):
        raise RuntimeError(f"joint speed projection QP failed: {result.info.status}")
    projected = np.asarray(result.x, dtype=np.float64).reshape(n, k)
    position_over = np.maximum(np.maximum(lower - projected, projected - upper), 0.0)
    velocity_abs = np.abs(np.diff(projected, axis=0)) / float(dt)
    velocity_over = np.maximum(velocity_abs - velocity[None, :], 0.0)
    max_speed_margin_use = float(np.max(np.abs(np.diff(projected, axis=0)) / float(dt)
                                        - safety_velocity[None, :]))
    report = {
        "solver": "OSQP",
        "status": result.info.status,
        "iterations": int(result.info.iter),
        "objective": float(result.info.obj_val),
        "primal_residual": float(result.info.prim_res),
        "dual_residual": float(result.info.dual_res),
        "frame_count": int(n),
        "joint_count": int(k),
        "sample_interval_s": float(dt),
        "velocity_margin_rad_s": float(margin_rad_s),
        "max_abs_projection_rad": float(np.max(np.abs(projected - target), initial=0.0)),
        "mean_abs_projection_rad": float(np.mean(np.abs(projected - target))),
        "position_violation_count": int(np.sum(position_over > 1e-7)),
        "max_position_overrun_rad": float(np.max(position_over, initial=0.0)),
        "velocity_violation_count": int(np.sum(velocity_over > 1e-6)),
        "max_velocity_overrun_rad_s": float(np.max(velocity_over, initial=0.0)),
        "max_speed_margin_excess_rad_s": max(0.0, max_speed_margin_use),
    }
    return projected[:, :len(body_names)], projected[:, len(body_names):], report
