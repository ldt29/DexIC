from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from dexic.data_prep.hand_geom.common import (
    DATA, ROOT, SIDES, contact_mask, interpolate, sample_nearest,
)
from dexic.data_prep.hand_geom.geometry import ObjectGeometry, RobotKinematics, capsule_distances, object_frame
from dexic.data_prep.hand_geom.metrics import measure_geometry, motion_summary, summarize_geometry

_CSV_JOINT_LIMITS = None


def _csv_joint_limits() -> dict[str, tuple[float, float]]:
    global _CSV_JOINT_LIMITS
    if _CSV_JOINT_LIMITS is None:
        path = DATA / "assets/robot/h2_dex5/joint_limits.csv"
        limits = {}
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    limits[str(row["joint_name"])] = (float(row["lower_rad"]),
                                                       float(row["upper_rad"]))
                except (KeyError, TypeError, ValueError):
                    continue
        _CSV_JOINT_LIMITS = limits
    return _CSV_JOINT_LIMITS


def _clip_serialized_joint_bounds(values: np.ndarray, names: list[str], dtype) -> np.ndarray:
    """Clip stored arrays inward to the immutable v189 joint-limits CSV."""
    out = np.asarray(values, dtype=dtype).copy()
    limits = _csv_joint_limits()
    for column, name in enumerate(names):
        if name not in limits:
            continue
        lower, upper = limits[name]
        lo = _representable_bound(lower, "lower", dtype)
        hi = _representable_bound(upper, "upper", dtype)
        out[:, column] = np.clip(out[:, column], lo, hi)
    return out


@dataclass(frozen=True)
class RepairSettings:
    # First pilot setting; all tunable terms are logged with each run.
    iterations: int = 100
    learning_rate: float = 0.012
    final_repair_iterations: int = 180
    final_projection_tolerance_m: float = 0.00025
    final_projection_jerk_scale: float = 1.0
    final_projection_learning_rate_scale: float = 0.25
    margin_m: float = 0.0015
    floor_margin_m: float = 0.002
    contact_limit_m: float = 0.005
    object_weight: float = 3000.0
    floor_weight: float = 3000.0
    contact_keep_weight: float = 100.0
    self_collision_weight: float = 300.0
    fidelity_weight: float = 1.0
    acceleration_weight: float = 40.0
    jerk_weight: float = 80.0
    checkpoint_interval: int = 20
    wrist_delta_bound_rad: float = 0.10
    other_arm_delta_bound_rad: float = 0.05
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    # Grasp shaping is opt-in so the original setting D remains bit-for-bit
    # unchanged when this multiplier is zero.
    grasp_weight: float = 0.0
    grasp_closure_scale: float = 1.4
    grasp_opposition_scale: float = 1.0
    grasp_group_opposition_scale: float = 0.0
    grasp_thumb_wrap_scale: float = 1.0
    grasp_closure_ratio: float = 0.82
    grasp_target_gap_m: float = 0.0025
    grasp_softmin_tau_m: float = 0.0025
    grasp_barrier_margin_m: float = 0.0015
    grasp_activation_enter_m: float = 0.10
    grasp_activation_exit_m: float = 0.15
    grasp_activation_hold_frames: int = 15
    grasp_ramp_duration_s: float = 0.13

    def to_dict(self) -> dict:
        return asdict(self)


def load_v9_smoother():
    """Load the immutable v189 builder and initialize its exact SG31 path."""
    path = ROOT / "scripts/build_hand_opt_v9_v189.py"
    spec = importlib.util.spec_from_file_location("build_hand_opt_v9_v189_readonly", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import frozen v189 smoothing path: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._LIMITS = module.read_limits(module.LIMITS_CSV)
    action = json.loads(module.ACTION_CONTRACT.read_text())
    module._COUPLINGS = [
        {"passive": str(c["passive"]), "active": str(c["active"]), "ratio": float(c["ratio"])}
        for c in action.get("couplings", [])
    ]
    return module


def initialize_v10_smoothing(smoother, layer: dict, source: dict):
    """Call the v189 builder's smooth_layer unchanged on the v10 layer."""
    result, metrics = smoother.smooth_layer(layer, source)
    if set(result) != set(layer):
        raise ValueError("SG31 v189 path changed v10 key set")
    if not np.array_equal(result["dex5_active_joint_names"], layer["dex5_active_joint_names"]):
        raise ValueError("SG31 v189 path changed active-joint column names")
    return result, metrics


def make_interpolator(n30: int, n50: int):
    u = np.arange(n50, dtype=np.float64) * (30.0 / 50.0)
    i0 = np.minimum(np.floor(u).astype(np.int64), n30 - 1)
    i1 = np.minimum(i0 + 1, n30 - 1)
    w1 = np.where(i0 == i1, 0.0, u - i0)

    def forward(x):
        return x[i0] * (1.0 - w1[:, None]) + x[i1] * w1[:, None]

    def transpose(g):
        out = np.zeros((n30, g.shape[1]), dtype=np.float64)
        np.add.at(out, i0, g * (1.0 - w1[:, None]))
        np.add.at(out, i1, g * w1[:, None])
        return out

    return forward, transpose


def _adjoint_difference(g: np.ndarray, order: int, n: int) -> np.ndarray:
    out = np.asarray(g, dtype=np.float64)
    for _ in range(order):
        current = np.zeros((out.shape[0] + 1, out.shape[1]), dtype=np.float64)
        current[0] = -out[0]
        current[1:-1] = out[:-1] - out[1:]
        current[-1] = out[-1]
        out = current
    if out.shape[0] != n:
        raise ValueError("difference adjoint length mismatch")
    return out


def _add_capsule_gradient(gradient: np.ndarray, pairs: np.ndarray, normal: np.ndarray,
                          s: np.ndarray, t: np.ndarray, dloss_dd: np.ndarray) -> None:
    # Each row's normal points from segment CD to AB.
    da = dloss_dd[..., None] * normal * (1.0 - s[..., None])
    db = dloss_dd[..., None] * normal * s[..., None]
    dc = -dloss_dd[..., None] * normal * (1.0 - t[..., None])
    dd = -dloss_dd[..., None] * normal * t[..., None]
    frames = np.arange(len(gradient))
    np.add.at(gradient, (frames[:, None], pairs[None, :, 0]), da)
    np.add.at(gradient, (frames[:, None], pairs[None, :, 1]), db)
    np.add.at(gradient, (frames[:, None], pairs[None, :, 2]), dc)
    np.add.at(gradient, (frames[:, None], pairs[None, :, 3]), dd)


def _representable_bound(value: float, side: str, dtype=np.float32) -> float:
    """Round a limit inward so serialized joint values cannot cross it."""
    scalar = np.asarray(value, dtype=dtype).item()
    if side == "lower" and scalar < value:
        scalar = np.nextafter(np.asarray(scalar, dtype=dtype), np.asarray(np.inf, dtype=dtype)).item()
    elif side == "upper" and scalar > value:
        scalar = np.nextafter(np.asarray(scalar, dtype=dtype), np.asarray(-np.inf, dtype=dtype)).item()
    return float(scalar)


class RepairProblem:
    """Two-rate projected Adam objective with MuJoCo analytic VJPs."""
    def __init__(self, robot: RobotKinematics, obj: ObjectGeometry, source: dict,
                 smoothed: dict, v10: dict, settings: RepairSettings):
        self.robot, self.obj, self.source = robot, obj, source
        self.smoothed, self.v10, self.settings = smoothed, v10, settings
        self.x0_30 = robot.source_variables(smoothed, 30, optimized=True)
        self.base_50 = robot.source_variables(smoothed, 50, optimized=True)
        self.n30, self.n50, self.dim = len(self.x0_30), len(self.base_50), robot.dim
        self.position_lower = np.asarray([_representable_bound(x, "lower") for x in robot.lower])
        self.position_upper = np.asarray([_representable_bound(x, "upper") for x in robot.upper])
        if np.any(self.position_lower > self.position_upper):
            raise ValueError("no float32-representable position exists inside a joint's limits")
        self.forward, self.transpose = make_interpolator(self.n30, self.n50)
        self.selected = np.flatnonzero(robot.hand_variables | robot.arm_variables)
        self.selected_names = [robot.variable_names[i] for i in self.selected]
        self.lower, self.upper = self._repair_bounds()
        self.object_ids = np.flatnonzero(robot.points.category == 2)
        self.hand_floor_ids = np.flatnonzero((robot.points.category == 2) & (robot.points.side >= 0))
        self.input_x = {
            30: robot.source_variables(v10, 30, optimized=True),
            50: robot.source_variables(v10, 50, optimized=True),
        }
        self.label_masks = {hz: contact_mask(source, hz) for hz in (30, 50)}
        point_side = robot.points.side[self.object_ids]
        point_digit = robot.points.digit[self.object_ids]
        self.object_side_columns = {
            side: np.flatnonzero(point_side == side_i)
            for side_i, side in enumerate(SIDES)
        }
        self.object_group_columns = {
            (side_i, digit): np.flatnonzero((point_side == side_i) & (point_digit == digit))
            for side_i in range(2) for digit in range(5)
        }
        self.keep_masks = {}
        self.self_baseline = {}
        for hz in (30, 50):
            p, _, _ = robot.fk(self.input_x[hz], v10, hz, optimized=True)
            po, _ = object_frame(p, v10, hz)
            sd, _, _ = obj.exact(po[:, self.object_ids])
            keep = np.zeros_like(sd, dtype=bool)
            for side_i, side in enumerate(SIDES):
                columns = self.object_side_columns[side]
                keep[:, columns] = (
                    self.label_masks[hz][:, side_i, None]
                    & (sd[:, columns] >= 0.0)
                    & (sd[:, columns] <= settings.contact_limit_m)
                )
            self.keep_masks[hz] = keep
            distances, _, _, _ = capsule_distances(p, robot.self_pairs, robot.self_radii)
            self.self_baseline[hz] = np.minimum(distances, 0.0)
        self._initialize_grasp_shaping()

    @staticmethod
    def _ramped_intervals(mask: np.ndarray, ramp_frames: int) -> np.ndarray:
        """Apply a bounded smoothstep envelope inside each active interval."""
        mask = np.asarray(mask, dtype=bool)
        weights = np.zeros(mask.shape, dtype=np.float64)
        if not mask.any():
            return weights
        padded = np.r_[False, mask, False].astype(np.int8)
        starts = np.flatnonzero(np.diff(padded) == 1)
        ends = np.flatnonzero(np.diff(padded) == -1)
        ramp_frames = max(int(ramp_frames), 1)
        for start, end in zip(starts, ends):
            length = end - start
            # Include a zero-weight boundary sample on both sides.  Four
            # frame intervals at 30 Hz reach full activation in about 130 ms.
            phase = np.minimum(np.arange(length) / ramp_frames,
                               np.arange(length - 1, -1, -1) / ramp_frames)
            phase = np.clip(phase, 0.0, 1.0)
            weights[start:end] = phase * phase * (3.0 - 2.0 * phase)
        return weights

    def _initialize_grasp_shaping(self):
        """Build v191-style pair intent and ramped shaping masks."""
        n30 = self.n30
        labels = contact_mask(self.source, 30)
        tips = self.robot.tips.reshape(2, 5)
        # Match v191 activation: inspect its optimized v10 proposal, even when
        # the grasp repair itself is initialized from the repaired E layer.
        p, _, _ = self.robot.fk(self.input_x[30], self.v10, 30, optimized=True)
        po, _ = object_frame(p, self.v10, 30)
        tip_sdf, _, _ = self.obj.exact(po[:, tips.reshape(-1)])
        tip_distance = np.abs(tip_sdf.reshape(n30, 2, 5))

        active = np.zeros((2, 4), dtype=bool)
        hold = np.zeros((2, 4), dtype=np.int64)
        active_pairs = np.zeros((n30, 2, 4), dtype=bool)
        for frame in range(n30):
            for side in range(2):
                for finger in range(4):
                    trigger = bool(labels[frame, side] or (
                        tip_distance[frame, side, 0] <= self.settings.grasp_activation_enter_m
                        and tip_distance[frame, side, finger + 1] <= self.settings.grasp_activation_enter_m))
                    if trigger:
                        active[side, finger] = True
                        hold[side, finger] = self.settings.grasp_activation_hold_frames
                    else:
                        hold[side, finger] = max(0, int(hold[side, finger]) - 1)
                        if hold[side, finger] == 0 and (
                            tip_distance[frame, side, 0] > self.settings.grasp_activation_exit_m
                            or tip_distance[frame, side, finger + 1] > self.settings.grasp_activation_exit_m
                        ):
                            active[side, finger] = False
                    active_pairs[frame, side, finger] = active[side, finger]

        ramp30 = max(1, int(np.ceil(self.settings.grasp_ramp_duration_s * 30.0)))
        ramp50 = max(1, int(np.ceil(self.settings.grasp_ramp_duration_s * 50.0)))
        pair_weights30 = np.zeros_like(active_pairs, dtype=np.float64)
        for side in range(2):
            for finger in range(4):
                pair_weights30[:, side, finger] = self._ramped_intervals(
                    active_pairs[:, side, finger], ramp30)
        # Resample the hysteresis result as a held intent mask, then evaluate
        # the same smoothstep directly at 50 Hz. Linear interpolation of the
        # already-ramped 30 Hz weights created slope knots in the final track.
        active_pairs50 = sample_nearest(active_pairs, self.n50)
        pair_weights50 = np.zeros_like(active_pairs50, dtype=np.float64)
        for side in range(2):
            for finger in range(4):
                pair_weights50[:, side, finger] = self._ramped_intervals(
                    active_pairs50[:, side, finger], ramp50)
        hand_weights30 = np.max(pair_weights30, axis=2)
        hand_weights50 = np.max(pair_weights50, axis=2)
        digit_weights30 = np.zeros((n30, 2, 5), dtype=np.float64)
        digit_weights30[:, :, 0] = hand_weights30
        for finger in range(4):
            digit_weights30[:, :, finger + 1] = pair_weights30[:, :, finger]
        digit_weights50 = np.zeros((self.n50, 2, 5), dtype=np.float64)
        digit_weights50[:, :, 0] = hand_weights50
        for finger in range(4):
            digit_weights50[:, :, finger + 1] = pair_weights50[:, :, finger]

        # Object sample columns for each middle/distal/tip phalanx.
        self.phalanx_columns: dict[tuple[int, int, int], np.ndarray] = {}
        point_side = self.robot.points.side[self.object_ids]
        point_digit = self.robot.points.digit[self.object_ids]
        point_segment = self.robot.points.segment[self.object_ids]
        for side in range(2):
            for digit in range(5):
                for segment in (2, 3, 4):
                    self.phalanx_columns[(side, digit, segment)] = np.flatnonzero(
                        (point_side == side) & (point_digit == digit) & (point_segment == segment))

        selected_local = {int(global_i): local_i for local_i, global_i in enumerate(self.selected)}
        self.closure_variables: list[tuple[int, int, int, float, float]] = []
        for global_i, name in enumerate(self.robot.variable_names):
            if not name.startswith("dex5_") or not ("Pitch_" in name or "Roll_12" in name):
                continue
            side = 0 if name.startswith("dex5_left_") else 1
            if "Roll_12" in name:
                digit = 0
            else:
                import re
                match = re.search(r"_(\d)\d[LR]$", name)
                if match is None:
                    continue
                digit = int(match.group(1)) - 1
            if not 0 <= digit < 5 or global_i not in selected_local:
                continue
            lower, upper = self.robot.lower[global_i], self.robot.upper[global_i]
            target = lower + self.settings.grasp_closure_ratio * (upper - lower)
            scale = max(upper - lower, 0.2)
            self.closure_variables.append((selected_local[global_i], side, digit, target, scale))

        self.grasp_active_pairs30 = active_pairs
        self.grasp_pair_weights = {30: pair_weights30, 50: pair_weights50}
        self.grasp_hand_weights = {30: hand_weights30, 50: hand_weights50}
        self.grasp_digit_weights = {30: digit_weights30, 50: digit_weights50}

    def _repair_bounds(self):
        lo = self.position_lower[self.selected].copy()
        hi = self.position_upper[self.selected].copy()
        for local_i, name in enumerate(self.selected_names):
            if name.startswith("dex5_"):
                continue
            bound = (self.settings.wrist_delta_bound_rad if "wrist" in name
                     else self.settings.other_arm_delta_bound_rad)
            global_i = self.selected[local_i]
            lo[local_i] = max(lo[local_i], self.x0_30[0, global_i] - bound)
            hi[local_i] = min(hi[local_i], self.x0_30[0, global_i] + bound)
        # Per-frame bounds are relative to the smoothed pose, not frame zero.
        self.delta_lower = self.position_lower[self.selected][None, :] - self.x0_30[:, self.selected]
        self.delta_upper = self.position_upper[self.selected][None, :] - self.x0_30[:, self.selected]
        for local_i, name in enumerate(self.selected_names):
            if name.startswith("dex5_"):
                continue
            bound = (self.settings.wrist_delta_bound_rad if "wrist" in name
                     else self.settings.other_arm_delta_bound_rad)
            self.delta_lower[:, local_i] = np.maximum(self.delta_lower[:, local_i], -bound)
            self.delta_upper[:, local_i] = np.minimum(self.delta_upper[:, local_i], bound)
        return lo, hi

    def project(self, delta: np.ndarray) -> np.ndarray:
        return np.clip(delta, self.delta_lower, self.delta_upper)

    def project_with_50hz_offset(self, delta30: np.ndarray, delta50_offset: np.ndarray,
                                 reference_delta30: np.ndarray) -> np.ndarray:
        """Keep a smooth 30 Hz update feasible with the fixed SG31 50 Hz residual."""
        candidate = self.project(np.asarray(delta30, dtype=np.float64))
        reference = self.project(np.asarray(reference_delta30, dtype=np.float64))
        ref50 = self.forward(self._full_delta(reference, 30)) + delta50_offset
        cand50 = self.forward(self._full_delta(candidate, 30)) + delta50_offset
        ref_selected = ref50[:, self.selected]
        diff = cand50[:, self.selected] - ref_selected
        lo = self.position_lower[self.selected][None, :] - self.base_50[:, self.selected]
        hi = self.position_upper[self.selected][None, :] - self.base_50[:, self.selected]
        lo = np.broadcast_to(lo, diff.shape).copy()
        hi = np.broadcast_to(hi, diff.shape).copy()
        for local_i, name in enumerate(self.selected_names):
            if name.startswith("dex5_"):
                continue
            bound = (self.settings.wrist_delta_bound_rad if "wrist" in name
                     else self.settings.other_arm_delta_bound_rad)
            lo[:, local_i] = np.maximum(lo[:, local_i], -bound)
            hi[:, local_i] = np.minimum(hi[:, local_i], bound)
        alpha = np.ones(len(self.selected), dtype=np.float64)
        positive = diff > 1e-12
        negative = diff < -1e-12
        for local_i in range(len(self.selected)):
            if np.any(positive[:, local_i]):
                alpha[local_i] = min(alpha[local_i], float(np.min(
                    (hi[:, local_i] - ref_selected[:, local_i])[positive[:, local_i]] /
                    diff[:, local_i][positive[:, local_i]])))
            if np.any(negative[:, local_i]):
                alpha[local_i] = min(alpha[local_i], float(np.min(
                    (lo[:, local_i] - ref_selected[:, local_i])[negative[:, local_i]] /
                    diff[:, local_i][negative[:, local_i]])))
        alpha = np.clip(alpha, 0.0, 1.0)
        return self.project(reference + alpha[None, :] * (candidate - reference))

    def project_50(self, delta50: np.ndarray) -> np.ndarray:
        lo = self.position_lower[self.selected][None, :] - self.base_50[:, self.selected]
        hi = self.position_upper[self.selected][None, :] - self.base_50[:, self.selected]
        lo = np.broadcast_to(lo, delta50.shape).copy()
        hi = np.broadcast_to(hi, delta50.shape).copy()
        for local_i, name in enumerate(self.selected_names):
            if name.startswith("dex5_"):
                continue
            bound = (self.settings.wrist_delta_bound_rad if "wrist" in name
                     else self.settings.other_arm_delta_bound_rad)
            lo[:, local_i] = np.maximum(lo[:, local_i], -bound)
            hi[:, local_i] = np.minimum(hi[:, local_i], bound)
        return np.clip(delta50, lo, hi)

    def _clearance_grad_50(self, delta50: np.ndarray):
        """Metric-aligned labelled-hand and floor clearance objective at 50 Hz."""
        s = self.settings
        x = self.base_50.copy()
        x[:, self.selected] += delta50
        p, axis, anchor = self.robot.fk(x, self.smoothed, 50, optimized=True)
        po, rot = object_frame(p, self.smoothed, 50)
        point_grad = np.zeros_like(p, dtype=np.float64)
        sd, sd_grad, _ = self.obj.cleanup_sample(po[:, self.object_ids], self.keep_masks[50])
        local_grad = np.zeros_like(sd_grad, dtype=np.float64)
        loss = {k: 0.0 for k in ("object", "floor", "acceleration", "jerk", "fidelity")}
        object_residual = 0.0
        labels = self.label_masks[50]
        for side_i, side in enumerate(SIDES):
            columns = self.object_side_columns[side]
            active = labels[:, side_i]
            if not active.any():
                continue
            denom = int(active.sum())
            side_sd = sd[:, columns]
            frame = np.arange(len(side_sd))
            argmin = np.argmin(side_sd, axis=1)
            minimum = side_sd[frame, argmin]
            hinge = np.where(active, np.maximum(s.margin_m - minimum, 0.0), 0.0)
            loss["object"] += s.object_weight * float(np.sum(hinge * hinge) / denom)
            object_residual = max(object_residual, float(np.max(hinge, initial=0.0)))
            dloss = -2.0 * s.object_weight / denom * hinge
            local_grad[frame, columns[argmin]] += dloss[:, None] * sd_grad[
                frame, columns[argmin]]
        point_grad[:, self.object_ids] += np.einsum("tij,tnj->tni", rot, local_grad)

        z = p[:, self.hand_floor_ids, 2]
        floor_hinge = np.maximum(s.floor_margin_m - z, 0.0)
        floor_denom = max(floor_hinge.size, 1)
        loss["floor"] = s.floor_weight * float(np.mean(floor_hinge * floor_hinge))
        point_grad[:, self.hand_floor_ids, 2] += -2.0 * s.floor_weight / floor_denom * floor_hinge
        floor_residual = float(np.max(floor_hinge, initial=0.0))

        grad = self.robot.vjp(p, axis, anchor, point_grad)[:, self.selected]
        loss["fidelity"] = s.fidelity_weight * float(np.mean(delta50 * delta50))
        grad += 2.0 * s.fidelity_weight / max(delta50.size, 1) * delta50
        for order, weight, name in ((2, s.acceleration_weight, "acceleration"),
                                    (3, s.jerk_weight, "jerk")):
            d = np.diff(delta50, n=order, axis=0)
            loss[name] = weight * float(np.mean(d * d)) if d.size else 0.0
            if d.size:
                gd = 2.0 * weight / d.size * d
                grad += _adjoint_difference(gd, order, len(delta50))
        loss["object_residual_m"] = object_residual
        loss["floor_residual_m"] = floor_residual
        return loss, grad

    def optimize_clearance_50(self, initial_delta50: np.ndarray, iterations: int,
                              learning_rate: float, tolerance_m: float, callback=None):
        """Run a final jerk-regularized clearance projection without re-smoothing."""
        delta = self.project_50(np.asarray(initial_delta50, dtype=np.float64).copy())
        m, v = np.zeros_like(delta), np.zeros_like(delta)
        b1, b2 = self.settings.adam_beta1, self.settings.adam_beta2
        check_every = max(1, self.settings.checkpoint_interval)
        losses = {}
        completed = 0
        for it in range(1, iterations + 1):
            _, grad = self._clearance_grad_50(delta)
            m = b1 * m + (1.0 - b1) * grad
            v = b2 * v + (1.0 - b2) * grad * grad
            mh = m / (1.0 - b1 ** it)
            vh = v / (1.0 - b2 ** it)
            delta = self.project_50(delta - learning_rate * mh /
                                    (np.sqrt(vh) + self.settings.adam_epsilon))
            completed = it
            if it % check_every == 0 or it == iterations:
                losses, _ = self._clearance_grad_50(delta)
                if callback is not None:
                    callback(it, delta.copy(), losses)
                if max(losses["object_residual_m"], losses["floor_residual_m"]) <= tolerance_m:
                    break
        losses, _ = self._clearance_grad_50(delta)
        max_residual = max(losses["object_residual_m"], losses["floor_residual_m"])
        residual = {"object_residual_m": float(losses["object_residual_m"]),
                    "floor_residual_m": float(losses["floor_residual_m"]),
                    "max_residual_m": float(max_residual),
                    "tolerance_m": float(tolerance_m), "iterations": completed,
                    "converged": bool(max_residual <= tolerance_m)}
        return delta, losses, residual

    def bound_saturation(self, delta30: np.ndarray, delta50: np.ndarray) -> dict:
        joints = {}
        for local_i, name in enumerate(self.selected_names):
            if name.startswith("dex5_"):
                continue
            bound = (self.settings.wrist_delta_bound_rad if "wrist" in name
                     else self.settings.other_arm_delta_bound_rad)
            values = np.r_[np.abs(delta30[:, local_i]), np.abs(delta50[:, local_i])]
            saturated = values >= bound - 1e-4
            joints[name] = {"bound_rad": float(bound),
                            "saturated_frames": int(saturated.sum()),
                            "frame_slots": int(len(saturated)),
                            "fraction": float(saturated.mean()) if len(saturated) else 0.0,
                            "max_abs_delta_rad": float(np.max(values, initial=0.0))}
        count = sum(v["saturated_frames"] for v in joints.values())
        slots = sum(v["frame_slots"] for v in joints.values())
        return {"joints": joints, "saturated_frames": count, "frame_slots": slots,
                "fraction": count / max(slots, 1)}

    def rate_state(self, delta30: np.ndarray, hz: int, delta50_offset: np.ndarray | None = None):
        if hz == 30:
            return self.x0_30.copy() + self._full_delta(delta30, 30)
        delta50 = self.forward(self._full_delta(delta30, 30))
        if delta50_offset is not None:
            delta50 = delta50 + delta50_offset
        return self.base_50.copy() + delta50

    def _full_delta(self, selected_delta: np.ndarray, hz: int) -> np.ndarray:
        n = self.n30 if hz == 30 else self.n50
        out = np.zeros((n, self.dim), dtype=np.float64)
        out[:, self.selected] = selected_delta
        return out

    def _collision_floor_grad(self, delta30: np.ndarray, include_contact=True,
                               include_self=True, include_temporal=True, include_grasp=True,
                               delta50_offset: np.ndarray | None = None,
                               jerk_weight_override: float | None = None):
        s = self.settings
        grad_delta30 = np.zeros_like(delta30, dtype=np.float64)
        loss = {k: 0.0 for k in ("object", "floor", "contact_keep", "self_collision", "fidelity",
                                 "acceleration", "jerk", "grasp_barrier", "grasp_closure",
                                 "grasp_wrap", "grasp_opposition", "grasp_group_opposition")}
        for hz in (30, 50):
            x = self.rate_state(delta30, hz, delta50_offset)
            p, axis, anchor = self.robot.fk(x, self.smoothed, hz, optimized=True)
            po, rot = object_frame(p, self.smoothed, hz)
            point_grad = np.zeros_like(p, dtype=np.float64)
            sd, sd_grad, _ = self.obj.cleanup_sample(po[:, self.object_ids], self.keep_masks[hz])
            # Match v191's labelled hand-frame penetration statistic: the
            # same signed SDF, exact hand surface samples, label mask, and
            # per-hand minimum signed distance. A mean over every sample and
            # unlabelled frame can fall while the scored minimum gets worse.
            local_grad = np.zeros_like(sd_grad, dtype=np.float64)
            for side_i, side in enumerate(SIDES):
                columns = self.object_side_columns[side]
                active = self.label_masks[hz][:, side_i]
                denom = max(int(active.sum()), 1)
                side_sd = sd[:, columns]
                frame = np.arange(len(side_sd))
                argmin = np.argmin(side_sd, axis=1)
                minimum = side_sd[frame, argmin]
                hinge = np.where(active, np.maximum(s.margin_m - minimum, 0.0), 0.0)
                loss["object"] += s.object_weight * float(np.sum(hinge * hinge) / denom)
                dloss = -2.0 * s.object_weight / denom * hinge
                local_grad[frame, columns[argmin]] += dloss[:, None] * sd_grad[
                    frame, columns[argmin]]
            point_grad[:, self.object_ids] += np.einsum("tij,tnj->tni", rot, local_grad)

            if include_contact:
                keep = self.keep_masks[hz]
                excess = np.where(keep, np.maximum(sd - s.contact_limit_m, 0.0), 0.0)
                n_keep = max(int(keep.sum()), 1)
                loss["contact_keep"] += s.contact_keep_weight * float(np.sum(excess * excess) / n_keep)
                local_grad = (2.0 * s.contact_keep_weight / n_keep * excess)[..., None] * sd_grad
                point_grad[:, self.object_ids] += np.einsum("tij,tnj->tni", rot, local_grad)

            direct_selected = None
            if s.grasp_weight > 0.0 and include_grasp:
                digit_weight = self.grasp_digit_weights[hz]
                direct_selected = np.zeros((len(x), len(self.selected)), dtype=np.float64)
                grasp_local_grad = np.zeros_like(sd_grad, dtype=np.float64)

                # Grasp-only phalanx barrier: each active middle, distal and
                # tip surface sample stays at least 1.5 mm outside the object.
                for (side, digit, segment), columns in self.phalanx_columns.items():
                    if not len(columns):
                        continue
                    activation = digit_weight[:, side, digit]
                    if not np.any(activation):
                        continue
                    hinge = np.maximum(s.grasp_barrier_margin_m - sd[:, columns], 0.0)
                    denom = max(float(np.sum(activation)) * len(columns), 1.0)
                    loss["grasp_barrier"] += s.object_weight * float(
                        np.sum(activation[:, None] * hinge * hinge) / denom)
                    dloss = (-2.0 * s.object_weight / denom * activation[:, None] * hinge)
                    grasp_local_grad[:, columns] += dloss[:, :, None] * sd_grad[:, columns]

                # v174 closure synergy on active digits only.  The target is
                # lower + 0.82 * range for pitch joints and thumb Roll_12.
                closure_factor = s.grasp_closure_scale * s.grasp_weight
                closure_denom = max(len(x) * len(self.closure_variables), 1)
                for local_i, side, digit, target, scale in self.closure_variables:
                    activation = digit_weight[:, side, digit]
                    if not np.any(activation):
                        continue
                    global_i = int(self.selected[local_i])
                    residual = (x[:, global_i] - target) / scale
                    loss["grasp_closure"] += closure_factor * float(
                        np.sum(activation * residual * residual) / closure_denom)
                    direct_selected[:, local_i] += (
                        2.0 * closure_factor / closure_denom * activation * residual / scale)

                # Pull middle, distal and tip phalanges toward a 2.5 mm
                # soft-min gap while the object-SDF hinge blocks penetration.
                tau = max(s.grasp_softmin_tau_m, 1e-6)
                gap_scale = 0.01
                wrap_denom = max(len(x) * 2 * 5 * 3, 1)
                for (side, digit, segment), columns in self.phalanx_columns.items():
                    if not len(columns):
                        continue
                    activation = digit_weight[:, side, digit]
                    if not np.any(activation):
                        continue
                    wrap_factor = (4.0 * s.grasp_weight *
                                   (s.grasp_thumb_wrap_scale if digit == 0 else 1.0))
                    local_sd = sd[:, columns]
                    logits = -local_sd / tau
                    row_max = np.max(logits, axis=1, keepdims=True)
                    exp_logits = np.exp(logits - row_max)
                    exp_sum = np.maximum(exp_logits.sum(axis=1, keepdims=True), 1e-300)
                    soft_weights = exp_logits / exp_sum
                    softmin = -tau * (row_max[:, 0] + np.log(exp_sum[:, 0]))
                    error = np.maximum(softmin - s.grasp_target_gap_m, 0.0)
                    loss["grasp_wrap"] += wrap_factor * float(
                        np.sum(activation * (error / gap_scale) ** 2) / wrap_denom)
                    dloss = (2.0 * wrap_factor / wrap_denom * activation * error /
                             (gap_scale * gap_scale))
                    grasp_local_grad[:, columns] += (dloss[:, None, None] * soft_weights[:, :, None]
                                                     * sd_grad[:, columns])
                point_grad[:, self.object_ids] += np.einsum("tij,tnj->tni", rot, grasp_local_grad)

                # v191 E_cover: each active finger surface direction should
                # oppose the thumb direction.  Differentiate the normalized
                # closest-point direction just as v191's stage-1 objective.
                pair_weight = self.grasp_pair_weights[hz]
                tip_ids = self.robot.tips.reshape(2, 5)
                _, _, _, closest, directions = self.obj.exact(
                    po[:, tip_ids.reshape(-1)], closest=True)
                directions = directions.reshape(len(x), 2, 5, 3)
                tip_points = po[:, tip_ids.reshape(-1)]
                tip_delta = tip_points - closest
                tip_norm = np.maximum(np.linalg.norm(tip_delta, axis=-1), 1e-5)
                flat_directions = directions.reshape(len(x), 10, 3)
                projector = np.eye(3)[None, None, :, :] - (
                    flat_directions[:, :, :, None] * flat_directions[:, :, None, :])
                projector /= tip_norm[:, :, None, None]
                direction_gradient = np.zeros_like(directions)
                opposition_factor = 3.0 * s.grasp_weight * s.grasp_opposition_scale
                opposition_denom = max(len(x) * 2 * 4, 1)
                for side in range(2):
                    thumb_direction = directions[:, side, 0]
                    for finger in range(4):
                        activation = pair_weight[:, side, finger]
                        if not np.any(activation):
                            continue
                        finger_direction = directions[:, side, finger + 1]
                        residual = np.maximum(
                            1.0 + np.sum(thumb_direction * finger_direction, axis=1), 0.0)
                        loss["grasp_opposition"] += opposition_factor * float(
                            np.sum(activation * residual * residual) / opposition_denom)
                        dloss = (2.0 * opposition_factor / opposition_denom *
                                 activation * residual)
                        direction_gradient[:, side, 0] += dloss[:, None] * finger_direction
                        direction_gradient[:, side, finger + 1] += dloss[:, None] * thumb_direction
                tip_local_gradient = np.einsum(
                    "tnij,tnj->tni", projector, direction_gradient.reshape(len(x), 10, 3))
                point_grad[:, tip_ids.reshape(-1)] += np.einsum(
                    "tij,tnj->tni", rot, tip_local_gradient)

                # The unchanged v191 aggregate opposition metric chooses one
                # closest labelled surface sample per hand group, then tests
                # thumb/finger normal opposition when both groups are within
                # 5 mm. Add the same E_cover residual on those metric points
                # so the grasp term and reported opposition use the same
                # point set. Keep the tip E_cover term above unchanged.
                if s.grasp_group_opposition_scale > 0.0:
                    nframe = len(x)
                    group_cols = np.zeros((nframe, 2, 5), dtype=np.int64)
                    group_signed = np.full((nframe, 2, 5), np.inf, dtype=np.float64)
                    for side in range(2):
                        for digit in range(5):
                            cols = self.object_group_columns[(side, digit)]
                            if not len(cols):
                                continue
                            arg = np.argmin(np.abs(sd[:, cols]), axis=1)
                            group_cols[:, side, digit] = cols[arg]
                            group_signed[:, side, digit] = sd[np.arange(nframe), cols[arg]]
                    point_ids = self.object_ids[group_cols]
                    frame_ids = np.arange(nframe)[:, None, None]
                    group_points = po[frame_ids, point_ids]
                    _, _, _, group_closest, group_directions = self.obj.exact(
                        group_points, closest=True)
                    group_delta = group_points - group_closest
                    group_norm = np.maximum(np.linalg.norm(group_delta, axis=-1), 1e-5)
                    group_projector = np.eye(3)[None, None, None, :, :] - (
                        group_directions[..., :, None] * group_directions[..., None, :])
                    group_projector /= group_norm[..., None, None]
                    group_direction_gradient = np.zeros_like(group_directions)
                    group_factor = (3.0 * s.grasp_weight *
                                    s.grasp_group_opposition_scale)
                    group_denom = max(nframe * 2 * 4, 1)
                    for side in range(2):
                        thumb_direction = group_directions[:, side, 0]
                        thumb_near = np.abs(group_signed[:, side, 0]) <= 0.005
                        for finger in range(4):
                            activation = pair_weight[:, side, finger]
                            near = thumb_near & (
                                np.abs(group_signed[:, side, finger + 1]) <= 0.005)
                            activation = activation * near
                            if not np.any(activation):
                                continue
                            finger_direction = group_directions[:, side, finger + 1]
                            residual = np.maximum(
                                1.0 + np.sum(thumb_direction * finger_direction, axis=1), 0.0)
                            loss["grasp_group_opposition"] += group_factor * float(
                                np.sum(activation * residual * residual) / group_denom)
                            dloss = (2.0 * group_factor / group_denom *
                                     activation * residual)
                            group_direction_gradient[:, side, 0] += (
                                dloss[:, None] * finger_direction)
                            group_direction_gradient[:, side, finger + 1] += (
                                dloss[:, None] * thumb_direction)
                    group_local_gradient = np.einsum(
                        "tnij,tnj->tni", group_projector.reshape(nframe, 10, 3, 3),
                        group_direction_gradient.reshape(nframe, 10, 3)).reshape(
                            nframe, 2, 5, 3)
                    object_local_gradient = np.zeros_like(sd_grad)
                    for side in range(2):
                        for digit in range(5):
                            cols = group_cols[:, side, digit]
                            np.add.at(object_local_gradient,
                                      (np.arange(nframe), cols),
                                      group_local_gradient[:, side, digit])
                    point_grad[:, self.object_ids] += np.einsum(
                        "tij,tnj->tni", rot, object_local_gradient)

            z = p[:, self.hand_floor_ids, 2]
            floor_hinge = np.maximum(s.floor_margin_m - z, 0.0)
            n_floor = max(floor_hinge.size, 1)
            loss["floor"] += s.floor_weight * float(np.mean(floor_hinge * floor_hinge))
            point_grad[:, self.hand_floor_ids, 2] += -2.0 * s.floor_weight / n_floor * floor_hinge

            if include_self and len(self.robot.self_pairs):
                d, normal, u, v = capsule_distances(p, self.robot.self_pairs, self.robot.self_radii)
                target = self.self_baseline[hz]
                overlap = np.maximum(target - d, 0.0)
                n_self = max(overlap.size, 1)
                loss["self_collision"] += s.self_collision_weight * float(np.mean(overlap * overlap))
                dloss = -2.0 * s.self_collision_weight / n_self * overlap
                _add_capsule_gradient(point_grad, self.robot.self_pairs, normal, u, v, dloss)

            g_rate = self.robot.vjp(p, axis, anchor, point_grad)[:, self.selected]
            if direct_selected is not None:
                g_rate += direct_selected
            if hz == 30:
                grad_delta30 += g_rate
            else:
                grad_delta30 += self.transpose(g_rate)

        if include_temporal:
            loss["fidelity"] = s.fidelity_weight * float(np.mean(delta30 * delta30))
            grad_delta30 += 2.0 * s.fidelity_weight / max(delta30.size, 1) * delta30
            jerk_weight = (s.jerk_weight if jerk_weight_override is None
                           else float(jerk_weight_override))
            for order, weight, name in ((2, s.acceleration_weight, "acceleration"),
                                        (3, jerk_weight, "jerk")):
                d = np.diff(delta30, n=order, axis=0)
                loss[name] = weight * float(np.mean(d * d)) if d.size else 0.0
                if d.size:
                    gd = 2.0 * weight / d.size * d
                    grad_delta30 += _adjoint_difference(gd, order, len(delta30))
            if s.grasp_weight > 0.0:
                # The reported motion gate is computed on serialized 50 Hz
                # tracks. Penalize the grasp correction at that same rate,
                # then map its gradient back through the 30->50 interpolator.
                # This term is grasp-only; the already-tuned E control is
                # unchanged.
                delta50_full = self.forward(self._full_delta(delta30, 30))
                if delta50_offset is not None:
                    delta50_full = delta50_full + delta50_offset
                temporal_grad50 = np.zeros_like(delta50_full)
                for order, weight, name in ((2, s.acceleration_weight, "acceleration"),
                                            (3, jerk_weight, "jerk")):
                    d = np.diff(delta50_full[:, self.selected], n=order, axis=0)
                    if d.size:
                        loss[name] += weight * float(np.mean(d * d))
                        gd = 2.0 * weight / d.size * d
                        temporal_grad50[:, self.selected] += _adjoint_difference(
                            gd, order, len(delta50_full))
                grad_delta30 += self.transpose(temporal_grad50)[:, self.selected]
        return loss, grad_delta30

    def optimize(self, iterations: int, learning_rate: float, include_contact=True,
                 include_self=True, include_temporal=True, include_grasp=True, callback=None,
                 initial_delta: np.ndarray | None = None,
                 delta50_offset: np.ndarray | None = None,
                 callback_interval: int | None = None,
                 jerk_weight_override: float | None = None):
        if delta50_offset is not None and initial_delta is None:
            raise ValueError("offset projection requires an initial feasible repair delta")
        reference_delta = (None if delta50_offset is None else
                           self.project(np.asarray(initial_delta, dtype=np.float64).copy()))
        project = (self.project if delta50_offset is None else
                   lambda value: self.project_with_50hz_offset(value, delta50_offset, reference_delta))
        delta = (np.zeros((self.n30, len(self.selected)), dtype=np.float64)
                 if initial_delta is None else project(np.asarray(initial_delta, dtype=np.float64).copy()))
        m = np.zeros_like(delta)
        v = np.zeros_like(delta)
        for it in range(1, iterations + 1):
            losses, grad = self._collision_floor_grad(delta, include_contact, include_self,
                                                       include_temporal, include_grasp, delta50_offset,
                                                       jerk_weight_override)
            b1, b2 = self.settings.adam_beta1, self.settings.adam_beta2
            m = b1 * m + (1.0 - b1) * grad
            v = b2 * v + (1.0 - b2) * grad * grad
            mh = m / (1.0 - b1 ** it)
            vh = v / (1.0 - b2 ** it)
            delta = project(delta - learning_rate * mh / (np.sqrt(vh) + self.settings.adam_epsilon))
            interval = callback_interval or self.settings.checkpoint_interval
            if callback is not None and (it % interval == 0 or it == iterations):
                if callback(it, delta.copy(), losses) is True:
                    break
        losses, _ = self._collision_floor_grad(delta, include_contact, include_self,
                                               include_temporal, include_grasp, delta50_offset,
                                               jerk_weight_override)
        return delta, losses

    def clearance_residuals(self, delta30: np.ndarray,
                            delta50_offset: np.ndarray | None = None) -> dict:
        """Maximum metric-aligned object/floor deficits after a projection."""
        result = {}
        max_object = max_floor = 0.0
        for hz in (30, 50):
            x = self.rate_state(delta30, hz, delta50_offset)
            p, _, _ = self.robot.fk(x, self.smoothed, hz, optimized=True)
            po, _ = object_frame(p, self.smoothed, hz)
            sd, _, _ = self.obj.cleanup_sample(po[:, self.object_ids], self.keep_masks[hz])
            object_residual = 0.0
            for side_i, side in enumerate(SIDES):
                active = self.label_masks[hz][:, side_i]
                if not active.any():
                    continue
                side_sd = sd[:, self.object_side_columns[side]]
                minimum = np.min(side_sd, axis=1)
                residual = np.where(active, np.maximum(self.settings.margin_m - minimum, 0.0), 0.0)
                object_residual = max(object_residual, float(np.max(residual, initial=0.0)))
            floor = np.maximum(self.settings.floor_margin_m - p[:, self.hand_floor_ids, 2], 0.0)
            floor_residual = float(np.max(floor, initial=0.0))
            result[str(hz)] = {"object_residual_m": object_residual,
                               "floor_residual_m": floor_residual}
            max_object = max(max_object, object_residual)
            max_floor = max(max_floor, floor_residual)
        result["max_object_residual_m"] = max_object
        result["max_floor_residual_m"] = max_floor
        result["max_residual_m"] = max(max_object, max_floor)
        return result

    def final_smoothed_delta(self, delta30: np.ndarray, smoother):
        full30 = self._full_delta(delta30, 30)
        delta30_sg = self.project(smoother.sg(full30)[:, self.selected])
        full30_sg = self._full_delta(delta30_sg, 30)
        delta50_sg = smoother.sg(self.forward(full30_sg))
        for local_i, global_i in enumerate(self.selected):
            name = self.selected_names[local_i]
            bound = None
            if not name.startswith("dex5_"):
                bound = (self.settings.wrist_delta_bound_rad if "wrist" in name
                         else self.settings.other_arm_delta_bound_rad)
            lo = self.position_lower[global_i] - self.base_50[:, global_i]
            hi = self.position_upper[global_i] - self.base_50[:, global_i]
            if bound is not None:
                lo = np.maximum(lo, -bound)
                hi = np.minimum(hi, bound)
            delta50_sg[:, global_i] = np.clip(delta50_sg[:, global_i], lo, hi)
        return delta30_sg, delta50_sg


def arrays_from_deltas(problem: RepairProblem, base: dict, source: dict,
                       delta30: np.ndarray, delta50_full: np.ndarray | None = None):
    if delta50_full is None:
        delta50_full = problem.forward(problem._full_delta(delta30, 30))
    x30 = problem.x0_30 + problem._full_delta(delta30, 30)
    x50 = problem.base_50 + delta50_full
    out = dict(base)
    for hz, x in ((30, x30), (50, x50)):
        body, fingers = problem.robot.decode(x, source, hz)
        body_key = f"h2_dof_pos_optimized_{hz}hz"
        body_dtype = np.asarray(base[body_key]).dtype
        body_names = np.asarray(base["h2_dof_optimized_joint_names"]).astype(str).tolist()
        body = _clip_serialized_joint_bounds(body, body_names, body_dtype)
        out[body_key] = body
        lookup = {}
        for side in SIDES:
            names = np.asarray(base[f"dex5_{side}_finger_joint_names"]).astype(str).tolist()
            key = f"dex5_{side}_finger_angles_{hz}hz"
            finger_dtype = np.asarray(base[key]).dtype
            vals = _clip_serialized_joint_bounds(fingers[side], names, finger_dtype)
            out[key] = vals
            lookup.update({n: vals[:, i] for i, n in enumerate(names)})
        active_names = np.asarray(base["dex5_active_joint_names"]).astype(str).tolist()
        active_key = f"dex5_active_joint_pos_{hz}hz"
        out[active_key] = np.column_stack([lookup[n] for n in active_names]).astype(
            np.asarray(base[active_key]).dtype, copy=False)
    if set(out) != set(base):
        raise ValueError("v11 candidate changed the v10 key set")
    return out


def evaluate_arrays(robot, obj, arrays, source, original_near):
    x50 = robot.source_variables(arrays, 50, optimized=True)
    measured = measure_geometry(robot, obj, arrays, x50, 50, optimized=True)
    geometry = summarize_geometry(measured, contact_mask(source, 50), reference_near=original_near)
    motion = {}
    for hz in (30, 50):
        body = arrays[f"h2_dof_pos_optimized_{hz}hz"]
        fingers = {side: arrays[f"dex5_{side}_finger_angles_{hz}hz"] for side in SIDES}
        motion[str(hz)] = motion_summary(robot, body, fingers, hz)
    return {"geometry": geometry, "motion": motion}, measured


def labeled_fraction(geometry_summary: dict, key: str) -> float:
    sides = [r for r in geometry_summary["geometry"]["labelled"] if r.get("frames", 0)]
    denominator = sum(r["frames"] for r in sides)
    numerator = sum(r[f"{key}_count"] for r in sides)
    return numerator / max(denominator, 1)


def gate_metrics(comparison: dict) -> dict:
    return {
        "labelled_within5mm_fraction": labeled_fraction(comparison, "within5mm"),
        "labelled_penetration1mm_fraction": labeled_fraction(comparison, "penetration1mm"),
        "labelled_penetration2mm_fraction": labeled_fraction(comparison, "penetration2mm"),
        "labelled_penetration5mm_fraction": labeled_fraction(comparison, "penetration5mm"),
        "grasp_opposition_fraction": labeled_fraction({"geometry": {"labelled": comparison["geometry"]["grasp"]}}, "opposition"),
        "strict_opposition_fraction": labeled_fraction({"geometry": {"labelled": comparison["geometry"]["grasp"]}}, "outside_opposition"),
        "contact_retention_fraction": comparison["geometry"]["contact_retention"]["fraction"],
        "arm_jerk_50hz_rad_s3": comparison["motion"]["50"]["arms"]["jerk_rms_rad_s3"],
        "finger_jerk_50hz_rad_s3": comparison["motion"]["50"]["fingers"]["jerk_rms_rad_s3"],
        "floor_frames_below_minus2mm": comparison["geometry"]["floor"]["frames_below_minus2mm"],
        "floor_min_clearance_m": comparison["geometry"]["floor"]["min_clearance_m"],
        "arm_acc_50hz_rad_s2": comparison["motion"]["50"]["arms"]["acc_rms_rad_s2"],
        "finger_acc_50hz_rad_s2": comparison["motion"]["50"]["fingers"]["acc_rms_rad_s2"],
        "arm_reversals_50hz_per_joint_s": comparison["motion"]["50"]["arms"]["reversals_per_joint_s"],
        "finger_reversals_50hz_per_joint_s": comparison["motion"]["50"]["fingers"]["reversals_per_joint_s"],
    }


def per_clip_passes_v9(candidate_metrics: dict, v9_metrics: dict, atol: float = 1e-9) -> bool:
    a, b = gate_metrics(candidate_metrics), gate_metrics(v9_metrics)
    return (a["labelled_penetration2mm_fraction"] <= b["labelled_penetration2mm_fraction"] + atol
            and a["arm_jerk_50hz_rad_s3"] <= b["arm_jerk_50hz_rad_s3"] + atol)


def temporal_nonregression(before: dict, after: dict, atol: float = 1e-9) -> bool:
    for hz in ("30", "50"):
        for group in ("arms", "fingers"):
            for metric in ("acc_rms_rad_s2", "jerk_rms_rad_s3", "reversals_per_joint_s"):
                if after["motion"][hz][group][metric] > before["motion"][hz][group][metric] + atol:
                    return False
    return True


def candidate_rank(metrics: dict):
    m = gate_metrics(metrics)
    return (m["labelled_within5mm_fraction"], -m["labelled_penetration5mm_fraction"],
            -m["arm_jerk_50hz_rad_s3"], -m["finger_jerk_50hz_rad_s3"])
