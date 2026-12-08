"""Full-joint Dex5-1 finger fitting against the labelled object surface.

The v149 arm and wrist trajectory is held as the initial hand frame. Sixteen
active hinges are optimized per hand; the four distal passive hinges follow the
published 0.8526316 coupling law. The compiled link meshes supply samples for
middle, distal, tip, and palm geometry. A cached generalized-winding SDF supplies
signed distances and gradients.
"""
from __future__ import annotations

import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial.transform import Rotation


COUPLING_RATIO = 0.8526315789473684
TARGET_GAP_M = 0.0015
PENETRATION_TOL_M = 0.00025
SOFTMIN_TAU_M = 0.0025
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
EXACT_SDF_BAND_M = 0.012
OPTIMIZER_VERSION = "v174-joint-clearance-selective-contact-v1"


def cached_sdf_class(base):
    """Build an exact SDF whose AABB and winding hierarchies are reused."""
    class CachedExactObjectSDF(base):
        def __init__(self, *args, **kwargs):
            import igl
            super().__init__(*args, **kwargs)
            self._v174_aabb = igl.AABB()
            self._v174_aabb.init(self.vertices, self.faces)
            self._v174_winding = igl.FastWindingNumberBVH()
            self._v174_winding.init(self.vertices, self.faces, 2)

        def _direct(self, points):
            points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
            squared, _, closest = self._v174_aabb.squared_distance(
                self.vertices, self.faces, points)
            distance = np.sqrt(np.maximum(np.asarray(squared, dtype=np.float64), 0.0))
            delta = points - np.asarray(closest, dtype=np.float64)
            grad = delta / np.maximum(distance[:, None], 1e-12)
            winding = self._v174_winding.winding_number(points)
            inside = np.abs(winding) >= 0.5
            signed = np.where(inside, -distance, distance)
            grad[inside] *= -1.0
            uncertain = ((not self.watertight) &
                         (np.abs(np.abs(winding) - 0.5) < 0.12) &
                         (distance > 0.005))
            return signed, grad, uncertain
    return CachedExactObjectSDF


def _direct_cached(sdf, points: np.ndarray):
    """Cache exact batches that recur during fitting and final measurement."""
    values = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    cache = getattr(sdf, "_v174_exact_cache", None)
    if cache is None:
        cache = OrderedDict()
        sdf._v174_exact_cache = cache
        sdf._v174_exact_cache_stats = {"hits": 0, "misses": 0}
    key = (values.shape, values.tobytes())
    cached = cache.get(key)
    if cached is not None:
        cache.move_to_end(key)
        sdf._v174_exact_cache_stats["hits"] += 1
        return tuple(a.copy() for a in cached)
    result = tuple(np.asarray(a).copy() for a in sdf._direct(values))
    sdf._v174_exact_cache_stats["misses"] += 1
    cache[key] = result
    if len(cache) > 128:
        cache.popitem(last=False)
    return tuple(a.copy() for a in result)


def query_sdf(sdf, points: np.ndarray, exact_band_m: float = EXACT_SDF_BAND_M):
    """Use the cached grid at range and mesh closest points in the contact band."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    signed, normals, uncertain = sdf.sample(points)
    near = np.isfinite(signed) & (np.abs(signed) <= float(exact_band_m))
    if np.any(near) and hasattr(sdf, "_direct"):
        exact_signed, exact_normals, exact_uncertain = _direct_cached(sdf, points[near])
        signed[near] = exact_signed
        normals[near] = exact_normals
        uncertain[near] = exact_uncertain
    return signed, normals, uncertain


def query_sdf_compact(sdf, points: np.ndarray, groups=None,
                      nearest_per_group: int = 4, deepest_per_group: int = 3):
    """Keep v164's exact contact-band query for final quality measurements."""
    return query_sdf(sdf, points)


@dataclass
class ActiveLayout:
    names: list[str]
    qpos: np.ndarray
    dofs: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    passive: list[tuple[int, int, int, float]]  # passive qpos, passive dof, active index, ratio

    @classmethod
    def from_model(cls, model, helper, side: str, actions_path: Path | None = None):
        all_names = helper.finger_joint_names(model)
        suffix = "L" if side == "left" else "R"
        prefix = f"dex5_{side}_"
        if actions_path and actions_path.exists():
            actions = json.loads(actions_path.read_text())
            active_all = set(actions["active_names"])
            coupling_rows = [c for c in actions["couplings"] if c["passive"].startswith(prefix)]
            passive_map = {str(c["passive"]): (str(c["active"]), float(c["ratio"])) for c in coupling_rows}
        else:
            passive_map = {
                f"dex5_{side}_Pitch_{digit}4{suffix}":
                (f"dex5_{side}_Pitch_{digit}3{suffix}", COUPLING_RATIO)
                for digit in (2, 3, 4, 5)
            }
            active_all = set(all_names) - set(passive_map)
        passive_names = set(passive_map)
        names = [n for n in all_names if n.startswith(prefix) and n in active_all and n not in passive_names]
        if len(names) != 16:
            raise ValueError(f"{side}: expected 16 active Dex5 joints, found {len(names)}: {names}")
        qpos = np.asarray([helper.joint_qadr(model, n) for n in names], dtype=np.int64)
        dofs = np.asarray([int(model.jnt_dofadr[helper.name_id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in names], dtype=np.int64)
        limits = []
        for n in names:
            jid = helper.name_id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
            lo, hi = map(float, model.jnt_range[jid])
            coupled = any(v[0] == n for v in passive_map.values())
            if coupled:
                passive_name, ratio = next((pn, v[1]) for pn, v in passive_map.items() if v[0] == n)
                pjid = helper.name_id(model, mujoco.mjtObj.mjOBJ_JOINT, passive_name)
                plo, phi = map(float, model.jnt_range[pjid])
                if ratio > 0:
                    lo, hi = max(lo, plo / ratio), min(hi, phi / ratio)
                else:
                    lo, hi = max(lo, phi / ratio), min(hi, plo / ratio)
            limits.append((lo, hi))
        index = {n: i for i, n in enumerate(names)}
        passive = [(helper.joint_qadr(model, pn),
                    int(model.jnt_dofadr[helper.name_id(model, mujoco.mjtObj.mjOBJ_JOINT, pn)]),
                    index[an], ratio)
                   for pn, (an, ratio) in passive_map.items()]
        return cls(names, qpos, dofs, np.asarray(limits)[:, 0], np.asarray(limits)[:, 1], passive)

    def encode(self, pose: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(pose)[self.qpos], self.lower, self.upper)

    def apply(self, pose: np.ndarray, x: np.ndarray) -> None:
        x = np.clip(np.asarray(x, dtype=np.float64), self.lower, self.upper)
        pose[self.qpos] = x
        for passive_qpos, _, active_index, ratio in self.passive:
            pose[passive_qpos] = ratio * x[active_index]

    def coupled_violation(self, pose: np.ndarray) -> float:
        return max((abs(float(pose[pq] - ratio * pose[self.qpos[ai]]))
                    for pq, _, ai, ratio in self.passive), default=0.0)


@dataclass
class HandSurface:
    side: str
    geom_ids: np.ndarray
    body_ids: np.ndarray
    local_points: np.ndarray
    digit: np.ndarray
    segment: np.ndarray
    palm: np.ndarray
    body_unique: np.ndarray
    body_for_point: np.ndarray
    point_ids_by_digit_segment: dict[tuple[int, int], np.ndarray]
    finger_point_ids: list[np.ndarray]
    palm_ids: np.ndarray


def _surface_points(vertices: np.ndarray, faces: np.ndarray, count: int, rng) -> np.ndarray:
    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    valid = area > 1e-14
    tri, area = tri[valid], area[valid]
    if not len(tri):
        return np.asarray(vertices, dtype=np.float64)[:count].copy()
    ids = rng.choice(len(tri), size=count, p=area / area.sum())
    picked = tri[ids]
    u, v = np.sqrt(rng.random(count)), rng.random(count)
    return (1-u)[:, None] * picked[:, 0] + (u*(1-v))[:, None] * picked[:, 1] + (u*v)[:, None] * picked[:, 2]


def build_hand_surface(model, data, helper, side: str, seed: int = 16405,
                       samples_per_link: int = 10, palm_samples: int = 56) -> HandSurface:
    """Area-sample every physical Dex mesh, retaining each phalanx identity."""
    suffix = "L" if side == "left" else "R"
    prefix = f"dex5_{side}_"
    data.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    rng = np.random.default_rng(seed + (side == "right"))
    geo, body, pts, digits, segs, palms = [], [], [], [], [], []
    for gid in range(model.ngeom):
        if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        bid = int(model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if not bname.startswith(prefix):
            continue
        is_palm = "base_link00" in bname
        if is_palm:
            digit, segment, count = -1, 0, palm_samples
        else:
            match = re.search(r"Link_(\d)(\d)" + suffix + r"$", bname)
            if not match:
                continue
            digit, segment = int(match.group(1)) - 1, int(match.group(2))
            if not 0 <= digit < 5:
                continue
            count = max(samples_per_link, 12 if segment == 4 else samples_per_link)
        vertices, faces = helper._mesh_arrays_v109(model, gid)
        local = _surface_points(vertices, faces, count, rng)
        geo.extend([gid] * len(local)); body.extend([bid] * len(local)); pts.extend(local.tolist())
        digits.extend([digit] * len(local)); segs.extend([segment] * len(local)); palms.extend([is_palm] * len(local))
    geo = np.asarray(geo, dtype=np.int32); body = np.asarray(body, dtype=np.int32)
    local_points = np.asarray(pts, dtype=np.float64); digit = np.asarray(digits, dtype=np.int8)
    segment = np.asarray(segs, dtype=np.int8); palm = np.asarray(palms, dtype=bool)
    body_unique = np.unique(body)
    body_index = {int(b): i for i, b in enumerate(body_unique)}
    body_for_point = np.asarray([body_index[int(b)] for b in body], dtype=np.int16)
    by_ds = {(d, s): np.flatnonzero((digit == d) & (segment == s)).astype(np.int64)
             for d in range(5) for s in range(1, 5)}
    finger_ids = [np.flatnonzero(digit == d).astype(np.int64) for d in range(5)]
    return HandSurface(side, geo, body, local_points, digit, segment, palm, body_unique,
                       body_for_point, by_ds, finger_ids, np.flatnonzero(palm).astype(np.int64))


class FingerSurfaceOptimizer:
    def __init__(self, model, data, helper, sdf, side: str, surface: HandSurface,
                 layout: ActiveLayout, maxiter: int = 24):
        self.model, self.data, self.helper, self.sdf = model, data, helper, sdf
        self.side, self.surface, self.layout = side, surface, layout
        self.maxiter = int(maxiter)
        self._body_jacp = np.zeros((len(surface.body_unique), 3, model.nv), dtype=np.float64)
        self._body_jacr = np.zeros_like(self._body_jacp)
        self._point_jac = np.zeros((len(surface.local_points), 3, 16), dtype=np.float64)
        self._passive_by_active = {active_i: (passive_dof, ratio)
                                   for _, passive_dof, active_i, ratio in layout.passive}
        self.bounds = list(zip(layout.lower, layout.upper))

    def _query(self, base_pose: np.ndarray, x: np.ndarray,
               exact_band_m: float = EXACT_SDF_BAND_M):
        pose = base_pose.copy()
        self.layout.apply(pose, x)
        self.data.qpos[:] = pose
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        point_world = np.empty_like(self.surface.local_points)
        for gid in np.unique(self.surface.geom_ids):
            ids = np.flatnonzero(self.surface.geom_ids == gid)
            rot = np.asarray(self.data.geom_xmat[gid]).reshape(3, 3)
            point_world[ids] = np.asarray(self.data.geom_xpos[gid])[None, :] + self.surface.local_points[ids] @ rot.T
        obj_adr = self.helper.object_qposadr(self.model)
        obj_pos = pose[obj_adr:obj_adr + 3]
        obj_rot = Rotation.from_quat(pose[obj_adr + 3:obj_adr + 7][[1, 2, 3, 0]])
        object_points = obj_rot.inv().apply(point_world - obj_pos)
        # Trilinear SDF values provide a smooth, cheap search landscape. Exact
        # closest-point queries are reserved for the narrow contact band and
        # final collision projection; asking libigl for every point on every
        # L-BFGS evaluation dominated runtime without improving the search.
        sd, grad_object, uncertain = query_sdf(self.sdf, object_points, exact_band_m)
        rotation = obj_rot.as_matrix()
        for i, bid in enumerate(self.surface.body_unique):
            mujoco.mj_jac(self.model, self.data, self._body_jacp[i], self._body_jacr[i],
                          np.asarray(self.data.xpos[int(bid)]), int(bid))
        # Rigid-link point Jacobians are reconstructed from one Jacobian per link.
        for i in range(len(self.surface.body_unique)):
            ids = np.flatnonzero(self.surface.body_for_point == i)
            if not len(ids):
                continue
            bid = int(self.surface.body_unique[i])
            r = point_world[ids] - np.asarray(self.data.xpos[bid])[None, :]
            jp, jr = self._body_jacp[i], self._body_jacr[i]
            # v(point) = v(body origin) + omega x r. Vectorize the rigid
            # point Jacobian over every surface point on this link.
            omega = np.broadcast_to(jr.T[None, :, :], (len(ids), self.model.nv, 3))
            jw = jp.T[None, :, :] + np.cross(omega, r[:, None, :])
            jac = np.transpose(jw[:, self.layout.dofs, :], (0, 2, 1)).copy()
            for active_i, (passive_dof, ratio) in self._passive_by_active.items():
                jac[:, :, active_i] += jw[:, passive_dof, :] * ratio
            self._point_jac[ids] = np.matmul(rotation.T[None, :, :], jac)
        sd_jac = np.einsum("ni,nij->nj", grad_object, self._point_jac, optimize=True)
        return pose, object_points, sd, grad_object, sd_jac, uncertain

    @staticmethod
    def _softmin(values: np.ndarray, tau: float):
        z = -values / tau
        weights = np.exp(z - logsumexp(z))
        value = -tau * (logsumexp(z) - math.log(max(1, len(values))))
        return float(value), weights

    def _opposition_target(self, target: np.ndarray, normal: np.ndarray):
        """Find the far surface along the labelled normal for thumb opposition.

        Many HOI object meshes are open sheets, so generalized winding can
        mark every interior ray sample uncertain even when closest-point
        distances clearly show the opposite wall. Use unsigned distance minima
        after leaving the labelled surface; the outward ray has no second hit.
        """
        if not np.isfinite(target).all() or not np.isfinite(normal).all():
            return None
        normal = np.asarray(normal, dtype=np.float64)
        norm = np.linalg.norm(normal)
        if norm < 0.5:
            return None
        normal = normal / norm
        # 2 mm steps catch narrow cup, kettle, and laptop-shell geometry while
        # exact closest points are queried only inside the 12 mm contact band.
        distances = np.arange(0.004, 0.181, 0.002)
        candidates = []
        for sign in (-1.0, 1.0):
            points = target[None, :] + sign * distances[:, None] * normal[None, :]
            sd, _, _ = query_sdf(self.sdf, points, exact_band_m=EXACT_SDF_BAND_M)
            unsigned = np.abs(sd)
            local_min = np.flatnonzero(
                (distances >= 0.012) & (unsigned <= 0.0035) &
                (unsigned <= np.r_[np.inf, unsigned[:-1]] + 1e-9) &
                (unsigned <= np.r_[unsigned[1:], np.inf] + 1e-9))
            if len(local_min):
                i = int(local_min[0])
                candidates.append((float(distances[i]), points[i]))
        if not candidates:
            return None
        return min(candidates, key=lambda row: row[0])[1]

    def optimize(self, pose: np.ndarray, target: np.ndarray, previous: np.ndarray | None = None,
                 previous2: np.ndarray | None = None, maxiter: int | None = None,
                 contact_weight: float = 1.0) -> dict[str, Any]:
        layout, surface = self.layout, self.surface
        contact_weight = float(np.clip(contact_weight, 0.0, 1.0))
        target = np.asarray(target, dtype=np.float64)
        if not np.isfinite(target).all():
            target = np.full(3, np.nan)
        if np.isfinite(target).all():
            exact = _direct_cached(self.sdf, target[None]) if hasattr(self.sdf, "_direct") else self.sdf.sample(target[None])
            signed, normal, uncertain = exact
            nrm = float(np.linalg.norm(normal[0]))
            projected = target - float(signed[0]) * normal[0] if nrm >= 0.5 else target.copy()
            target_normal = normal[0] / max(nrm, 1e-12)
            target_valid = bool(nrm >= 0.5 and not uncertain[0])
        else:
            projected, target_normal, target_valid = np.zeros(3), np.zeros(3), False
        opposition = self._opposition_target(projected, target_normal) if target_valid else None
        x0 = layout.encode(pose)
        prev = x0 if previous is None or not np.isfinite(previous).all() else np.clip(previous, layout.lower, layout.upper)
        has_prev2 = previous2 is not None and np.isfinite(previous2).all()
        prev2 = np.clip(previous2, layout.lower, layout.upper) if has_prev2 else prev
        scale = np.maximum(layout.upper - layout.lower, 0.2)
        closure_indices = np.asarray([
            i for i, name in enumerate(layout.names)
            if "Pitch_" in name or "Roll_12" in name
        ], dtype=np.int64)
        closure_target = layout.lower + 0.82 * (layout.upper - layout.lower)
        self_ids = []
        for d in range(5):
            ids = np.concatenate([surface.point_ids_by_digit_segment[(d, s)] for s in (2, 3, 4)])
            if len(ids) > 16:
                ids = ids[np.linspace(0, len(ids) - 1, 16, dtype=np.int64)]
            self_ids.append(ids)

        def objective(x):
            # Keep the exact compiled-mesh distance active near the contact
            # band; the old grid-only objective could pull a thin phalanx
            # through a handle or shell before the collision pass corrected it.
            _, pts, sd, grad, sd_jac, _ = self._query(
                pose, x, exact_band_m=-1.0)
            value = 0.0
            gsd = np.zeros(len(sd), dtype=np.float64)
            direct_grad = np.zeros(16, dtype=np.float64)
            # A contact grasp should finish a curling motion instead of parking
            # each nearly straight phalanx at its first isolated sample touch.
            # Collision and surface-distance terms still stop the fingers at
            # the object boundary.
            closure_delta = (x[closure_indices] - closure_target[closure_indices]) / scale[closure_indices]
            value += contact_weight * 1.4 * float(closure_delta @ closure_delta)
            # Every sampled surface point is discouraged from entering the mesh.
            finger_ids = np.flatnonzero(~surface.palm)
            penetration = np.maximum(-sd[finger_ids] - PENETRATION_TOL_M, 0.0)
            pen_scale = 0.001
            # Keep surface fit subordinate to the signed collision barrier.
            # The earlier weight let the optimizer trade a few millimetres of
            # penetration for a better soft-min contact score.
            pen_weight = 120.0
            pen = pen_weight * np.sum((penetration / pen_scale) ** 2)
            value += float(pen)
            active_pen = penetration > 0
            if active_pen.any():
                gsd[finger_ids[active_pen]] += (-2.0 * pen_weight * penetration[active_pen] /
                                                 (pen_scale * pen_scale))

            digit_contact_points = []
            digit_contact_jac = []
            for d in range(5):
                contact_indices = np.concatenate([surface.point_ids_by_digit_segment[(d, s)] for s in (2, 3, 4)])
                if not len(contact_indices):
                    digit_contact_points.append(np.zeros(3)); digit_contact_jac.append(np.zeros((3, 16)))
                    continue
                # Each middle, distal, and tip phalanx gets its own closure signal.
                for seg in (2, 3, 4):
                    ids = surface.point_ids_by_digit_segment[(d, seg)]
                    if not len(ids):
                        continue
                    gap, weights = self._softmin(sd[ids], SOFTMIN_TAU_M)
                    error = max(gap - TARGET_GAP_M, 0.0)
                    weight = contact_weight * 4.0
                    value += weight * (error / 0.01) ** 2
                    if error > 0:
                        gsd[ids] += (2.0 * weight * error / (0.01 ** 2)) * weights
                gap, weights = self._softmin(sd[contact_indices], SOFTMIN_TAU_M)
                point = np.einsum("n,ni->i", weights, pts[contact_indices])
                point_jac = np.einsum("n,nij->ij", weights, self._point_jac[contact_indices])
                digit_contact_points.append(point)
                digit_contact_jac.append(point_jac)
                wanted = opposition if (d == 0 and opposition is not None) else projected
                if target_valid:
                    delta = point - wanted
                    radius = 0.020 if (d == 0 and opposition is not None) else 0.055
                    excess = max(float(np.linalg.norm(delta)) - radius, 0.0)
                    w = contact_weight * (4.5 if (d == 0 and opposition is not None) else 0.8)
                    value += w * (excess / 0.04) ** 2
                    if excess > 0:
                        gp = (2.0 * w * excess / (0.04 ** 2)) * delta / max(np.linalg.norm(delta), 1e-9)
                        direct_grad += np.einsum("i,nij,n->j", gp, self._point_jac[contact_indices], weights)
                # Surface points are also pulled toward the label's local patch.
                # The cap lets a finger approach the object even from outside the patch.
                if target_valid and (d != 0 or opposition is None):
                    delta = point - projected
                    excess = max(float(np.linalg.norm(delta)) - 0.10, 0.0)
                    w = contact_weight * 0.12
                    value += w * (excess / 0.05) ** 2
                    if excess > 0:
                        gp = (2.0 * w * excess / (0.05 ** 2)) * delta / max(np.linalg.norm(delta), 1e-9)
                        direct_grad += np.einsum("i,nij,n->j", gp, self._point_jac[contact_indices], weights)

            # Keep distinct finger contact regions apart so the hand does not collapse
            # all five digits onto one mesh patch.
            div_w, div_min = 0.10, 0.024
            for a in range(5):
                for b in range(a + 1, 5):
                    delta = digit_contact_points[a] - digit_contact_points[b]
                    dist = float(np.linalg.norm(delta))
                    short = max(div_min - dist, 0.0)
                    if short:
                        value += div_w * (short / div_min) ** 2
                        gp = (-2.0 * div_w * short / (div_min ** 2)) * delta / max(dist, 1e-9)
                        direct_grad += np.einsum("i,ij->j", gp, digit_contact_jac[a])
                        direct_grad -= np.einsum("i,ij->j", gp, digit_contact_jac[b])
            # Approximate non-adjacent finger self-collision from middle, distal,
            # and tip surface samples. Neighboring roots are excluded on purpose.
            for a in range(5):
                for b in range(a + 1, 5):
                    ia, ib = self_ids[a], self_ids[b]
                    if not len(ia) or not len(ib):
                        continue
                    pair_delta = pts[ia, None, :] - pts[None, ib, :]
                    pair_dist = np.linalg.norm(pair_delta, axis=2)
                    ai, bi = np.unravel_index(int(np.argmin(pair_dist)), pair_dist.shape)
                    distance = float(pair_dist[ai, bi])
                    minimum = 0.002
                    short = max(minimum - distance, 0.0)
                    if short:
                        weight = 0.25
                        value += weight * (short / minimum) ** 2
                        gp = (-2.0 * weight * short / (minimum ** 2) *
                              pair_delta[ai, bi] / max(distance, 1e-9))
                        direct_grad += gp @ self._point_jac[ia[ai]]
                        direct_grad -= gp @ self._point_jac[ib[bi]]
            # A mild v149/temporal prior avoids gratuitous joint movement.
            dx = (x - x0) / scale
            dt = (x - prev) / scale
            value += 0.012 * float(np.dot(dx, dx)) + 2.5 * float(np.dot(dt, dt))
            grad_x = np.einsum("n,nj->j", gsd, sd_jac, optimize=True)
            grad_x += direct_grad + 0.024 * dx / scale + 7.0 * dt / scale
            grad_x[closure_indices] += (contact_weight * 2.0 * closure_delta /
                                        scale[closure_indices])
            if has_prev2:
                accel = (x - 2.0 * prev + prev2) / scale
                value += 10.0 * float(np.dot(accel, accel))
                grad_x += 20.0 * accel / scale
            return float(value), grad_x

        # Follow the previous solved pose inside a segment. A new segment
        # starts from the source pose and closes through the flexion prior.
        # The old two-seed search roughly doubled FK/SDF work per frame without
        # a measurable contact-rate gain.
        seed = prev if previous is not None and np.isfinite(previous).all() else x0
        result = minimize(objective, seed, method="L-BFGS-B", jac=True, bounds=self.bounds,
                          options={"maxiter": int(maxiter or self.maxiter), "ftol": 1e-7,
                                   "gtol": 3e-3, "maxls": 12, "maxcor": 8})
        xbest = np.clip(result.x, layout.lower, layout.upper)
        final_pose, object_points, sd, grad, _, uncertain = self._query(
            pose, xbest, exact_band_m=EXACT_SDF_BAND_M)
        layout.apply(final_pose, xbest)
        return {
            "qpos": final_pose,
            "active_angles": xbest,
            "initial_angles": x0,
            "objective": float(objective(xbest)[0]),
            "solver_success": bool(result.success),
            "solver_message": str(result.message),
            "solver_iterations": int(getattr(result, "nit", 0)),
            "target_projection_m": projected,
            "target_normal_object": target_normal,
            "target_valid": target_valid,
            "opposition_target_m": opposition,
            "penetration_depth_m": float(max(0.0, -float(np.min(sd[~surface.palm])))) if np.any(~surface.palm) else 0.0,
            "palm_penetration_depth_m": float(max(0.0, -float(np.min(sd[surface.palm])))) if np.any(surface.palm) else 0.0,
            "sign_uncertain_samples": int(np.sum(uncertain)),
            "signed_distance_m": sd,
            "object_points_m": object_points,
            "surface_normals_object": grad,
        }

    def project_clearance(self, pose: np.ndarray, maxiter: int = 16,
                          tolerance_m: float = 0.0005,
                          previous: np.ndarray | None = None,
                          previous2: np.ndarray | None = None) -> dict[str, Any]:
        """Project a fitted hand out of the object with local distance constraints.

        At each pass, the SDF Jacobian linearizes every currently penetrating
        mesh sample. A small SLSQP quadratic program then finds the least joint
        motion that satisfies those clearance constraints. Re-querying between
        passes handles curvature in both the hand links and object surface.
        """
        from scipy.optimize import minimize

        layout, surface = self.layout, self.surface
        x0 = layout.encode(pose)
        x = x0.copy()
        _, _, _, _, initial_jac, _ = self._query(pose, x)
        movable = np.linalg.norm(initial_jac, axis=1) > 1e-8
        finger_ids = np.flatnonzero(movable)
        if not len(finger_ids):
            final_pose, _, sd, _, _, uncertain = self._query(pose, x)
            return dict(qpos=final_pose, active_angles=np.asarray(x), solver_success=True,
                        solver_message="no movable colliding samples", solver_iterations=0,
                        penetration_depth_m=float(max(0.0, -float(np.min(sd)))),
                        samples_over_tolerance=0,
                        sign_uncertain_samples=int(np.sum(uncertain)))
        scale = np.maximum(layout.upper - layout.lower, 0.2)
        prev = np.clip(np.asarray(previous, dtype=np.float64), layout.lower, layout.upper) if previous is not None else None
        prev2 = np.clip(np.asarray(previous2, dtype=np.float64), layout.lower, layout.upper) if previous2 is not None else None
        total_iterations = 0
        last_success = True
        last_message = "no penetration"
        # Relinearize enough times to carry a dense phalanx sample set through
        # curved object surfaces, while bounding each local solve and the active
        # set so a single frame cannot monopolize a worker.
        max_passes = min(4, max(1, int(maxiter) // 8))
        solve_iterations = min(16, max(8, int(maxiter) // 2))
        max_constraints = 1024
        collision_weight = 1.0e6
        prior_weight = 0.2
        velocity_weight = 8.0
        acceleration_weight = 12.0

        def clearance_score(signed):
            depth = np.maximum(-np.asarray(signed)[finger_ids] - tolerance_m, 0.0)
            if not len(depth):
                return 0.0
            # The max term prevents broad shallow improvements from hiding a
            # smaller number of deep remaining intersections.
            return float(depth @ depth + len(depth) * float(np.max(depth)) ** 2)

        for _ in range(max_passes):
            _, _, sd, _, sd_jac, _ = self._query(
                pose, x, exact_band_m=EXACT_SDF_BAND_M)
            values = sd[finger_ids]
            depth = np.maximum(-values - tolerance_m, 0.0)
            if not len(depth) or float(np.max(depth)) <= 2e-5:
                break
            local_active = np.flatnonzero(depth > 2e-5)
            if len(local_active) > max_constraints:
                local_active = local_active[np.argsort(values[local_active])[:max_constraints]]
            ids = finger_ids[local_active]
            current = x.copy()
            current_sd = sd[ids].copy()
            jac = sd_jac[ids].copy()
            active_depth = depth[local_active]
            max_depth = max(float(np.max(active_depth)), 1e-9)
            weights = 1.0 + 8.0 * (active_depth / max_depth) ** 2

            def objective(candidate):
                predicted = current_sd + jac @ (candidate - current)
                residual = np.maximum(-predicted - tolerance_m, 0.0)
                delta = (candidate - x0) / scale
                value = 0.5 * collision_weight * float(weights @ (residual * residual))
                value += 0.5 * prior_weight * float(delta @ delta)
                gradient = -collision_weight * (jac.T @ (weights * residual))
                gradient += prior_weight * delta / scale
                if prev is not None:
                    velocity = (candidate - prev) / scale
                    value += velocity_weight * float(velocity @ velocity)
                    gradient += 2.0 * velocity_weight * velocity / scale
                    if prev2 is not None:
                        acceleration = (candidate - 2.0 * prev + prev2) / scale
                        value += acceleration_weight * float(acceleration @ acceleration)
                        gradient += 2.0 * acceleration_weight * acceleration / scale
                return value, gradient

            result = minimize(
                objective, current, method="L-BFGS-B", jac=True,
                bounds=self.bounds,
                options={"maxiter": solve_iterations, "ftol": 1e-12,
                         "gtol": 1e-8, "maxls": 24, "maxcor": 12},
            )
            total_iterations += int(getattr(result, "nit", 0))
            last_success = bool(result.success)
            last_message = str(result.message)
            candidate = np.clip(np.asarray(result.x, dtype=np.float64), layout.lower, layout.upper)

            # A linearized step can overshoot on curved surfaces. Keep the
            # best point among progressively shorter steps using actual SDF.
            best = current
            current_score = clearance_score(sd)
            best_score = current_score
            for alpha in (1.0, 0.5, 0.25, 0.125):
                trial = current + alpha * (candidate - current)
                _, _, trial_sd, _, _, _ = self._query(
                    pose, trial, exact_band_m=EXACT_SDF_BAND_M)
                score = clearance_score(trial_sd)
                if score < best_score - 1e-12:
                    best, best_score = trial, score
            if best_score >= current_score - 1e-12:
                break
            x = best

        final_pose, _, sd, _, _, uncertain = self._query(
            pose, x, exact_band_m=EXACT_SDF_BAND_M)
        final_depth = np.maximum(-sd[finger_ids] - tolerance_m, 0.0)
        return dict(qpos=final_pose, active_angles=np.asarray(x),
                    solver_success=last_success,
                    solver_message=last_message,
                    solver_iterations=total_iterations,
                    penetration_depth_m=float(max(0.0, -float(np.min(sd[finger_ids])))),
                    samples_over_tolerance=int(np.sum(final_depth > 0)),
                    sign_uncertain_samples=int(np.sum(uncertain)))


def link_minimum_distances(surface: HandSurface, signed_distance: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return signed and absolute nearest-surface distances per digit/link."""
    signed = np.full((5, 4), np.nan, dtype=np.float32)
    absolute = np.full((5, 4), np.nan, dtype=np.float32)
    for digit in range(5):
        for segment in range(1, 5):
            ids = surface.point_ids_by_digit_segment[(digit, segment)]
            if len(ids):
                vals = np.asarray(signed_distance)[ids]
                signed[digit, segment - 1] = float(np.min(vals))
                absolute[digit, segment - 1] = float(np.min(np.abs(vals)))
    palm_signed = float(np.min(np.asarray(signed_distance)[surface.palm_ids])) if len(surface.palm_ids) else float("nan")
    return signed, absolute, np.asarray(palm_signed, dtype=np.float32)


def opposition_satisfied(surface: HandSurface, points: np.ndarray, signed: np.ndarray,
                         normals: np.ndarray, threshold_m: float = 0.005, sdf=None) -> bool:
    contacts = []
    for d in range(5):
        ids = np.concatenate([surface.point_ids_by_digit_segment[(d, s)] for s in (2, 3, 4)])
        if not len(ids):
            contacts.append(None); continue
        local = int(ids[np.argmin(np.abs(signed[ids]))])
        if abs(float(signed[local])) > threshold_m:
            contacts.append(None); continue
        contacts.append((np.asarray(points[local]), np.asarray(normals[local])))
    thumb = contacts[0]
    if thumb is None:
        return False
    for other in contacts[1:]:
        if other is None:
            continue
        separation = float(np.linalg.norm(thumb[0] - other[0]))
        if separation < 0.02:
            continue
        if float(np.dot(thumb[1], other[1])) <= -0.15:
            return True
        midpoint = 0.5 * (thumb[0] + other[0])
        if sdf is not None and float(sdf.sample(midpoint[None, :])[0][0]) < -0.002:
            return True
    return False


def minimum_interfinger_surface_distance(surface: HandSurface, points: np.ndarray) -> float:
    """Approximate the closest non-adjacent digit surface separation in metres."""
    point_ids = []
    points = np.asarray(points, dtype=np.float64)
    for digit in range(5):
        ids = np.concatenate([surface.point_ids_by_digit_segment[(digit, segment)]
                              for segment in (2, 3, 4)])
        point_ids.append(ids)
    minima = []
    for a in range(5):
        for b in range(a + 1, 5):
            ia, ib = point_ids[a], point_ids[b]
            if len(ia) and len(ib):
                delta = points[ia, None, :] - points[None, ib, :]
                minima.append(float(np.min(np.linalg.norm(delta, axis=2))))
    return min(minima, default=float("inf"))


def jerk_metrics(angles: np.ndarray, fps: float = 50.0) -> dict[str, float | None]:
    q = np.asarray(angles, dtype=np.float64)
    if len(q) < 4:
        return {"mean_rad_s3": None, "p95_abs_rad_s3": None, "max_abs_rad_s3": None}
    jerk = np.diff(q, n=3, axis=0) * (fps ** 3)
    absolute = np.abs(jerk).reshape(-1)
    return {"mean_rad_s3": float(np.mean(absolute)), "p95_abs_rad_s3": float(np.quantile(absolute, 0.95)),
            "max_abs_rad_s3": float(np.max(absolute))}

