"""Planar SE(2) geometry and mesh utilities for skill composition and relay planning."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dexic.paths import object_obj_path


def read(path: str | Path):
    return json.loads(Path(path).read_text())


def save(path: str | Path, data) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def wrap(x: float) -> float:
    return float((x + np.pi) % (2 * np.pi) - np.pi)


def yaw(pose) -> float:
    return float(Rotation.from_quat(pose[3:]).as_euler("xyz")[2])


def rotate(vec, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(vec) @ np.array([[c, s], [-s, c]])


def local(pose, base) -> list[float]:
    return [*rotate(pose[:2] - base[:2], -yaw(base)), wrap(yaw(pose) - yaw(base))]


def mesh(category: str) -> Path:
    return object_obj_path(category)


def vertices(path: str | Path) -> np.ndarray:
    return np.array(
        [line.split()[1:4] for line in Path(path).read_text().splitlines() if line.startswith("v ")],
        dtype=float,
    )


def center(pose, offset) -> np.ndarray:
    return pose[:3] + Rotation.from_quat(pose[3:]).apply(offset)


def obstacle_cost(start, end, obstacles, clearance_m: float = 0.8) -> float:
    """Line-segment clearance penalty against intermediate obstacle positions."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    delta = end - start
    lensq = max(float(delta @ delta), 1e-12)
    penalty = 0.0
    for obs in obstacles:
        obs = np.asarray(obs, dtype=float)
        t = float(np.clip(((obs - start) @ delta) / lensq, 0.0, 1.0))
        nearest = start + t * delta
        penalty += max(0.0, clearance_m - float(np.linalg.norm(nearest - obs)))
    return float(penalty)


def target(initial, root, offset, dist: float, bearing_deg: float, rng) -> list[float]:
    orient = rng.uniform(-np.pi, np.pi)
    return [*(center(initial, offset)[:2] + rotate([dist, 0], yaw(root) + np.deg2rad(bearing_deg))), orient]
