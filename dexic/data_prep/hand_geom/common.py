from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/processed/h2dex5-hoi-v1"
ART = ROOT / "artifacts/intermimicgen-hand-v191"
LOCAL = Path(os.environ.get("V191_LOCAL", "/dev/shm/v191"))
ROBOT = ROOT / "artifacts/wbt-fix-v171/robot.xml"
LIMITS = DATA / "assets/robot/h2_dex5/joint_limits.csv"
SIDES = ("left", "right")
_LIFTS = None


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def key(clip_id):
    return hashlib.sha256(clip_id.encode()).hexdigest()[:20]


def json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, default=json_default, allow_nan=False) + "\n")
    os.replace(tmp, path)


def atomic_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def lift_for(clip_id):
    global _LIFTS
    if _LIFTS is None:
        with (DATA / "ref_lift_v171/per_clip_manifest.csv").open() as f:
            _LIFTS = {r["clip_id"]: float(r["root_lift_m"]) for r in csv.DictReader(f)}
    return _LIFTS[clip_id]


def original_path(row):
    p = Path(row["npz_path"])
    return p if p.is_absolute() else DATA / p


def load_original(row):
    source = load_npz(original_path(row))
    if str(source["clip_id"].item()) != row["clip_id"]:
        raise ValueError("original import clip ID mismatch")
    if np.any(source["dex5_left_finger_angles_30hz"]) or np.any(source["dex5_right_finger_angles_30hz"]):
        raise ValueError("original import must have neutral fingers")
    lift = lift_for(row["clip_id"])
    for hz in (30, 50):
        for prefix in ("h2_root_pos", "object_pos"):
            k = f"{prefix}_{hz}hz"
            source[k] = source[k].copy()
            source[k][:, 2] += np.float32(lift)
    source["root_lift_v171_m"] = np.asarray(lift)
    source["v191_lift_already_applied"] = np.asarray(True)
    return source


def contact_mask(source, hz=30):
    names = source["contact_link_names"].astype(str).tolist()
    flags = np.asarray(source[f"contact_flags_{hz}hz"], bool)
    return np.column_stack([flags[:, names.index(f"{s}_palm_pad")] if f"{s}_palm_pad" in names
                            else np.zeros(len(flags), bool) for s in SIDES])


def interpolate(x, n50):
    x = np.asarray(x)
    t30 = np.arange(len(x)) / 30.
    t50 = np.arange(n50) / 50.
    flat = x.reshape(len(x), -1)
    y = np.stack([np.interp(t50, t30, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return y.reshape((n50,) + x.shape[1:])


def sample_nearest(x, n50):
    return np.asarray(x)[np.minimum(np.rint(np.arange(n50)*.6).astype(int), len(x)-1)]


def note(text):
    with (ROOT / "docs/INTERMIMICGEN_HAND_V191.md").open("a") as f:
        f.write(f"\n## {now()} Asia/Shanghai\n\n{text}\n")
