"""Centralized asset, dataset, and checkpoint path resolution for DexIC.

All external asset paths can be overridden via environment variables so that
no machine-specific paths are hardcoded in the source tree.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]


def assets_dir() -> Path:
    return Path(os.environ.get("DEXIC_ASSETS_DIR", str(REPO_ROOT / "assets")))


def data_dir() -> Path:
    return Path(os.environ.get("DEXIC_DATA_DIR", str(REPO_ROOT / "data")))


def objects_dir() -> Path:
    return Path(os.environ.get("DEXIC_OBJECTS_DIR", str(assets_dir() / "objects")))


def h2_assets_dir() -> Path:
    return Path(os.environ.get("DEXIC_H2_ASSETS_DIR", str(assets_dir() / "h2_dex5")))


def g1_assets_dir() -> Path:
    return Path(os.environ.get("DEXIC_G1_ASSETS_DIR", str(assets_dir() / "g1_inspire")))


def h2_pd_gains_path() -> Path:
    return Path(os.environ.get("DEXIC_H2_PD_GAINS", str(h2_assets_dir() / "pd_gains.json")))


def h2_foot_vertices_path(side: str) -> Path:
    return Path(
        os.environ.get(
            f"DEXIC_H2_{side.upper()}_FOOT_VERTICES",
            str(h2_assets_dir() / f"{side}_foot_vertices.npy"),
        )
    )


def h2_mjcf_path() -> Path:
    return Path(os.environ.get("DEXIC_H2_MJCF", str(h2_assets_dir() / "movable.xml")))


def h2_usd_path(self_collision: bool = False) -> Path:
    if self_collision or os.environ.get("DEXIC_ENABLE_SELF_COLLISION", "0") == "1":
        return Path(
            os.environ.get(
                "DEXIC_H2_SELFCOL_USD",
                str(h2_assets_dir() / "movable_selfcol.usda"),
            )
        )
    return Path(os.environ.get("DEXIC_H2_USD", str(h2_assets_dir() / "movable.usda")))


def g1_mjcf_path() -> Path:
    return Path(os.environ.get("DEXIC_G1_MJCF", str(g1_assets_dir() / "inspire.xml")))


def g1_usd_path() -> Path:
    return Path(os.environ.get("DEXIC_G1_USD", str(g1_assets_dir() / "inspire.usda")))


def object_usd_path(category: str) -> Path:
    env_key = f"DEXIC_OBJECT_{category.upper()}_USD"
    if env_key in os.environ:
        return Path(os.environ[env_key])
    return objects_dir() / category / f"{category}.usd"


def object_obj_path(category: str) -> Path:
    return objects_dir() / category / f"{category}.obj"


def h2_object_asset(category: str, kind: str) -> Path:
    """Resolve H2 prepared object asset files (usd, obb, surface, manifest, sdf)."""
    env_map = {
        "usd": "H2_OBJECT_USD",
        "obb": "H2_OBJECT_OBB",
        "surface": "H2_OBJECT_SURFACE",
        "manifest": "H2_OBJECT_MANIFEST",
        "sdf": "H2_OBJECT_SDF",
    }
    if kind in env_map and env_map[kind] in os.environ:
        return Path(os.environ[env_map[kind]])
    base = objects_dir() / category
    defaults = {
        "usd": base / "asset.usda",
        "obb": base / "obb.npz",
        "surface": base / "surface.npy",
        "manifest": base / "manifest.json",
        "sdf": base / "collision_sdf.npz",
    }
    return defaults[kind]
