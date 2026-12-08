"""Test-scene physics helpers for the v183 hand optimization layer."""
from __future__ import annotations

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ACTION_CONTRACT_PATH = ROOT / "configs/supermimic_hoi_v147/actions.json"


def add_dex5_coupling_constraints(scene_root: ET.Element) -> dict:
    """Materialize the 16-active/4-coupled action contract in MuJoCo dynamics.

    The source robot MJCF exposes all 20 Dex5 revolute joints but does not
    encode the four passive flexion relations. This adds the documented linear
    relation as equality constraints in v183-owned physical test scenes.
    """
    contract_bytes = ACTION_CONTRACT_PATH.read_bytes()
    contract = json.loads(contract_bytes)
    if os.environ.get("HAND_OPT_V183_COUPLING_EQUALITY", "1") == "0":
        return {"action_contract_path": str(ACTION_CONTRACT_PATH.relative_to(ROOT)),
                "action_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
                "couplings": [], "joint_count": len(contract.get("couplings", [])),
                "mode": "external_projection_only"}
    equality = scene_root.find("equality")
    if equality is None:
        equality = ET.SubElement(scene_root, "equality")
    existing = {node.get("name") for node in equality}
    added = []
    for coupling in contract.get("couplings", []):
        passive = str(coupling["passive"])
        active = str(coupling["active"])
        name = "v183_coupling_" + passive
        if name in existing:
            continue
        ET.SubElement(equality, "joint", {
            "name": name,
            "joint1": passive,
            "joint2": active,
            "polycoef": f"0 {float(coupling['ratio']):.16g} 0 0 0",
            "solref": "0.01 1",
            "solimp": "0.99 0.999 0.001 0.5 2",
        })
        added.append({"name": name, "passive": passive, "active": active,
                      "ratio": float(coupling["ratio"])})
    return {"action_contract_path": str(ACTION_CONTRACT_PATH.relative_to(ROOT)),
            "action_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
            "couplings": added,
            "joint_count": len(contract.get("couplings", [])),
            "mode": "mujoco_joint_equalities"}
