#!/usr/bin/env python3
"""Launch DexIC differentiable world-model + SHAC training for Unitree G1-Inspire.

Example:
    python scripts/train_g1.py \\
        --motion_dir data/g1/largebox/motions \\
        --log_dir logs/g1_largebox \\
        --num_envs 128 --seed 41 --headless
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    runpy.run_module("dexic.world_model.g1.train", run_name="__main__")
