#!/usr/bin/env python3
"""Launch DexIC differentiable world-model + SHAC training for Unitree H2-Dex5.

Example:
    H2_OBJECT=clothesstand CONTACT_VARIANT=SCALE \\
    python scripts/train_h2.py \\
        --motion_dir data/h2/clothesstand/motions \\
        --log_dir logs/h2_clothesstand_scale \\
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
    runpy.run_module("dexic.world_model.h2.train", run_name="__main__")
