#!/usr/bin/env python3
"""Extract a repeatable SE(2) gait cycle from a walking reference NPZ on CPU.

Example:
    python scripts/extract_cycle.py --input data/walk_ref.npz --cycles 20 --output out_cycle.json
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    runpy.run_module("dexic.cyclic.cyclic_ref", run_name="__main__")
