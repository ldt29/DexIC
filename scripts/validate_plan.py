#!/usr/bin/env python3
"""Statically validate and dry-run an LLM-authored DexIC skill composition plan.

Example:
    python scripts/validate_plan.py --plan my_plan.py --objects a b c --loop
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dexic.composition import code_plan, loop_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a DexIC Python generator plan.")
    parser.add_argument("--plan", type=Path, required=True, help="Path to generated plan.py")
    parser.add_argument("--objects", nargs="+", required=True, help="Ordered object IDs (e.g. a b c)")
    parser.add_argument("--loop", action="store_true", help="Validate under long-range cyclic walk_cycles contract")
    args = parser.parse_args()

    source = args.plan.read_text()
    mod = loop_plan if args.loop else code_plan
    code_plan.validate(source)
    sequence, commands = mod.dryrun(source, args.objects)
    for i in range(len(commands)):
        mod.dryrun(source, args.objects, fail_at=i)
    print(json.dumps({"status": "accepted", "order": sequence, "num_commands": len(commands)}, indent=2))


if __name__ == "__main__":
    main()
