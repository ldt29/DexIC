"""Unit tests for DexIC static AST plan validation and bounded coroutine execution."""

from __future__ import annotations

import unittest

from dexic.composition import code_plan, loop_plan


class TestCodePlanValidator(unittest.TestCase):
    def test_valid_reordered_plan_passes_dryrun(self):
        source = (
            "def plan(api):\n"
            "    api.order(['a', 'c', 'b', 'd'])\n"
            "    for obj in ['a', 'c', 'b']:\n"
            "        if not (yield api.skill('box_cycle', obj, 'A_' + obj)):\n"
            "            return\n"
        )
        # Note: string concatenation (BinOp) is intentionally forbidden by the strict AST whitelist!
        with self.assertRaises(code_plan.InvalidPlan):
            code_plan.validate(source)

        valid_source = (
            "def plan(api):\n"
            "    api.order(['a', 'c', 'b', 'd'])\n"
            "    if not (yield api.skill('box_cycle', 'a', 'A_a')): return\n"
            "    if not (yield api.skill('box_cycle', 'c', 'A_c')): return\n"
            "    if not (yield api.skill('box_cycle', 'b', 'A_b')): return\n"
            "    if not (yield api.skill('stand_cycle', 'd', 'B_d')): return\n"
        )
        # Use base code_plan.API (loop_plan overrides G.API at module import time)
        code_plan.validate(valid_source)
        orig_api = code_plan.API
        orig_dryrun = code_plan.dryrun
        try:
            # Verify loop_plan long-range contract with walk_cycles + microstep
            loop_source = (
                "def plan(api):\n"
                "    api.order(['a', 'b', 'c'])\n"
                "    if not (yield api.walk_cycles(api.cycles('a'), api.heading('a'))):\n"
                "        if not (yield api.microstep()): return\n"
                "    if not (yield api.skill('box_cycle', 'a', 'A_a')): return\n"
                "    if not (yield api.walk_cycles(api.cycles('b'), api.heading('b'))):\n"
                "        if not (yield api.microstep()): return\n"
                "    if not (yield api.skill('box_cycle', 'b', 'A_b')): return\n"
                "    if not (yield api.walk_cycles(api.cycles('c'), api.heading('c'))):\n"
                "        if not (yield api.microstep()): return\n"
                "    if not (yield api.skill('stand_cycle', 'c', 'B_c')): return\n"
            )
            seq, cmds = loop_plan.dryrun(loop_source, ["a", "b", "c"])
            self.assertEqual(seq, ["a", "b", "c"])
            self.assertEqual(len(cmds), 6)
            for fail_idx in range(len(cmds)):
                loop_plan.dryrun(loop_source, ["a", "b", "c"], fail_at=fail_idx)
        finally:
            code_plan.API = orig_api
            code_plan.dryrun = orig_dryrun

    def test_rejects_imports_reflection_and_unbounded_loops(self):
        forbidden_programs = [
            "import os\ndef plan(api):\n    yield api.skill('box_cycle', 'a', 'A_a')\n",
            "def plan(api):\n    while True:\n        yield api.skill('box_cycle', 'a', 'A_a')\n",
            "def plan(api):\n    x = eval('1+1')\n    yield api.skill('box_cycle', 'a', 'A_a')\n",
            "def plan(api):\n    api.__class__\n    yield api.skill('box_cycle', 'a', 'A_a')\n",
            "def plan(api):\n    open('/etc/passwd')\n    yield api.skill('box_cycle', 'a', 'A_a')\n",
        ]
        for prog in forbidden_programs:
            with self.assertRaises(code_plan.InvalidPlan):
                code_plan.validate(prog)


if __name__ == "__main__":
    unittest.main()
