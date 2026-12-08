"""Verify bitwise forward equivalence and gradient isolation for WorldModel ablations.

Checks the three paired world-model configurations from Paper Supp. Sec. E.1:
  - ``FULL``: coupled robot-finger-object dynamics with full action -> object gradients.
  - ``NO_OBJ_GRAD``: identical forward object predictions, zero policy gradient through object dynamics.
  - ``NO_OBJ_WM``: object state transition head removed (object state held constant during imagination).
"""

from __future__ import annotations

import copy
import torch

from dexic.world_model.h2.mdp import XI_DIM, unflatten_state
from dexic.world_model.h2.networks import OBJ_START, WorldModel


def _grad(value: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    if value.requires_grad:
        (result,) = torch.autograd.grad(value.sum(), action, allow_unused=True, retain_graph=True)
        if result is not None:
            return result
    return torch.zeros_like(action)


def verify_world_model_ablations(seed: int = 410, batch: int = 4, steps: int = 4) -> None:
    torch.manual_seed(seed)
    flat = torch.randn(batch, 167)
    state = unflatten_state(flat)
    xi = torch.randn(batch, XI_DIM)
    actions = [torch.randn(batch, 61, requires_grad=True) for _ in range(steps)]

    full = WorldModel((64, 64), wm_object_grad="FULL")
    torch.nn.init.normal_(full.net[-1].weight, std=0.025)
    cut = copy.deepcopy(full)
    cut.wm_object_grad = "NO_OBJ_GRAD"
    held = WorldModel((64, 64), wm_object_grad="NO_OBJ_WM")
    assert held.net[-1].out_features == full.net[-1].out_features - 16

    normal = stopped = fixed = state
    for index, action in enumerate(actions):
        normal = full.imagine(normal, action, xi)
        stopped = cut.imagine(stopped, action, xi)
        fixed = held.imagine(fixed, action, xi)
        assert all(torch.equal(a, b) for a, b in zip(normal, stopped))
        assert torch.equal(fixed[6], state[6])
        for field, (left, right) in enumerate(zip(normal, stopped)):
            upstream = _grad(left, action)
            downstream = _grad(right, action)
            assert upstream.isfinite().all() and upstream.norm() > 0
            if field == 6:
                assert all(_grad(right, prev).count_nonzero() == 0 for prev in actions[: index + 1])
            else:
                torch.testing.assert_close(upstream, downstream, atol=0, rtol=0)

    for model in (full, cut):
        fitted = model.step(state, actions[0], xi)
        fitted[6].square().sum().backward()
        assert model.net[-1].weight.grad[OBJ_START : OBJ_START + 16].norm() > 0
    for left, right in zip(full.parameters(), cut.parameters()):
        assert torch.equal(left.grad, right.grad)


if __name__ == "__main__":
    verify_world_model_ablations()
    print("PASS: FULL / NO_OBJ_GRAD / NO_OBJ_WM forward & gradient invariants verified.")
