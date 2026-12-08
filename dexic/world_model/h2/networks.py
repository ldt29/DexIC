"""World model, policy (motion encoder + shared decoder), and critic (paper Table A.4)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .mdp import INV_DIM, NUM_J, XI_DIM, invariant_features
from .rotations import so3_exp, yaw_mat


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.mean += delta * n / tot
        self.var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


WM_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J + 16 + 16
OBJ_START = 12 + 2 * NUM_J


def without_object(values):
    return torch.cat((values[..., :OBJ_START], values[..., OBJ_START + 16:]), -1)

# bf16 autocast for MLP matmuls only (state integration, FK, rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments."""

    def __init__(self, hidden=(2048, 2048, 2048), wm_object_grad="FULL"):
        super().__init__()
        if wm_object_grad not in ("FULL", "NO_OBJ_GRAD", "NO_OBJ_WM"):
            raise ValueError(wm_object_grad)
        self.wm_object_grad = wm_object_grad
        self.in_dim = INV_DIM + NUM_J + XI_DIM
        self.net = mlp(self.in_dim, list(hidden), WM_OUT, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if wm_object_grad == "NO_OBJ_WM":
            head = self.net[-1]
            head.weight = nn.Parameter(without_object(head.weight.detach().T).T.contiguous())
            head.bias = nn.Parameter(without_object(head.bias.detach()))
            head.out_features -= 16
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.net[-1].out_features, eps=1e-4)

    def modeled(self, values):
        return without_object(values) if self.wm_object_grad == "NO_OBJ_WM" else values

    def imagine(self, state, action, xi_n):
        predicted = self.step(state, action, xi_n)
        if self.wm_object_grad == "NO_OBJ_GRAD":
            return (*predicted[:6], predicted[6].detach(), *predicted[7:])
        return predicted

    def inputs(self, S, a, xi_n):
        return torch.cat((invariant_features(S), a, xi_n), -1)

    @staticmethod
    def targets(S, S1):
        """Frame-local increments from S to S1 (the regression targets)."""
        from .rotations import so3_log

        p, R, v, w, q, qd = S[:6]
        p1, R1, v1, w1, q1, qd1 = S1[:6]
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ R1),
                (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                q1 - q,
                qd1 - qd,
                S1[6] - S[6], S1[7] - S[7], S1[8] - S[8],
            ),
            -1,
        )

    def step(self, S, a, xi_n):
        p, R, v, w, q, qd = S[:6]
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, xi_n)))
        d = y * self.out_norm.std() + self.out_norm.mean
        if self.wm_object_grad == "NO_OBJ_WM":
            d = torch.cat((d[..., :OBJ_START], torch.zeros_like(S[6]), d[..., OBJ_START:]), -1)
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd, dobj, dfq, dfqd = d.split((3, 3, 3, 3, NUM_J, NUM_J, 16, 8, 8), -1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        o = S[6] + dobj
        oq = torch.nn.functional.normalize(o[..., 3:7], dim=-1, eps=1e-8)
        o = torch.cat((o[..., :3], oq, o[..., 7:13], o[..., 13:15].clamp(0, 1), o[..., 15:16]), -1)
        if self.wm_object_grad == "NO_OBJ_WM":
            o = S[6]
        return (p1, R1, v1, w1, q + dq, qd + dqd, o, S[7] + dfq, S[8] + dfqd)

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local state error components (same layout as ``targets``)."""
        from .rotations import so3_log

        p, R, v, w, q, qd = S[:6]
        ph, Rh, vh, wh, qh, qdh = S_hat[:6]
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ Rh),
                (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1),
                qh - q,
                qdh - qd,
                S_hat[6] - S[6], S_hat[7] - S[7], S_hat[8] - S[8],
            ),
            -1,
        )


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in R^32 bounded by tanh."""

    def __init__(self, obs_dim: int, goal_dim: int, hist: int = 10, z_dim: int = 32):
        super().__init__()
        self.hist = hist
        self.enc = mlp(goal_dim, [2048, 1024, 512, 256], z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, [2048, 1024, 512, 256], NUM_J)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last."""
        z = torch.tanh(torch.nn.functional.layer_norm(run_mlp(self.enc, self.goal_norm(goal)), (self.enc[-1].out_features,)))
        o = self.obs_norm(obs_hist).flatten(-2)
        return run_mlp(self.dec, torch.cat((z, o), -1))


class Critic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = mlp(in_dim, [256, 128], 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x):
        return run_mlp(self.net, self.norm(x)).squeeze(-1)
