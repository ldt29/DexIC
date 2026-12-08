"""Differentiable contact scores; callers supply hand points in object coordinates.

This module is a standalone prototype, not wired into either training recipe.
"""
import torch


def sampled_surface_query(points, surface):
    """Nearest sampled surface point and unsigned distance, both in object frame.

    points: (..., bodies, 3); surface: (samples, 3). Selection is piecewise
    differentiable with respect to points. Memory grows as bodies * samples.
    """
    # The nearest-sample index is discrete and does not need an autograd graph.
    # Chunk flattened queries so imagination batches do not materialize a
    # [..., bodies, samples, 3] tensor spanning multiple gigabytes.
    flat = points.reshape(-1, 3)
    with torch.no_grad(), torch.autocast(device_type=points.device.type, enabled=False):
        surface_t = surface.float().transpose(0, 1).contiguous()
        surface_sq = (surface.float() * surface.float()).sum(-1)
        indices = []
        for chunk in flat.split(4096):
            chunk = chunk.float()
            squared = (chunk * chunk).sum(-1, keepdim=True) + surface_sq - 2 * (chunk @ surface_t)
            indices.append(squared.argmin(-1))
        index = torch.cat(indices).reshape(points.shape[:-1])
    nearest = surface[index]
    distance = torch.linalg.vector_norm(points - nearest, dim=-1)
    return nearest, distance


def contact_scores(points, labels, tip_indices, surface, sigma=0.015):
    """Mean labelled distance score, and reference-gated opposition per hand.

    points: (..., 2, bodies, 3); labels: (..., 2, bodies), in {-1,0,+1};
    tip_indices: thumb index followed by four other finger tip indices.
    The opposition direction is nearest object surface point to fingertip.
    """
    nearest, distance = sampled_surface_query(points, surface)
    strength = torch.exp(-distance / sigma)
    score = torch.where(labels > 0, strength, torch.where(labels < 0, -0.5 * strength, 0.0))
    count = (labels != 0).sum(dim=(-2, -1)).clamp_min(1)
    dist = score.sum(dim=(-2, -1)) / count
    indices = list(tip_indices)
    displacement = (points - nearest)[..., indices, :]
    direction = torch.nn.functional.normalize(displacement, dim=-1, eps=1e-6)
    opposition = (1 - (direction[..., :1, :] * direction[..., 1:, :]).sum(-1)) / 2
    hand_gate = (labels[..., indices] > 0).any(dim=-1).to(points.dtype)
    opp = (opposition.mean(-1) * hand_gate).sum(-1) / hand_gate.sum(-1).clamp_min(1)
    return dist, opp


def box_surface_query(points, lo, hi):
    """Nearest point on an axis-aligned box surface and unsigned distance.

    Unlike an exterior-only box distance, interior points are projected onto
    their nearest face. The selected face is piecewise differentiable.
    """
    clamped = torch.maximum(torch.minimum(points, hi), lo)
    inside = ((points >= lo) & (points <= hi)).all(dim=-1)
    face_dist = torch.cat((points - lo, hi - points), dim=-1)
    face = face_dist.argmin(dim=-1)
    axis = face.remainder(3)
    boundary = torch.where(face < 3, lo[axis], hi[axis])
    interior_nearest = points.scatter(-1, axis.unsqueeze(-1), boundary.unsqueeze(-1))
    nearest = torch.where(inside.unsqueeze(-1), interior_nearest, clamped)
    return nearest, torch.linalg.vector_norm(points - nearest, dim=-1)
