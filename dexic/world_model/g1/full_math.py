"""Piecewise-differentiable SDF interpolation and multiscale contact rewards."""
import torch
import torch.nn.functional as F
from .contact_math import sampled_surface_query

def sdf_query(points, ids, grids, centers, scales):
    # Grids are stored [object,x,y,z]; manually interpolate to avoid expanding
    # a 128^3 grid for every imagined sample.
    ids = ids[..., None, None].expand(points.shape[:-1])
    xyz = ((points-centers[ids])/scales[ids][...,None] + 1) * ((grids.shape[-1]-1)/2)
    xyz = xyz.clamp(0, grids.shape[-1]-1.0001)
    lo=xyz.floor().long(); a=xyz-lo
    result=torch.zeros_like(xyz[...,0])
    for x in (0,1):
        for y in (0,1):
            for z in (0,1):
                result = result + grids[ids,lo[...,0]+x,lo[...,1]+y,lo[...,2]+z] * (a[...,0] if x else 1-a[...,0]) * (a[...,1] if y else 1-a[...,1]) * (a[...,2] if z else 1-a[...,2])
    return result

def multiscale(points, labels, surface, signed):
    nearest, d = sampled_surface_query(points,surface)
    positive=(labels>0).to(d.dtype); negative=(labels<0).to(d.dtype)
    n=(positive+negative).sum((-1,-2)).clamp_min(1)
    signed_label=positive-0.5*negative
    far=(signed_label*torch.exp(-d/0.10)).sum((-1,-2))/n
    near=(signed_label*torch.exp(-d/0.01)).sum((-1,-2))/n
    penetration=(torch.relu(-signed-0.002)*positive).sum((-1,-2))/n
    tip=points[...,1:6,:]-nearest[...,1:6,:]
    u=F.normalize(tip,dim=-1,eps=1e-6)
    opp=(1-(u[...,:1,:]*u[...,1:,:]).sum(-1))/2
    # Both sides of each thumb/finger pair must be near the surface.
    proximity=torch.sigmoid((0.03-d[...,1:6])/0.005)
    pair_gate=proximity[...,:1]*proximity[...,1:]
    hand=(labels[...,1:6]>0).any(-1).to(d.dtype)
    opposition=(opp*pair_gate*hand[...,None]).sum((-1,-2))/(4*hand.sum(-1).clamp_min(1))
    return far,near,penetration,opposition
