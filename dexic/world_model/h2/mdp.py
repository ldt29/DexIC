"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import numpy as np
from pathlib import Path

from .dimensions import STATE_DIM, XI_DIM
from .hand_fk import HandFK
from .contact_math import box_surface_query, sampled_surface_query
from .robot import FINGER_NAMES, FOLLOWERS
import os
import sys
import json
from dexic.paths import h2_foot_vertices_path, h2_object_asset
from .full_math import sdf_query
from .kinematics import G1Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat

OBS_DIM = 61 + 61 + 3 + 3 + 61 + 6 + 18 + 16 + 18
NUM_J = 61

# Table A.1 sensor noise (uniform half-widths), plus the reference-relative orientation
OBS_NOISE = torch.cat(
    (
        torch.full((61,), 0.01),
        torch.full((61,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(61),
        torch.full((6,), 0.05),
        torch.zeros(18), torch.zeros(18),
        torch.full((8,), 0.01), torch.full((8,), 0.5),
    )
)
# normalization of the obs before the policy (qd and angular velocity are large)
OBS_SCALE = torch.cat(
    (torch.ones(61), torch.full((61,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(61), torch.ones(6), torch.ones(18), torch.ones(18), torch.ones(8), torch.full((8,), 0.1))
)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5 + 2.0 + 3.0) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S[:6]
    return torch.cat((p, mat_to_quat(R), v, w, q, qd, S[6], S[7], S[8]), -1)


def unflatten_state(x: torch.Tensor):
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:74], x[..., 74:135], x[..., 135:151], x[..., 151:159], x[..., 159:167]


def object_features(S) -> torch.Tensor:
    p, R, _, _, _, _ = S[:6]
    obj = S[6]
    Ht = yaw_mat(R).transpose(-1, -2)
    op = (Ht @ (obj[..., :3] - p).unsqueeze(-1)).squeeze(-1)
    oR = mat_to_6d(Ht @ quat_to_mat(obj[..., 3:7]))
    ov = (Ht @ obj[..., 7:10].unsqueeze(-1)).squeeze(-1)
    ow = (Ht @ obj[..., 10:13].unsqueeze(-1)).squeeze(-1)
    return torch.cat((op, oR, ov, ow, obj[..., 13:16]), -1)


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S[:6]
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
            object_features(S), S[7], S[8],
        ),
        -1,
    )


INV_DIM = 1 + 6 + 3 + 3 + 61 + 61 + 18 + 16


class MDP:
    def __init__(self, kin: G1Kinematics, motion: MotionLib, default_q: torch.Tensor, cfg: RewardCfg = RewardCfg()):
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        self.foot_idx = [kin.tracked_idx.index(kin.body_names.index(n)) for n in ("left_ankle_pitch_link", "right_ankle_pitch_link")]
        self.foot_vertices = torch.tensor(np.stack([np.load(h2_foot_vertices_path(side))[:128] for side in ("left", "right")]), dtype=torch.float32, device=dev)
        _cat = os.environ.get('H2_OBJECT', 'largebox')
        geometry = json.loads(h2_object_asset(_cat, 'manifest').read_text())[_cat]
        self.box_lo = torch.tensor(geometry['source_bounds_m'][0], device=dev)
        self.box_hi = torch.tensor(geometry['source_bounds_m'][1], device=dev)
        self.object_surface = torch.tensor(np.load(h2_object_asset(_cat, 'surface')), dtype=torch.float32, device=dev)
        self.hand_fk = HandFK('h2')
        self.follower_names = list(FOLLOWERS)
        self.wrist_idx = [kin.tracked_idx.index(kin.body_names.index(n)) for n in ('left_wrist_yaw_link', 'right_wrist_yaw_link')]
        self.contact_variant = os.environ.get('CONTACT_VARIANT', 'V2')
        if self.contact_variant == 'FULL':
            grid=np.load(h2_object_asset(_cat, 'sdf'))
            self.h2_sdf=torch.tensor(grid['sdf'],device=dev)[None]
            self.h2_sdf_center=torch.tensor(grid['center'],device=dev)[None]
            self.h2_sdf_scale=torch.tensor([float(grid['scale'])],device=dev)
            self.ref_hand_local=None
        obb = np.load(Path(os.environ["H2_OBJECT_OBB"]))
        self.box_rotation = torch.tensor(obb["rotation"], dtype=torch.float32, device=dev)
        self.box_translation = torch.tensor(obb["translation"], dtype=torch.float32, device=dev)
        self.box_half = torch.tensor(obb["half"], dtype=torch.float32, device=dev)
        self.obs_noise = OBS_NOISE.to(dev)
        self.obs_scale = OBS_SCALE.to(dev)

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S[:6]
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1:30]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(Rt @ self.motion.root_R[f])
        ref_hand = (self.motion.obj_R[f].transpose(-1,-2).unsqueeze(-3) @ (self.motion.body_p[f][...,self.wrist_idx,:] - self.motion.obj_p[f][...,None,:]).unsqueeze(-1)).squeeze(-1).flatten(-2)
        ref_hand_rot = mat_to_6d(self.motion.obj_R[f].transpose(-1,-2).unsqueeze(-3) @ self.motion.body_R[f][...,self.wrist_idx,:,:]).flatten(-2)
        return torch.cat((q - torch.cat((self.default_q + dq0, torch.zeros_like(q[..., 29:])), -1), qd, (Rt @ w.unsqueeze(-1)).squeeze(-1), g_b, a_prev, rel, object_features(S), ref_hand, ref_hand_rot, S[7], S[8]), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S[:6]
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q[..., :29], qd[..., :29])
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
        ref_bR = dR.unsqueeze(-3) @ m.body_R[f]
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
        e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        r_rate = ((a[..., :29] - a_prev[..., :29]) ** 2).sum(-1)
        finger_rate = ((a[..., 29:] - a_prev[..., 29:]) ** 2).sum(-1)
        finger_track = torch.exp(-((q[..., 29:] - m.finger_q[f]) ** 2).mean(-1) / 0.35**2)
        r_lim = (torch.relu(q[..., :29] - self.soft_hi) + torch.relu(self.soft_lo - q[..., :29])).sum(-1)
        obj = S[6]
        e_op = ((obj[..., :3] - m.obj_p[f]) ** 2).sum(-1)
        e_or = rot_angle_sq(quat_to_mat(obj[..., 3:7]), m.obj_R[f])
        object_track = torch.exp(-e_op / 0.3**2) + torch.exp(-e_or / 0.4**2)
        fp, fR = bp[..., self.foot_idx, :], bR[..., self.foot_idx, :, :]
        world = fp.unsqueeze(-2) + (fR.unsqueeze(-3) @ self.foot_vertices.unsqueeze(-1)).squeeze(-1)
        oR = quat_to_mat(obj[..., 3:7])
        local = (oR.transpose(-1,-2).unsqueeze(-3).unsqueeze(-3) @ (world - obj[..., None, None, :3]).unsqueeze(-1)).squeeze(-1)
        box_local = local @ self.box_rotation.T + self.box_translation
        d = (box_local.abs() - self.box_half).clamp_min(0).norm(dim=-1).amin(dim=-1)
        foot_object = 1.5 * (m.obj_contact[f] * torch.exp(-d / 0.08)).sum(-1)
        # Height-gated surrogate for R1 contact-gated upright; force terms unavailable to differentiable model.
        ground = (fp[..., 2] < 0.16).float()
        tilt = fR[..., 2, :2].norm(dim=-1)
        foot_upright = ((1-torch.exp(-tilt/0.4))*ground).mean(-1)
        foot_close = (0.12-(fp[..., 0, :2]-fp[..., 1, :2]).norm(dim=-1)).clamp_min(0)
        wrist_p, wrist_R = bp[..., self.wrist_idx, :], bR[..., self.wrist_idx, :, :]
        angles = dict(zip(FINGER_NAMES, q[..., 29:].unbind(-1)))
        angles.update(zip(self.follower_names, S[7].unbind(-1)))
        bodies, geoms = self.hand_fk(wrist_p, wrist_R, angles)
        # One collision centre per phalanx plus the palm, using Newton-local offsets.
        hand_points = []
        for side in ('left', 'right'):
            names = self.hand_body_names[side]
            hand_points.append(torch.stack([geoms[n] for n in names], -2))
        points = torch.stack(hand_points, -3)
        local_hand = (oR.transpose(-1,-2).unsqueeze(-3).unsqueeze(-3) @ (points-obj[...,None,None,:3]).unsqueeze(-1)).squeeze(-1)
        nearest, dist = sampled_surface_query(local_hand, self.object_surface)
        gate = m.hand_contact_ref[f].to(dist.dtype)
        r_dist = (torch.exp(-dist/0.015).mean(-1)*gate).sum(-1)/gate.sum(-1).clamp_min(1)
        u = torch.nn.functional.normalize((local_hand-nearest)[..., self.tip_indices, :], dim=-1, eps=1e-6)
        opposition = (1-(u[...,:1,:]*u[...,1:,:]).sum(-1))/2
        r_opp = (opposition.mean(-1)*gate).sum(-1)/gate.sum(-1).clamp_min(1)
        contact = (2*r_dist if self.contact_variant in ('V1', 'V2') else torch.zeros_like(r_dist)) + (2*r_opp if self.contact_variant == 'V2' else 0)
        if self.contact_variant == 'SCALE':
            contact=float(os.environ.get('CONTACT_SCALE_WEIGHT','4.34'))*(r_dist+r_opp)
        if self.contact_variant == 'SCALE_DIST':
            contact=4.34*r_dist
        r_pose = r_ori = r_vel = r_ang = torch.zeros_like(r_dist)
        if self.contact_variant in ('FOLLOW','FULL'):
            local_wrist=(oR.transpose(-1,-2).unsqueeze(-3) @ (wrist_p-obj[...,None,:3]).unsqueeze(-1)).squeeze(-1)
            ref_R=m.obj_R[f]; ref_wrist=m.body_p[f][...,self.wrist_idx,:]
            ref_local=(ref_R.transpose(-1,-2).unsqueeze(-3) @ (ref_wrist-m.obj_p[f][...,None,:]).unsqueeze(-1)).squeeze(-1)
            rel_v=bv[...,self.wrist_idx,:]-obj[...,None,7:10]-torch.cross(obj[...,None,10:13].expand_as(wrist_p),wrist_p-obj[...,None,:3],dim=-1)
            rel_w=bw[...,self.wrist_idx,:]-obj[...,None,10:13]
            avg=lambda x:(x*gate).sum(-1)/gate.sum(-1).clamp_min(1)
            r_pose=avg(torch.exp(-((local_wrist-ref_local)**2).sum(-1)/0.10**2))
            r_ori=avg(torch.exp(-rot_angle_sq(oR.transpose(-1,-2).unsqueeze(-3)@wrist_R,ref_R.transpose(-1,-2).unsqueeze(-3)@m.body_R[f][...,self.wrist_idx,:,:])/0.4**2))
            r_vel=avg(torch.exp(-(rel_v**2).sum(-1)/0.4**2))
            r_ang=avg(torch.exp(-(rel_w**2).sum(-1)/2.0**2))
            contact=0.5*r_pose+0.25*r_ori+0.5*r_vel+0.25*r_ang
        r_far=r_near=r_pen=r_gated_opp=r_fingers=torch.zeros_like(r_dist)
        if self.contact_variant == 'FULL':
            if self.ref_hand_local is None:
                refs=[]
                with torch.no_grad():
                    for start in range(0,m.num_frames,4096):
                        end=min(start+4096,m.num_frames)
                        ra=dict(zip(FINGER_NAMES,m.finger_q[start:end].unbind(-1)))
                        ra.update(zip(self.follower_names,m.follower_q[start:end].unbind(-1)))
                        _, rg=self.hand_fk(m.body_p[start:end,self.wrist_idx,:],m.body_R[start:end,self.wrist_idx,:,:],ra)
                        rp=torch.stack([torch.stack([rg[n] for n in self.hand_body_names[side]],-2) for side in ('left','right')],-3)
                        rt=m.obj_R[start:end].transpose(-1,-2)
                        refs.append((rt[:,None,None,:,:] @ (rp-m.obj_p[start:end,None,None,:]).unsqueeze(-1)).squeeze(-1))
                self.ref_hand_local=torch.cat(refs)
            r_far=avg(torch.exp(-dist/.10).mean(-1));r_near=avg(torch.exp(-dist/.01).mean(-1))
            sd=sdf_query(local_hand,torch.zeros_like(f),self.h2_sdf,self.h2_sdf_center,self.h2_sdf_scale)
            r_pen=avg(torch.relu(-sd-.002).mean(-1))
            proximity=torch.sigmoid((.03-dist[...,self.tip_indices])/.005)
            r_gated_opp=avg((opposition*proximity[...,:1]*proximity[...,1:]).mean(-1))
            r_fingers=avg(torch.exp(-((local_hand-self.ref_hand_local[f])**2).sum(-1)/.10**2).mean(-1))
            contact=contact+2*r_dist+.5*r_far+.5*r_near+2.5*r_gated_opp+.5*r_fingers-20*r_pen
        r = (r_track + object_track + foot_object + contact - 4*foot_upright - 8*foot_close + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if terms:
            return r, {
                "contact_total": contact * CONTROL_DT, "contact_dist": r_dist * CONTROL_DT, "contact_opp": r_opp * CONTROL_DT,
                "contact_far": .5*r_far*CONTROL_DT, "contact_near": .5*r_near*CONTROL_DT, "contact_pen": -20*r_pen*CONTROL_DT, "contact_gated_opp": 2.5*r_gated_opp*CONTROL_DT, "contact_fingers": .5*r_fingers*CONTROL_DT,
                "contact_pose": .5*r_pose*CONTROL_DT, "contact_ori": .25*r_ori*CONTROL_DT, "contact_vel": .5*r_vel*CONTROL_DT, "contact_ang": .25*r_ang*CONTROL_DT,
                "track": r_track * CONTROL_DT,
                "object_track": object_track * CONTROL_DT,
                "foot_object": foot_object * CONTROL_DT,
                "foot_upright": foot_upright,
                "foot_close": foot_close,
                "foot_box_distance": d,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "finger_rate": finger_rate, "finger_track": finger_track,
                "joint_limit": r_lim,
            }
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        e_obj = torch.linalg.vector_norm(S[6][..., :3] - self.motion.obj_p[f], dim=-1)
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt) | (e_obj > 0.25)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        e_obj = torch.linalg.vector_norm(S[6][..., :3] - self.motion.obj_p[f], dim=-1)
        alive = alive * (1 - torch.sigmoid((e_obj - 0.25) / 0.02))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S[:6]
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q[..., :29], qd[..., :29])[0]
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
        e_body = (Ht.unsqueeze(-3) @ (ref_bp - bp).unsqueeze(-1)).squeeze(-1).flatten(-2)
        e_root = (Ht @ (rp - p).unsqueeze(-1)).squeeze(-1)
        rel = mat_to_6d(R.transpose(-1, -2) @ rR)
        return torch.cat((invariant_features(S), torch.cat((m.q[f] - q[..., :29], m.finger_q[f] - q[..., 29:]), -1), e_body, e_root, rel, xi), -1)


CRITIC_EXTRA = 61 + 14 * 3 + 3 + 6 + XI_DIM


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    return torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:30] / 0.01, xi[..., 30:33] / 0.05), -1)
