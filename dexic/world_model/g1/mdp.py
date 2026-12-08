"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from .hand_fk import HandFK
from .contact_math import contact_scores
from .full_math import sdf_query, multiscale
from .mimic_targets import action_joint_names
from .robot import G1_JOINT_NAMES

from .dimensions import STATE_DIM, XI_DIM
from .kinematics import G1Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat

OBS_DIM = 29 + 29 + 3 + 3 + 41 + 6 + 18 + 48 + 18
NUM_J = 29

# Table A.1 sensor noise (uniform half-widths), plus the reference-relative orientation
OBS_NOISE = torch.cat(
    (
        torch.full((29,), 0.01),
        torch.full((29,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(41),
        torch.full((6,), 0.05),
        torch.zeros(18), torch.zeros(18),
        torch.full((12,), 0.01), torch.full((12,), 0.5),
        torch.full((12,), 0.01), torch.full((12,), 0.5),
    )
)
# normalization of the obs before the policy (qd and angular velocity are large)
OBS_SCALE = torch.cat(
    (torch.ones(29), torch.full((29,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(41), torch.ones(6), torch.ones(18), torch.ones(18), torch.ones(12), torch.full((12,), 0.1), torch.ones(12), torch.full((12,), 0.1))
)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5 + 2.0) * CONTROL_DT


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
    return torch.cat((p, mat_to_quat(R), v, w, q, qd, S[6], S[7], S[8], S[9], S[10]), -1)


def unflatten_state(x: torch.Tensor):
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:42], x[..., 42:71], x[..., 71:87], x[..., 87:99], x[..., 99:111], x[..., 111:123], x[..., 123:135]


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
            object_features(S), S[7], S[8], S[9], S[10],
        ),
        -1,
    )


INV_DIM = 1 + 6 + 3 + 3 + 29 + 29 + 18 + 48


class MDP:
    def __init__(self, kin: G1Kinematics, motion: MotionLib, default_q: torch.Tensor, cfg: RewardCfg = RewardCfg()):
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        self.obs_noise = OBS_NOISE.to(dev)
        self.obs_scale = OBS_SCALE.to(dev)
        self.contact_variant = int(os.environ.get('CONTACT_VARIANT', '0'))
        self.ref_wrist_idx = [kin.tracked_idx.index(kin.body_names.index(side + '_wrist_yaw_link')) for side in ('left', 'right')]
        self.hand_fk = HandFK('g1') if self.contact_variant else None
        objects = ('floorlamp', 'largebox', 'smallbox', 'tripod', 'woodchair')
        objdir = Path(__file__).resolve().parents[4] / 'weave-vanilla-v197/repos/Weave/data/objects'
        self.contact_surface = torch.tensor(np.stack([np.load(objdir / n / 'surface.npy') for n in objects]), dtype=torch.float32, device=dev) if self.contact_variant else None
        if self.contact_variant == 4:
            sdf_files = [np.load(objdir / n / 'sdf_128.npz') for n in objects]
            self.sdf_grids = torch.tensor(np.stack([x['sdf'] for x in sdf_files]), device=dev)
            self.sdf_centers = torch.tensor(np.stack([x['center'] for x in sdf_files]), device=dev)
            self.sdf_scales = torch.tensor(np.array([x['radius'] * x['grid_bound'] for x in sdf_files]), device=dev)

    def bind_newton_hand(self, model, robot):
        if self.hand_fk is None:
            return
        self.hand_fk.set_newton_geometries(model, list(robot.body_names))
        self.hand_drivers = action_joint_names(G1_JOINT_NAMES)[29:]
        self.hand_followers = [n for n in robot.joint_names if n not in G1_JOINT_NAMES and n not in self.hand_drivers]
        self.wrist_indices = [self.kin.body_names.index(s + '_wrist_yaw_link') for s in ('left', 'right')]
        self.contact_geom_names = [self.hand_fk.newton_geometries[n]['name'] for n in self.motion.contact_signed_names]
        if self.contact_variant in (4, 5):
            refs=[]
            with torch.no_grad():
                for start in range(0,self.motion.num_frames,4096):
                    end=min(start+4096,self.motion.num_frames)
                    angles=dict(zip(self.motion.hand_joint_names,self.motion.hand_q[start:end].unbind(-1)))
                    _, geo=self.hand_fk(self.motion.body_p[start:end,self.ref_wrist_idx,:], self.motion.body_R[start:end,self.ref_wrist_idx,:,:], angles)
                    xyz=torch.stack([geo[n] for n in self.contact_geom_names],-2).reshape(-1,2,6,3)
                    rt=self.motion.obj_R[start:end].transpose(-1,-2)
                    refs.append((rt[:,None,None,:,:] @ (xyz-self.motion.obj_p[start:end,None,None,:]).unsqueeze(-1)).squeeze(-1))
            self.ref_contact_local=torch.cat(refs)

    def contact_reward(self, S, f):
        p, R, v, w, q, qd = S[:6]
        bp, bR, _, _ = self.kin.forward(p, R, v, w, q, qd, all_bodies=True)
        angles = dict(zip(self.hand_drivers + self.hand_followers, torch.cat((S[7], S[9]), -1).unbind(-1)))
        _, geoms = self.hand_fk(bp[..., self.wrist_indices, :], bR[..., self.wrist_indices, :, :], angles)
        pts = torch.stack([geoms[n] for n in self.contact_geom_names], -2).reshape(*p.shape[:-1], 2, 6, 3)
        obj = S[6]
        obj_Rt = quat_to_mat(obj[..., 3:7]).transpose(-1, -2)
        local = (obj_Rt.unsqueeze(-3).unsqueeze(-3) @ (pts - obj[..., None, None, :3]).unsqueeze(-1)).squeeze(-1)
        labels = self.motion.contact_signed[f].reshape(*p.shape[:-1], 2, 6)
        return contact_scores(local, labels, (1, 2, 3, 4, 5), self.contact_surface[self.motion.clip_objects[self.motion.clip_id[f]]])

    def full_distance(self, S, f):
        p, R, v, w, q, qd = S[:6]
        bp, bR, _, _ = self.kin.forward(p, R, v, w, q, qd, all_bodies=True)
        angles = dict(zip(self.hand_drivers + self.hand_followers, torch.cat((S[7], S[9]), -1).unbind(-1)))
        _, geoms = self.hand_fk(bp[...,self.wrist_indices,:], bR[...,self.wrist_indices,:,:], angles)
        pts = torch.stack([geoms[n] for n in self.contact_geom_names],-2).reshape(*p.shape[:-1],2,6,3)
        obj=S[6]; oRt=quat_to_mat(obj[...,3:7]).transpose(-1,-2)
        local=(oRt.unsqueeze(-3).unsqueeze(-3) @ (pts-obj[...,None,None,:3]).unsqueeze(-1)).squeeze(-1)
        ids=self.motion.clip_objects[self.motion.clip_id[f]]
        signed=sdf_query(local, ids, self.sdf_grids, self.sdf_centers, self.sdf_scales)
        labels=self.motion.contact_signed[f].reshape(*p.shape[:-1],2,6)
        far,near,penetration,opposition=multiscale(local, labels, self.contact_surface[ids], signed)
        finger_gate=(labels>0).to(p.dtype)
        finger_pose=(torch.exp(-((local-self.ref_contact_local[f])**2).sum(-1)/0.10**2)*finger_gate).sum((-1,-2))/finger_gate.sum((-1,-2)).clamp_min(1)
        return far,near,penetration,opposition,finger_pose

    def reference_finger_reward(self, S, f):
        p,R,v,w,q,qd=S[:6]
        bp,bR,_,_=self.kin.forward(p,R,v,w,q,qd,all_bodies=True)
        angles=dict(zip(self.hand_drivers+self.hand_followers,torch.cat((S[7],S[9]),-1).unbind(-1)))
        _,geo=self.hand_fk(bp[...,self.wrist_indices,:],bR[...,self.wrist_indices,:,:],angles)
        pts=torch.stack([geo[n] for n in self.contact_geom_names],-2).reshape(*p.shape[:-1],2,6,3)
        obj=S[6]; rt=quat_to_mat(obj[...,3:7]).transpose(-1,-2)
        local=(rt.unsqueeze(-3).unsqueeze(-3)@(pts-obj[...,None,None,:3]).unsqueeze(-1)).squeeze(-1)
        gate=(self.motion.contact_signed[f].reshape(*p.shape[:-1],2,6)>0).to(p.dtype)
        return (torch.exp(-((local-self.ref_contact_local[f])**2).sum(-1)/.1**2)*gate).sum((-1,-2))/gate.sum((-1,-2)).clamp_min(1)

    def follow_reward(self, S, f):
        p, R, v, w, q, qd = S[:6]
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        idx = self.ref_wrist_idx
        wp, wR, wv, ww = bp[..., idx, :], bR[..., idx, :, :], bv[..., idx, :], bw[..., idx, :]
        obj = S[6]; oR = quat_to_mat(obj[..., 3:7]); oRt = oR.transpose(-1, -2)
        local = (oRt.unsqueeze(-3) @ (wp - obj[..., None, :3]).unsqueeze(-1)).squeeze(-1)
        rlocal = (self.motion.obj_R[f].transpose(-1, -2).unsqueeze(-3) @ (self.motion.body_p[f][..., idx, :] - self.motion.obj_p[f][..., None, :]).unsqueeze(-1)).squeeze(-1)
        relative_v = wv - obj[..., None, 7:10] - torch.cross(obj[..., None, 10:13].expand_as(wp), wp-obj[..., None, :3], dim=-1)
        relative_w = ww - obj[..., None, 10:13]
        pose = torch.exp(-((local-rlocal)**2).sum(-1)/0.10**2)
        orientation = torch.exp(-rot_angle_sq(oRt.unsqueeze(-3) @ wR, self.motion.obj_R[f].transpose(-1,-2).unsqueeze(-3) @ self.motion.body_R[f][...,idx,:,:])/0.4**2)
        velocity = torch.exp(-(relative_v**2).sum(-1)/0.4**2)
        angular = torch.exp(-(relative_w**2).sum(-1)/2.0**2)
        gate = (self.motion.contact_signed[f].reshape(*p.shape[:-1],2,6)>0).any(-1).to(p.dtype)
        avg = lambda x: (x*gate).sum(-1)/gate.sum(-1).clamp_min(1)
        return avg(pose), avg(orientation), avg(velocity), avg(angular)

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S[:6]
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1:30]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(Rt @ self.motion.root_R[f])
        ref_hand = (self.motion.obj_R[f].transpose(-1,-2).unsqueeze(-3) @ (self.motion.body_p[f][...,self.ref_wrist_idx,:] - self.motion.obj_p[f][...,None,:]).unsqueeze(-1)).squeeze(-1).flatten(-2)
        ref_hand_rot = mat_to_6d(self.motion.obj_R[f].transpose(-1,-2).unsqueeze(-3) @ self.motion.body_R[f][...,self.ref_wrist_idx,:,:]).flatten(-2)
        return torch.cat((q - self.default_q - dq0, qd, (Rt @ w.unsqueeze(-1)).squeeze(-1), g_b, a_prev, rel, object_features(S), ref_hand, ref_hand_rot, S[7], S[8], S[9], S[10]), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S[:6]
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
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
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        obj = S[6]
        e_op = ((obj[..., :3] - m.obj_p[f]) ** 2).sum(-1)
        e_or = rot_angle_sq(quat_to_mat(obj[..., 3:7]), m.obj_R[f])
        object_track = torch.exp(-e_op / 0.3**2) + torch.exp(-e_or / 0.4**2)
        r = (r_track + object_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if self.contact_variant in (1, 2, 6):
            r_dist, r_opp = self.contact_reward(S, f)
            scale_weight = 4.34 if self.contact_variant == 6 else 2.0
            r = r + scale_weight * CONTROL_DT * (r_dist + (r_opp if self.contact_variant >= 2 else 0.0))
        if self.contact_variant in (3, 4, 5):
            pose, ori, vel, ang = self.follow_reward(S, f)
            follow_scale=2.0 if self.contact_variant == 5 else 1.0
            r = r + follow_scale * CONTROL_DT * (0.5*pose + 0.25*ori + 0.5*vel + 0.25*ang)
        if self.contact_variant == 5:
            finger_pose=self.reference_finger_reward(S,f)
            r=r+CONTROL_DT*finger_pose
        if self.contact_variant == 4:
            far, near, penetration, gated_opp, finger_pose = self.full_distance(S, f)
            scaled_dist, _ = self.contact_reward(S, f)
            r = r + CONTROL_DT * (2*scaled_dist + 0.5*far + 0.5*near + 2.5*gated_opp + 0.5*finger_pose - 20*penetration)
        if terms:
            detail = {
                "track": r_track * CONTROL_DT,
                "object_track": object_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
            if self.contact_variant in (1, 2, 6):
                detail.update(contact_dist=scale_weight * CONTROL_DT * r_dist, contact_opp=scale_weight * CONTROL_DT * r_opp)
            if self.contact_variant in (3, 4, 5):
                detail.update(contact_pose=follow_scale*0.5*CONTROL_DT*pose, contact_ori=follow_scale*0.25*CONTROL_DT*ori, contact_vel=follow_scale*0.5*CONTROL_DT*vel, contact_ang=follow_scale*0.25*CONTROL_DT*ang)
            if self.contact_variant == 5:
                detail.update(contact_fingers=CONTROL_DT*finger_pose)
            if self.contact_variant == 4:
                detail.update(contact_scale=2*CONTROL_DT*scaled_dist, contact_far=0.5*CONTROL_DT*far, contact_near=0.5*CONTROL_DT*near, contact_pen=-20*CONTROL_DT*penetration, contact_gated_opp=2.5*CONTROL_DT*gated_opp, contact_fingers=0.5*CONTROL_DT*finger_pose)
            return r, detail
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
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
        e_body = (Ht.unsqueeze(-3) @ (ref_bp - bp).unsqueeze(-1)).squeeze(-1).flatten(-2)
        e_root = (Ht @ (rp - p).unsqueeze(-1)).squeeze(-1)
        rel = mat_to_6d(R.transpose(-1, -2) @ rR)
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1)


CRITIC_EXTRA = 29 + 14 * 3 + 3 + 6 + XI_DIM


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    return torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:30] / 0.01, xi[..., 30:33] / 0.05), -1)
