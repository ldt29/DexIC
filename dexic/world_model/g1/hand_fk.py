"""Differentiable articulated hand FK from compiled MJCF, rooted at wrist link frames.

Inputs are wrist link world poses and named measured joint angles.  Followers may
be passed explicitly, or reconstructed using the simulator's position-target
ratios.  The latter is an approximation for dynamically driven followers.
"""
from pathlib import Path
import mujoco
import numpy as np
import torch

from dexic.paths import g1_mjcf_path, h2_mjcf_path, h2_pd_gains_path

ASSETS = {
    'g1': g1_mjcf_path(),
    'h2': h2_mjcf_path(),
}


def quat_matrix(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(q.shape[:-1] + (3, 3))


def axis_rotation(axis, angle):
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack((zero,-z,y,z,zero,-x,-y,x,zero), -1).reshape(3,3)
    eye = torch.eye(3, device=angle.device, dtype=angle.dtype)
    return eye + torch.sin(angle)[...,None,None]*k + (1-torch.cos(angle))[...,None,None]*(k@k)


class HandFK:
    def __init__(self, robot):
        self.robot = robot
        self.model = m = mujoco.MjModel.from_xml_path(str(ASSETS[robot]))
        wrists = [m.body(f'{s}_wrist_yaw_link').id for s in ('left', 'right')]
        self.entries = []
        self.geom_entries = []
        hand_ids = set(wrists)
        side_by_id = dict(zip(wrists, range(2)))
        for b in range(1, m.nbody):
            parent = int(m.body_parentid[b])
            if b in hand_ids or parent not in hand_ids:
                continue
            hand_ids.add(b)
            side_by_id[b] = side_by_id[parent]
            count = int(m.body_jntnum[b])
            if count > 1:
                raise ValueError(f'multiple joints in {m.body(b).name}')
            jid = int(m.body_jntadr[b]) if count else None
            if jid is not None and m.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f'non-hinge joint in {m.body(b).name}')
            self.entries.append((b,parent,side_by_id[b],m.body(b).name,
                None if jid is None else m.joint(jid).name,
                m.body_pos[b].copy(),m.body_quat[b].copy(),
                None if jid is None else m.jnt_axis[jid].copy(),
                None if jid is None else m.jnt_pos[jid].copy(),
                0. if jid is None else float(m.qpos0[m.jnt_qposadr[jid]])))
        self.wrists = wrists
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b in hand_ids and b not in wrists and (m.geom_contype[g] or m.geom_conaffinity[g]):
                self.geom_entries.append((g,b,m.geom(g).name or f'geom_{g}',m.geom_pos[g].copy()))
        self.joint_names = [e[4] for e in self.entries if e[4] is not None]

    def set_newton_geometries(self, model, body_names):
        """Use collision poses from the initialized Newton MuJoCo model."""
        geom_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '' for i in range(model.ngeom)]
        hand_names = {entry[3] for entry in self.entries}
        mapped = []
        metadata = {}
        for g, b, name, _ in self.geom_entries:
            body_name = self.model.body(b).name
            matches = [i for i, path in enumerate(geom_names)
                       if [x for x in path.split('/') if x in body_names and x in hand_names][-1:] == [body_name]]
            if len(matches) != 1:
                raise ValueError(f'expected one Newton geometry for {body_name}: {matches}')
            idx = matches[0]
            mapped.append((g, b, name, model.geom_pos[idx].copy()))
            metadata[body_name] = {'index': idx, 'name': name, 'pos': model.geom_pos[idx].copy(),
                                   'quat': model.geom_quat[idx].copy(), 'type': int(model.geom_type[idx]),
                                   'size': model.geom_size[idx].copy()}
        self.geom_entries = mapped
        self.newton_geometries = metadata

    def __call__(self, wrist_p, wrist_R, joint_angles):
        """Returns named body origins and collision-geom centres in world coordinates.

        wrist_p: (...,2,3); wrist_R: (...,2,3,3); joint_angles: dict of (...,) tensors.
        """
        p = {b: wrist_p[...,i,:] for i,b in enumerate(self.wrists)}
        R = {b: wrist_R[...,i,:,:] for i,b in enumerate(self.wrists)}
        cv = lambda x: torch.as_tensor(x, dtype=wrist_p.dtype, device=wrist_p.device)
        for b, par, side, name, joint, off, quat, axis, pivot, ref in self.entries:
            baseR = R[par] @ quat_matrix(cv(quat))
            basep = p[par] + (R[par] @ cv(off)[...,None]).squeeze(-1)
            if joint is None:
                p[b], R[b] = basep, baseR
            else:
                rot = axis_rotation(cv(axis), joint_angles[joint] - ref)
                pv = cv(pivot)
                p[b] = basep + (baseR @ (pv - (rot @ pv[...,None]).squeeze(-1))[...,None]).squeeze(-1)
                R[b] = baseR @ rot
        bodies = {e[3]: p[e[0]] for e in self.entries}
        geoms = {name: p[b] + (R[b] @ cv(pos)[...,None]).squeeze(-1) for _,b,name,pos in self.geom_entries}
        return bodies, geoms


def reconstruct_followers(robot, drivers):
    """Expand driver angles with position-target ratios; not a dynamic constraint."""
    result = dict(drivers)
    if robot == 'g1':
        for side in ('L', 'R'):
            for finger in ('index', 'middle', 'ring', 'pinky'):
                result[f'{side}_{finger}_intermediate_joint'] = drivers[f'{side}_{finger}_proximal_joint']
            q = drivers[f'{side}_thumb_proximal_pitch_joint']
            result[f'{side}_thumb_intermediate_joint'] = 1.6*q
            result[f'{side}_thumb_distal_joint'] = 2.4*q
    elif robot == 'h2':
        import json
        gains = json.loads(h2_pd_gains_path().read_text())
        for follower, cfg in gains.items():
            if cfg.get('mimic_target'):
                result[follower] = 0.8526315789473684 * drivers[cfg['source_actuator_joint']]
    else:
        raise ValueError(robot)
    return result
