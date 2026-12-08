"""Motion-tracking simulator on Isaac Lab 3 (kit-less, Newton physics with the MuJoCo-Warp solver).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`supermimic.mdp`, and resets episodes to
reference-motion states drawn by return-based bin sampling (paper Appendix D.1).
"""

from __future__ import annotations

import math
import json
from pathlib import Path
import mujoco

import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from newton import ModelFlags

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from .mimic_targets import action_joint_names, expand_action_targets
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate, replace

from .mdp import MAX_STEP_REWARD, MDP, flatten_state
from .motion import CONTROL_DT, MotionLib
from dexic.paths import g1_usd_path, object_usd_path
from .reset_sampling import update_bin_returns
from .robot import DATA_DIR, G1_CFG, G1_JOINT_NAMES, action_scale
from .rotations import mat_to_quat, quat_to_mat, so3_exp


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    # Use the official asset cached by download_data.sh, avoiding OmniClient's S3 download at startup.
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(usd_path=f"{DATA_DIR}/ground/default_ground_plane.usda"),
    )
    robot = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    obj0 = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object0", spawn=sim_utils.UsdFileCfg(
        usd_path=str(object_usd_path('floorlamp')),
        mass_props=sim_utils.MassPropertiesCfg(density=200.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(100.0, 0.0, 10.0)))
    obj1 = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object1", spawn=sim_utils.UsdFileCfg(
        usd_path=str(object_usd_path('largebox')),
        mass_props=sim_utils.MassPropertiesCfg(density=25.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(110.0, 0.0, 10.0)))
    obj2 = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object2", spawn=sim_utils.UsdFileCfg(
        usd_path=str(object_usd_path('smallbox')),
        mass_props=sim_utils.MassPropertiesCfg(density=200.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(120.0, 0.0, 10.0)))
    obj3 = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object3", spawn=sim_utils.UsdFileCfg(
        usd_path=str(object_usd_path('tripod')),
        mass_props=sim_utils.MassPropertiesCfg(density=200.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(130.0, 0.0, 10.0)))
    obj4 = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object4", spawn=sim_utils.UsdFileCfg(
        usd_path=str(object_usd_path('woodchair')),
        mass_props=sim_utils.MassPropertiesCfg(density=200.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(140.0, 0.0, 10.0)))

    obj5 = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object5", spawn=sim_utils.UsdFileCfg(
        usd_path=str(object_usd_path('clothesstand')),
        mass_props=sim_utils.MassPropertiesCfg(density=200.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(150.0, 0.0, 10.0)))

    obj6 = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object6", spawn=sim_utils.UsdFileCfg(
        usd_path=str(object_usd_path('largetable')),
        mass_props=sim_utils.MassPropertiesCfg(density=200.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(160.0, 0.0, 10.0)))

    obj7 = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object7", spawn=sim_utils.UsdFileCfg(
        usd_path=str(object_usd_path('smalltable')),
        mass_props=sim_utils.MassPropertiesCfg(density=200.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(170.0, 0.0, 10.0)))

    obj8 = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object8", spawn=sim_utils.UsdFileCfg(
        usd_path=str(object_usd_path('whitechair')),
        mass_props=sim_utils.MassPropertiesCfg(density=200.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(180.0, 0.0, 10.0)))



def make_sim(device: str, args) -> SimulationContext:
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=500, nconmax=128, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=True),
        num_substeps=4,
    )
    return sim_utils.SimulationCfg(dt=CONTROL_DT, device=device, physics=physics)


class TrackingSim:
    """Batched G1 motion-tracking simulator.

    Must be constructed inside ``launch_simulation(sim_cfg, ...)`` with ``sim_cfg`` from :func:`make_sim`.
    """

    def __init__(self, sim_cfg, num_envs: int, motion: MotionLib, mdp: MDP, gamma: float = 0.99, eval_mode: bool = False,
                 max_episode_steps: int = 500, reset_noise: bool = True):
        self.device = sim_cfg.device
        self.sim = SimulationContext(sim_cfg)
        scene_cfg = TrackingSceneCfg(num_envs=num_envs, env_spacing=0.0, replicate_physics=True)
        scene_cfg.robot.spawn.usd_path = str(g1_usd_path())
        scene_cfg.robot.actuators['hands'] = ImplicitActuatorCfg(joint_names_expr=['[LR]_.*_joint'], stiffness=5.0, damping=1.0, armature=0.01, effort_limit_sim=2.0, velocity_limit_sim=10.0)
        self.scene = instantiate(scene_cfg)
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.objects = [self.scene[f"obj{i}"] for i in range(9)]
        self.object_names = ["floorlamp", "largebox", "smallbox", "tripod", "woodchair", "clothesstand", "largetable", "smalltable", "whitechair"]
        self.clip_objects = motion.clip_objects
        self.active_object = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        solver = self.sim.backend_manager._solver
        model = solver.mj_model
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(model.ngeom)]
        self.geom_object_index = torch.tensor([next((i for i in range(9) if f"/Object{i}/" in x), -1) for x in names], device=self.device)
        self.geom_object = self.geom_object_index >= 0
        self.geom_left = torch.tensor(["/L_hand_base_link/" in x for x in names], device=self.device)
        self.geom_right = torch.tensor(["/R_hand_base_link/" in x for x in names], device=self.device)
        assert self.geom_object.any() and self.geom_left.any() and self.geom_right.any()
        self._mjc_data = solver.mjw_data
        self.joint_names = list(self.robot.joint_names)
        mdp.bind_newton_hand(model, self.robot)
        self.body_ids = [self.joint_names.index(n) for n in G1_JOINT_NAMES]
        self.finger_ids = [self.joint_names.index(n) for n in action_joint_names(G1_JOINT_NAMES)[29:]]
        self.follower_ids = [i for i, n in enumerate(self.joint_names) if n not in G1_JOINT_NAMES and i not in self.finger_ids]
        assert len(self.follower_ids) == 12
        assert len(self.joint_names) == 53
        self.N = num_envs
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        dev = self.device
        self.default_q = self.robot.data.default_joint_pos.torch[0, self.body_ids].clone()
        self.alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], device=dev)
        self.torso_id = self.robot.find_bodies("torso_link")[0][0]

        # ---- sim context xi = [friction, joint offsets(29), torso com offset(3)] ----
        self.xi = torch.zeros(self.N, 33, device=dev)
        self._setup_friction()
        if eval_mode:
            self.xi[:, 0] = 1.0
        else:
            self.xi[:, 0] = torch.empty(self.N, device=dev).uniform_(0.3, 1.2)
            com = torch.stack(
                (
                    torch.empty(self.N, device=dev).uniform_(-0.025, 0.025),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                ),
                -1,
            )
            self.xi[:, 30:33] = com
            default_com = self.robot.data.body_com_pose_b.torch[:, self.torso_id, :3].clone()
            self.robot.set_coms_index(coms=(default_com + com).unsqueeze(1), body_ids=[self.torso_id])
        self._apply_friction()

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.hand_contact = torch.zeros(self.N, 2, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, 41, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    # ------------------------------------------------------------------ friction
    def _setup_friction(self):
        mgr = self.sim.backend_manager
        model = mgr.get_model()
        self._mu_view = wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
        # ground shapes (body == -1): lowest friction of the range, since MuJoCo takes the max of a pair
        shape_body = wp.to_torch(model.shape_body)
        mu_all = wp.to_torch(model.shape_material_mu)
        mu_all[shape_body < 0] = 0.3 if not self.eval_mode else 1.0

    def _apply_friction(self):
        self._mu_view[:] = self.xi[:, :1]
        self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    # ------------------------------------------------------------------ state
    def state(self):
        d = self.robot.data
        pose = d.root_link_pose_w.torch.clone()
        vel = d.root_link_vel_w.torch.clone()
        p = pose[:, :3] - self.scene.env_origins
        quat = pose[:, 3:7]  # Isaac Lab 3 uses xyzw
        R = quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1))
        rows = torch.arange(self.N, device=self.device)
        opose = torch.stack([o.data.root_link_pose_w.torch for o in self.objects],dim=1)[rows,self.active_object].clone()
        ovel = torch.stack([o.data.root_link_vel_w.torch for o in self.objects],dim=1)[rows,self.active_object].clone()
        op = opose[:, :3] - self.scene.env_origins
        oq = torch.cat((opose[:, 6:7], opose[:, 3:6]), -1)
        clock = ((self.f - self.motion.clip_start[self.motion.clip_id[self.f]]).float() / (self.motion.clip_len[self.motion.clip_id[self.f]] - 1).clamp(min=1)).unsqueeze(-1)
        obj = torch.cat((op, oq, ovel, self.hand_contact, clock), -1)
        return (p, R, vel[:, :3], vel[:, 3:6], d.joint_pos.torch[:, self.body_ids].clone(), d.joint_vel.torch[:, self.body_ids].clone(), obj, d.joint_pos.torch[:, self.finger_ids].clone(), d.joint_vel.torch[:, self.finger_ids].clone(), d.joint_pos.torch[:, self.follower_ids].clone(), d.joint_vel.torch[:, self.follower_ids].clone())

    def _update_hand_contact(self):
        contact = self._mjc_data.contact
        geom = wp.to_torch(contact.geom).long()
        worlds = wp.to_torch(contact.worldid).long()
        nacon = wp.to_torch(self._mjc_data.nacon)[0]
        valid = (torch.arange(geom.shape[0], device=self.device) < nacon) & (worlds >= 0) & (worlds < self.N)
        valid &= (wp.to_torch(contact.efc_address)[:, 0] >= 0)
        g0 = geom[:, 0].clamp(0, len(self.geom_object)-1)
        g1 = geom[:, 1].clamp(0, len(self.geom_object)-1)
        active = self.active_object[worlds.clamp(0,self.N-1)]
        obj0, obj1 = self.geom_object_index[g0] == active, self.geom_object_index[g1] == active
        out = torch.zeros(self.N, 2, device=self.device)
        for i, hand in enumerate((self.geom_left, self.geom_right)):
            hit = valid & ((obj0 & hand[g1]) | (obj1 & hand[g0]))
            out[:, i].scatter_add_(0, worlds.clamp(0, self.N-1), hit.float())
        self.hand_contact = (out > 0).float()

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.motion
        soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])  # keep >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return f, bins

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        m = self.motion
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            p = p + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(n, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.1, 0.1), torch.empty(n, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.5, 0.5), torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.52, 0.52), torch.empty(n, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(n, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        quat = mat_to_quat(R)
        pose = torch.cat((p + self.scene.env_origins[env_ids], quat[:, 1:4], quat[:, 0:1]), -1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((v, w), -1), env_ids=env_ids)
        qfull = self.robot.data.default_joint_pos.torch[env_ids].clone()
        qdfull = torch.zeros_like(qfull)
        qfull[:, self.body_ids], qdfull[:, self.body_ids] = q, qd
        qfull[:, self.finger_ids] = m.driver_q[frames]
        qdfull[:, self.finger_ids] = m.driver_qd[frames]
        self.robot.write_joint_position_to_sim_index(position=qfull, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=qdfull, env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=qfull, env_ids=env_ids)
        objquat = mat_to_quat(m.obj_R[frames])
        objpose = torch.cat((m.obj_p[frames] + self.scene.env_origins[env_ids], objquat[:, 1:4], objquat[:, 0:1]), -1)
        self.active_object[env_ids] = self.clip_objects[m.clip_id[frames]]
        for j, obj in enumerate(self.objects):
            active = self.active_object[env_ids] == j
            parked = objpose.clone()
            parked[:,0] = self.scene.env_origins[env_ids,0] + 100.0 + 10.0*j
            parked[:,1] = self.scene.env_origins[env_ids,1]
            parked[:,2] = 1000.0
            pos = torch.where(active[:,None], objpose, parked)
            vel = torch.where(active[:,None], torch.cat((m.obj_v[frames], m.obj_w[frames]), -1), torch.zeros(n,6,device=dev))
            obj.write_root_link_pose_to_sim_index(root_pose=pos, env_ids=env_ids)
            obj.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        self.hand_contact[env_ids] = 0
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        if not self.eval_mode:
            self.xi[env_ids, 1:30] = torch.empty(n, 29, device=dev).uniform_(-0.01, 0.01)
        self.scene.reset(env_ids)

    def refresh(self):
        """Propagate written states so that ``state()`` is consistent after a reset."""
        self.sim.forward() if hasattr(self.sim, "forward") else None
        self.scene.update(0.0)

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        body_target = self.default_q + xi[:, 1:30] + self.alpha * a[:, :29]
        target = expand_action_targets(torch.cat((body_target, 0.25 * a[:, 29:]), dim=-1), self.joint_names, G1_JOINT_NAMES)
        self.robot.set_joint_position_target_index(target=target)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        self._update_hand_contact()
        S1 = self.state()
        f1 = f + 1
        obj1 = S1[6].clone()
        obj1[:, -1] = ((f1 - self.motion.clip_start[self.motion.clip_id[f]]).float() / (self.motion.clip_len[self.motion.clip_id[f]] - 1).clamp(min=1))
        S1 = (*S1[:6], obj1, *S1[7:])
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {
            "s": flatten_state(S), "a": a.clone(), "wm_a": torch.cat((body_target, 0.25 * a[:, 29:]), -1), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
        }  # fmt: skip
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
            return out
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            # bin return estimate; truncated episodes bootstrap with their mean reward
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            update_bin_returns(self.bin_G, b, G)
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * MAX_STEP_REWARD)
            self.reset(ids)
        return out
