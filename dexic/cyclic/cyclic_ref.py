"""CPU cyclic reference extraction and lazy, unbounded SE(2) continuation.

Canonical NPZ schema: qpos[T,7+J] (XYZ,WXYZ,joints), qvel[T,6+J]
(world linear/angular, joint velocities), dt scalar; foot_contact[T,2].
Optional object_pose[T,7] (XYZ,WXYZ), hand_contact[T,H], arbitrary joint
channels (finger joints must be part of qpos). Geometry callback takes qpos
and returns foot_clearance[T,F] and hand_pose[T,H,7]. Clearances must be
computed on collision geometry, not ankle origins. Without geometry, ground
and hand invariants are explicitly UNVERIFIED. No simulator or GPU required.

Cycle [start,end] has duration (end-start)*dt, includes both endpoints for
matching, emits (start,end] per repeat (no duplicated endpoint/time sample).
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable
import numpy as np
from scipy.spatial.transform import Rotation


def rotations(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]])


def quats(r):
    q = r.as_quat()[..., [3, 0, 1, 2]]
    return q


def normalize(q):
    q = np.asarray(q, dtype=float).copy()
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(n < 1e-10):
        raise ValueError('zero quaternion')
    q /= n
    # Sign continuity: no interpolation across antipodal coordinates.
    if q.ndim == 2:
        for i in range(1, len(q)):
            if np.dot(q[i-1], q[i]) < 0:
                q[i] *= -1
    return q


def velocity(qpos, dt):
    """World angular velocity, central SO(3) log; one sided endpoints."""
    if len(qpos) < 2:
        raise ValueError('at least two frames required')
    v = np.empty((len(qpos), qpos.shape[1]-1))
    v[:, :3] = np.gradient(qpos[:, :3], dt, axis=0)
    r = rotations(qpos[:, 3:7])
    v[1:-1, 3:6] = (r[2:] * r[:-2].inv()).as_rotvec()/(2*dt)
    v[0, 3:6] = (r[1] * r[0].inv()).as_rotvec()/dt
    v[-1, 3:6] = (r[-1] * r[-2].inv()).as_rotvec()/dt
    v[:, 6:] = np.gradient(qpos[:, 7:], dt, axis=0)
    return v


def pose_matrix(pose):
    p = np.asarray(pose)
    out = np.broadcast_to(np.eye(4), p.shape[:-1]+(4, 4)).copy()
    out[..., :3, :3] = rotations(p[..., 3:7].reshape(-1, 4)).as_matrix().reshape(p.shape[:-1]+(3, 3))
    out[..., :3, 3] = p[..., :3]
    return out


def matrix_pose(m):
    shape = m.shape[:-2]
    return np.concatenate((m[..., :3, 3], quats(Rotation.from_matrix(m[..., :3, :3].reshape(-1, 3, 3))).reshape(shape+(4,))), axis=-1)


def se2_between(a, b):
    """Yaw+XY only: do not accumulate source height/pitch/roll drift."""
    ra, rb = rotations(a[3:7]).as_matrix(), rotations(b[3:7]).as_matrix()
    yaw = np.arctan2(rb[1, 0], rb[0, 0])-np.arctan2(ra[1, 0], ra[0, 0])
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec([0, 0, yaw]).as_matrix()
    m[:2, 3] = (b[:3]-m[:3, :3]@a[:3])[:2]
    return m


def transform_pose(p, m):
    return matrix_pose(m @ pose_matrix(p))


@dataclass
class Reference:
    qpos: np.ndarray
    dt: float
    foot_contact: np.ndarray
    object_pose: np.ndarray | None = None
    hand_contact: np.ndarray | None = None
    qvel: np.ndarray | None = None
    contact_provenance: str = 'provided foot-ground labels'

    def __post_init__(self):
        self.qpos = np.asarray(self.qpos, dtype=float).copy()
        if self.qpos.ndim != 2 or self.qpos.shape[1] < 8 or len(self.qpos) < 4:
            raise ValueError('qpos requires T>=4, XYZ WXYZ and >=1 joints')
        if self.dt <= 0 or not np.isfinite(self.dt):
            raise ValueError('positive finite dt required')
        self.qpos[:, 3:7] = normalize(self.qpos[:, 3:7])
        self.foot_contact = np.asarray(self.foot_contact, dtype=bool)
        if self.foot_contact.shape != (len(self.qpos), 2):
            raise ValueError('left/right FOOT-GROUND labels must have shape [T,2]')
        if not np.isfinite(self.qpos).all():
            raise ValueError('nonfinite qpos')
        if self.object_pose is not None:
            self.object_pose = np.asarray(self.object_pose, dtype=float).copy()
            if self.object_pose.shape != (len(self.qpos), 7):
                raise ValueError('object_pose shape')
            self.object_pose[:, 3:7] = normalize(self.object_pose[:, 3:7])
        if self.hand_contact is not None:
            self.hand_contact = np.asarray(self.hand_contact, dtype=bool)
            if self.hand_contact.ndim != 2 or len(self.hand_contact) != len(self.qpos):
                raise ValueError('hand_contact shape')
        self.qvel = velocity(self.qpos, self.dt) if self.qvel is None else np.asarray(self.qvel, dtype=float)
        if self.qvel.shape != (len(self.qpos), self.qpos.shape[1]-1) or not np.isfinite(self.qvel).all():
            raise ValueError('qvel shape/nonfinite')

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(**{k: z[k].item() if k in ('dt','contact_provenance') else z[k] for k in cls.__dataclass_fields__ if k in z.files})

    def save(self, path):
        np.savez_compressed(path, **{k:v for k,v in self.__dict__.items() if v is not None})


def _rms(a):
    return float(np.sqrt(np.mean(np.asarray(a)**2)))


def find_cycles(ref: Reference, min_frames=30, max_frames=100, margin=10,
                phase_window=4, geometry: Callable | None = None, top=20,
                start_min=None, end_max=None):
    """Rank same phase endpoints, requiring both alternating foot transitions.

    Supplied velocities contribute to selection; generated velocities always
    come from the final qpos. Full contact windows, not just instantaneous
    double support, disambiguate left/right phase.
    """
    q, v, c = ref.qpos, ref.qvel, ref.foot_contact
    geo = geometry(q) if geometry else None
    lo = max(margin, phase_window, start_min or 0)
    hi = min(len(q)-margin-1, len(q)-phase_window-1, end_max if end_max is not None else len(q)-1)
    rows = []
    for s in range(lo, hi-min_frames+1):
        for e in range(s+min_frames, min(s+max_frames, hi)+1):
            if not np.array_equal(c[s-phase_window:s+phase_window+1],c[e-phase_window:e+phase_window+1]):
                continue
            seq = c[s:e+1]
            touch = (~seq[:-1]) & seq[1:]
            if not touch.any(axis=0).all() or not seq.any(axis=0).all():
                continue
            if ref.hand_contact is not None and not np.array_equal(ref.hand_contact[s],ref.hand_contact[e]):
                continue
            m = se2_between(q[s], q[e]); R = m[:3,:3]
            terms = {'joint_position_rad':_rms(q[e,7:]-q[s,7:]),
                     'joint_velocity_rad_s':_rms(v[e,6:]-v[s,6:]),
                     'root_velocity_m_s':_rms(v[e,:3]-R@v[s,:3]),
                     'root_angular_velocity_rad_s':_rms(v[e,3:6]-R@v[s,3:6]),
                     'root_height_m':abs(float(q[e,2]-q[s,2])),
                     'root_orientation_rad':float((rotations(q[e,3:7])*rotations(transform_pose(q[s,:7],m)[3:7]).inv()).magnitude())}
            if geo is not None:
                terms['foot_height_m'] = _rms(geo['foot_clearance'][e]-geo['foot_clearance'][s])
                if ref.object_pose is not None and 'hand_pose' in geo:
                    hp = pose_matrix(geo['hand_pose'][[s,e]])
                    rel = np.linalg.inv(hp) @ pose_matrix(ref.object_pose[[s,e]])[:,None]
                    d = np.linalg.inv(rel[0]) @ rel[1]
                    terms['hand_object_position_m'] = _rms(d[:,:3,3])
                    terms['hand_object_rotation_rad'] = _rms(Rotation.from_matrix(d[:,:3,:3]).magnitude())
            # Unit-normalized scales are explicit, fixed before physics.
            scales = dict(joint_position_rad=.15,joint_velocity_rad_s=1.0,
                          root_velocity_m_s=.2,root_angular_velocity_rad_s=.5,
                          root_height_m=.03,root_orientation_rad=.1,
                          foot_height_m=.02,hand_object_position_m=.02,
                          hand_object_rotation_rad=.1)
            score = sum((value/scales[key])**2 for key,value in terms.items())
            rows.append(dict(start=s,end=e,period_frames=e-s,period_s=(e-s)*ref.dt,
                             score=score,errors=terms,transform=m.tolist()))
    rows.sort(key=lambda x:x['score'])
    if not rows:
        raise ValueError('No same-phase cycle with both left/right touchdowns; widen search or supply valid ground labels')
    return rows[:top]


class CyclicReference:
    """Lazy reference: prefix + source cycle + corrected cycle**infinity.

    Per-cycle transform includes yaw; random access uses a matrix power. No
    allocation proportional to requested cycle number. Optional finite suffix
    is transformed by the last accumulated transform without a physics reset.
    """
    def __init__(self, ref, start, end, blend_frames=10, geometry=None,
                 hand_position_tolerance=.002, hand_rotation_tolerance=.02,
                 ground_tolerance=1e-5, grasp_projector=None, object_mode='attached'):
        if object_mode not in ('attached','world'):raise ValueError('object_mode')
        self.object_mode=object_mode
        source_lift_max=0.
        if geometry is not None:
            clearance=np.asarray(geometry(ref.qpos)['foot_clearance'])
            lift=np.maximum(0,-clearance.min(axis=1))
            source_lift_max=float(lift.max())
            if source_lift_max>0:
                fixed=ref.qpos.copy();fixed[:,2]+=lift
                object_fixed=None if ref.object_pose is None else ref.object_pose.copy()
                if object_fixed is not None and object_mode=='attached':object_fixed[:,2]+=lift
                ref=Reference(fixed,ref.dt,ref.foot_contact,object_fixed,ref.hand_contact,
                              contact_provenance=ref.contact_provenance)
            if np.min(geometry(ref.qpos)['foot_clearance']) < -ground_tolerance:
                raise ValueError('source ground correction failed')
        self.ref, self.start, self.end = ref, int(start), int(end)
        self.period = self.end-self.start
        self.blend = int(blend_frames)
        if not 0 <= self.start < self.end < len(ref.qpos):
            raise ValueError('invalid cycle endpoints')
        if not 2 <= self.blend < self.period:
            raise ValueError('blend must be >=2 and < period')
        self.T = se2_between(ref.qpos[self.start],ref.qpos[self.end])
        s,e,B=self.start,self.end,self.blend
        base=ref.qpos[s:e+1].copy()
        q=base.copy()
        # Transform previous source end back to start coordinates. Match pose
        # AND endpoint velocity with a cubic Hermite correction fading to zero.
        prev=ref.qpos[e].copy();prev[:7]=transform_pose(prev[:7],np.linalg.inv(self.T))
        prev_v=ref.qvel[e].copy();prev_v[:3]=self.T[:3,:3].T@prev_v[:3];prev_v[3:6]=self.T[:3,:3].T@prev_v[3:6]
        dp=prev[:3]-q[0,:3]; dj=prev[7:]-q[0,7:]
        dr=(rotations(prev[3:7])*rotations(q[0,3:7]).inv()).as_rotvec()
        dv=prev_v-ref.qvel[s]
        t=np.arange(B+1)/B; h0=2*t**3-3*t*t+1; h1=t**3-2*t*t+t
        duration=B*ref.dt
        q[:B+1,:3]+=h0[:,None]*dp+h1[:,None]*duration*dv[:3]
        q[:B+1,7:]+=h0[:,None]*dj+h1[:,None]*duration*dv[6:]
        q[:B+1,3:7]=quats(Rotation.from_rotvec(h0[:,None]*dr+h1[:,None]*duration*dv[3:6])*rotations(q[:B+1,3:7]))
        obj=ref.object_pose[s:e+1].copy() if ref.object_pose is not None else None
        self.validation={'geometry_verified':geometry is not None,'blend_frames':B,
                         'blend_seconds':duration,'source_floor_lift_max_m':source_lift_max,'hand_relative_pose_verified':False,
                         'foot_ground_verified':False,'contact_provenance':ref.contact_provenance,'object_mode':object_mode}
        if obj is not None and object_mode=='attached':
            # Carry object through the same per-frame root correction first.
            correction=pose_matrix(q[:,:7])@np.linalg.inv(pose_matrix(base[:,:7]))
            obj=matrix_pose(correction@pose_matrix(obj))
        projected_rel=None
        if grasp_projector is not None:
            if geometry is None or obj is None:
                raise ValueError('grasp projection needs geometry and object')
            q,obj,projected_rel,projection_stats=grasp_projector(q,obj,base,ref.object_pose[s:e+1])
            self.validation['grasp_projection']=projection_stats
        if geometry is not None:
            old=geometry(base); new=geometry(q)
            if obj is not None and ref.hand_contact is not None and 'hand_pose' in old:
                labels=ref.hand_contact[s:e+1]
                orig_rel=np.linalg.inv(pose_matrix(old['hand_pose']))@pose_matrix(ref.object_pose[s:e+1])[:,None]
                if projected_rel is not None:
                    orig_rel=projected_rel
                hp=pose_matrix(new['hand_pose'])
                for i in range(len(q)):
                    hands=np.flatnonzero(labels[i])
                    if len(hands):
                        obj[i]=matrix_pose(hp[i,hands[0]]@orig_rel[i,hands[0]])
                rel=np.linalg.inv(hp)@pose_matrix(obj)[:,None]
                delta=np.linalg.inv(orig_rel)@rel
                pe=np.linalg.norm(delta[...,:3,3],axis=-1)[labels]
                re=Rotation.from_matrix(delta[...,:3,:3].reshape(-1,3,3)).magnitude().reshape(labels.shape)[labels]
                pmax=float(pe.max(initial=0));rmax=float(re.max(initial=0))
                self.validation.update(hand_relative_position_max_m=pmax,hand_relative_rotation_max_rad=rmax,
                                       hand_relative_pose_verified=bool(labels.any()))
                if pmax>hand_position_tolerance or rmax>hand_rotation_tolerance:
                    raise ValueError(f'bimanual grasp incompatible with seam: {pmax:.6g}m / {rmax:.6g}rad')
            # Lift full robot AND object by penetration depth. This preserves
            # all hand-relative poses; physical execution is still unproven.
            lift=np.maximum(0,-np.asarray(new['foot_clearance']).min(axis=1))
            q[:,2]+=lift
            if obj is not None and object_mode=='attached':obj[:,2]+=lift
            checked=geometry(q)['foot_clearance']
            minimum=float(np.min(checked))
            if minimum < -ground_tolerance:
                raise ValueError('ground correction failed geometric verification')
            self.validation.update(foot_ground_verified=True,minimum_foot_clearance_m=minimum,
                                   maximum_root_lift_m=float(lift.max()))
        self.template=q;self.object_template=obj
        self.validation.update(corrected_joint_pose_gap_rad=_rms(q[0,7:]-ref.qpos[e,7:]),
                               transform_per_cycle=self.T.tolist())

    def _pose(self, index):
        if index < 0:raise IndexError(index)
        r=self.ref
        if index <= self.end:
            return r.qpos[index].copy(),None if r.object_pose is None else r.object_pose[index].copy(),index,0
        repeat,phase=divmod(index-self.start-1,self.period)
        local=phase+1
        m=np.linalg.matrix_power(self.T,repeat)
        q=self.template[local].copy();q[:7]=transform_pose(q[:7],m)
        obj=None if self.object_template is None else (self.object_template[local].copy() if self.object_mode=='world' else transform_pose(self.object_template[local],m))
        return q,obj,self.start+local,repeat

    def frame(self, index):
        q,obj,src,repeat=self._pose(index)
        # Exact same central finite difference as finite materialization,
        # including first splice and arbitrary runtime lookahead boundaries.
        a=max(0,index-1);b=index+1
        qa=self._pose(a)[0];qb=self._pose(b)[0];dt=(b-a)*self.ref.dt
        v=np.concatenate(((qb[:3]-qa[:3])/dt,
                          (rotations(qb[3:7])*rotations(qa[3:7]).inv()).as_rotvec()/dt,
                          (qb[7:]-qa[7:])/dt))
        out=dict(qpos=q,qvel=v,foot_contact=self.ref.foot_contact[src],
                 source_frame=src,cycle=repeat+1 if index>self.start else 0)
        if obj is not None:
            oa=self._pose(a)[1];ob=self._pose(b)[1]
            out.update(object_pose=obj,object_qvel=np.concatenate(((ob[:3]-oa[:3])/dt,
                       (rotations(ob[3:7])*rotations(oa[3:7]).inv()).as_rotvec()/dt)))
        if self.ref.hand_contact is not None:out['hand_contact']=self.ref.hand_contact[src]
        return out

    def materialize(self, cycles, suffix=False):
        if cycles<1:raise ValueError('cycles >= 1')
        n=self.start+int(cycles)*self.period+1
        rows=[self._pose(i) for i in range(n)]
        q=np.stack([x[0] for x in rows]);src=np.array([x[2] for x in rows])
        obj=None if self.ref.object_pose is None else np.stack([x[1] for x in rows])
        if suffix:
            tail=self.ref.qpos[self.end+1:].copy();m=np.linalg.matrix_power(self.T,cycles-1)
            tail[:,:7]=transform_pose(tail[:,:7],m);q=np.concatenate((q,tail))
            src=np.r_[src,np.arange(self.end+1,len(self.ref.qpos))]
            if obj is not None:obj=np.concatenate((obj,self.ref.object_pose[self.end+1:] if self.object_mode=='world' else transform_pose(self.ref.object_pose[self.end+1:],m)))
        return Reference(q,self.ref.dt,self.ref.foot_contact[src],obj,
                         None if self.ref.hand_contact is None else self.ref.hand_contact[src],
                         contact_provenance=self.ref.contact_provenance)

    def seam_report(self, cycles=5):
        out=self.materialize(cycles);v=out.qvel
        ov=None if out.object_pose is None else velocity(out.object_pose,out.dt)
        rows=[]
        for k in range(1,cycles):
            i=self.start+k*self.period
            w=slice(max(0,i-2),min(len(v),i+self.blend+2))
            rows.append(dict(cycle=k+1,frame=i,
                joint_step_rad=_rms(out.qpos[i+1,7:]-out.qpos[i,7:]),
                joint_velocity_jump_rad_s=_rms(v[i+1,6:]-v[i,6:]),
                root_step_m=float(np.linalg.norm(out.qpos[i+1,:3]-out.qpos[i,:3])),
                window_joint_velocity_max_rad_s=float(np.max(np.abs(v[w,6:])))))
            if ov is not None:
                rows[-1].update(object_linear_velocity_jump_m_s=float(np.linalg.norm(ov[i+1,:3]-ov[i,:3])),object_angular_velocity_jump_rad_s=float(np.linalg.norm(ov[i+1,3:6]-ov[i,3:6])),object_step_m=float(np.linalg.norm(out.object_pose[i+1,:3]-out.object_pose[i,:3])))
        return dict(validation=self.validation,seams=rows,
                    finite_difference_error_max=float(np.max(np.abs(out.qvel-velocity(out.qpos,out.dt)))),
                    physical_success_inferred=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input');p.add_argument('--output',required=True)
    p.add_argument('--start',type=int);p.add_argument('--end',type=int)
    p.add_argument('--min-frames',type=int,default=30);p.add_argument('--max-frames',type=int,default=100)
    p.add_argument('--blend',type=int,default=10);p.add_argument('--cycles',type=int,default=5)
    p.add_argument('--suffix',action='store_true')
    p.add_argument('--robot-metadata',help='JSON with xml and named joint order, using robot_reference.MujocoGeometry')
    p.add_argument('--geometry-factory',help='module:function returning a geometry callable; CPU only')
    p.add_argument('--require-geometry',action='store_true')
    p.add_argument('--rigid-grasp-project',action='store_true',help='bounded arm IK to fixed endpoint wrist/object grasp; requires robot metadata')
    p.add_argument('--object-mode',choices=['auto','attached','world'],default='auto')
    a=p.parse_args()
    if (a.start is None)!=(a.end is None):p.error('--start and --end must be provided together')
    if a.robot_metadata and a.geometry_factory:p.error('choose one geometry provider')
    geometry=None
    if a.robot_metadata:
        from robot_reference import MujocoGeometry
        meta=json.loads(Path(a.robot_metadata).read_text());geometry=MujocoGeometry(meta['xml'],meta['joint_names'])
    if a.geometry_factory:
        import importlib
        module,factory=a.geometry_factory.split(':',1);geometry=getattr(importlib.import_module(module),factory)()
    if a.require_geometry and geometry is None:p.error('a geometry provider is required for geometric certification')
    if a.rigid_grasp_project and not a.robot_metadata:p.error('grasp projection requires --robot-metadata')
    ref=Reference.load(a.input)
    ranked=find_cycles(ref,a.min_frames,a.max_frames,geometry=geometry) if a.start is None else [dict(start=a.start,end=a.end)]
    attempts=[];loop=None
    for candidate in ranked:
        s,e=candidate['start'],candidate['end']
        mode=a.object_mode
        if mode=='auto':mode='world' if ref.hand_contact is not None and not ref.hand_contact[s:e+1].any() else 'attached'
        for B in sorted(set([a.blend,max(a.blend,15),max(a.blend,20)])):
            if B>=e-s:continue
            try:
                projector=None
                if a.rigid_grasp_project:
                    from robot_reference import rigid_grasp_projector
                    projector=rigid_grasp_projector(geometry,ref,s,e,B)
                loop=CyclicReference(ref,s,e,B,geometry,grasp_projector=projector,object_mode=mode)
                break
            except ValueError as err:attempts.append(dict(start=s,end=e,blend=B,rejection=str(err)))
        if loop is not None:break
    if loop is None:raise ValueError('No valid candidate after geometric checks: '+json.dumps(attempts))
    loop.materialize(a.cycles,a.suffix).save(a.output)
    report=dict(input=str(Path(a.input).resolve()),start=loop.start,end=loop.end,blend_frames=loop.blend,
                object_mode=loop.object_mode,candidates=ranked,rejected_candidates=attempts,
                robot_metadata=a.robot_metadata,geometry_factory=a.geometry_factory,
                rigid_grasp_project=a.rigid_grasp_project,**loop.seam_report())
    Path(a.output).with_suffix('.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
