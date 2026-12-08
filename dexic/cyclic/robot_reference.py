"""Adapters for existing 30 Hz robot CSV + 50 Hz interaction NPZ.
Ground contacts here are geometric inference, never the legacy foot-object labels.
"""
from pathlib import Path
import json
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation,Slerp
from cyclic_ref import Reference,velocity,find_cycles,CyclicReference


class MujocoGeometry:
    def __init__(self, xml, joint_names=None):
        self.model=mujoco.MjModel.from_xml_path(str(xml));self.data=mujoco.MjData(self.model)
        m=self.model
        self.names=[m.joint(i).name for i in range(m.njnt) if m.jnt_type[i]==mujoco.mjtJoint.mjJNT_HINGE]
        self.names=self.names if joint_names is None else joint_names
        self.address=np.array([m.jnt_qposadr[m.joint(n).id] for n in self.names])
        self.feet=[]
        for side in ['left','right']:
            b=m.body(side+'_ankle_pitch_link').id
            descendants={b}
            for i in range(b+1,m.nbody):
                if m.body_parentid[i] in descendants:descendants.add(i)
            geoms=[i for i in range(m.ngeom) if m.geom_bodyid[i] in descendants and (m.geom_contype[i] or m.geom_conaffinity[i])]
            if not geoms:raise ValueError('No foot collision geometry')
            self.feet.append(geoms)
        self.hands=[m.body(s+'_wrist_yaw_link').id for s in ['left','right']]

    def _low(self,g):
        m,d=self.model,self.data;r=d.geom_xmat[g].reshape(3,3)[2];sz=m.geom_size[g];kind=m.geom_type[g]
        if kind==mujoco.mjtGeom.mjGEOM_MESH:
            mesh=m.geom_dataid[g];a=m.mesh_vertadr[mesh];n=m.mesh_vertnum[mesh]
            low=np.min(m.mesh_vert[a:a+n]@r)
        elif kind==mujoco.mjtGeom.mjGEOM_BOX:low=-np.sum(np.abs(r)*sz)
        elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:low=-sz[0]
        elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:low=-abs(r[2])*sz[1]-sz[0]
        elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:low=-abs(r[2])*sz[1]-sz[0]*np.linalg.norm(r[:2])
        elif kind==mujoco.mjtGeom.mjGEOM_ELLIPSOID:low=-np.linalg.norm(r*sz)
        else:raise ValueError(f'unsupported foot geometry {kind}')
        return d.geom_xpos[g,2]+low

    def __call__(self,q):
        feet=[];hands=[]
        for row in q:
            self.data.qpos[:]=self.model.qpos0
            self.data.qpos[:7]=row[:7];self.data.qpos[self.address]=row[7:]
            mujoco.mj_forward(self.model,self.data)
            feet.append([min(self._low(g) for g in gs) for gs in self.feet])
            hands.append(np.c_[self.data.xpos[self.hands],self.data.xquat[self.hands]])
        return {'foot_clearance':np.array(feet),'hand_pose':np.array(hands)}


def from_legacy(csv, reference, geom, body_names, finger_names, followers):
    raw=np.loadtxt(csv,delimiter=',');z=np.load(reference)
    t=np.asarray(z['time']);t=t-t[0];src=np.arange(len(raw))/30
    if t[-1]>src[-1]+1e-6:raise ValueError('Reference exceeds CSV duration')
    q=np.zeros((len(t),7+len(geom.names)));q[:,:3]=np.stack([np.interp(t,src,raw[:,i]) for i in range(3)],-1)
    r=Slerp(src,Rotation.from_quat(raw[:,3:7]))(t).as_quat();q[:,3:7]=r[:,[3,0,1,2]]
    for j,n in enumerate(body_names):q[:,7+geom.names.index(n)]=np.interp(t,src,raw[:,7+j])
    for j,n in enumerate(finger_names):q[:,7+geom.names.index(n)]=z['finger_q'][:,j]
    for n,driver in followers.items():q[:,7+geom.names.index(n)]=.8526315789473684*q[:,7+geom.names.index(driver)]
    g=geom(q);height=g['foot_clearance']
    # Geometry-only proxy; label lacks measured normal force.
    vz=np.gradient(height,float(np.median(np.diff(t))),axis=0)
    contacts=(height<.035)&(np.abs(vz)<.35)
    obj=np.c_[z['object_pos'],z['object_quat_wxyz']]
    return Reference(q,float(np.median(np.diff(t))),contacts,obj,z['hand_contact'],
                     contact_provenance='inferred collision sole height<0.035m and |vertical speed|<0.35m/s; legacy foot_contact is foot-object, unused'),dict(
        source_csv=str(csv),source_npz=str(reference),legacy_foot_contact_nonzero=int(np.count_nonzero(z['foot_contact'])),
        foot_clearance_min_m=height.min(axis=0).tolist(),geometric_contact_frames=contacts.sum(axis=0).tolist(),
        geometric_touchdowns=((~contacts[:-1])&contacts[1:]).sum(axis=0).tolist(),
        hand_geometry='wrist_yaw body rigid frame proxy, not fingertip force closure')


def select_valid(ref,geometry,start_min=None,end_max=None,min_frames=30,max_frames=100):
    candidates=find_cycles(ref,min_frames,max_frames,margin=10,geometry=geometry,top=100,start_min=start_min,end_max=end_max)
    rejects=[]
    for c in candidates:
        for blend in [10,15,20]:
            if blend>=c['period_frames']:continue
            try:
                loop=CyclicReference(ref,c['start'],c['end'],blend,geometry)
                return loop,candidates,rejects
            except ValueError as e:rejects.append(dict(start=c['start'],end=c['end'],blend=blend,error=str(e)))
    raise ValueError(json.dumps({'no_geometrically_valid_seam':True,'rejections':rejects}))


def tangent_object_blend(obj,previous,previous_previous,blend):
    """Preserve endpoint poses; match the discrete incoming object tangent.

    Hermite t(1-t)^2 correction has zero value at both endpoints and zero
    derivative at blend end. Normalizing at frame1 matches the first SE(3)
    increment exactly. It never claims physical success or feasibility.
    """
    from cyclic_ref import rotations,quats
    from scipy.spatial.transform import Rotation
    obj=obj.copy();target_p=2*previous[:3]-previous_previous[:3]
    target_R=rotations(previous[3:7])*rotations(previous_previous[3:7]).inv()*rotations(previous[3:7])
    dp=target_p-obj[1,:3];dr=(target_R*rotations(obj[1,3:7]).inv()).as_rotvec()
    u=np.arange(blend+1)/blend;w=u*(1-u)**2;w/=w[1]
    obj[:blend+1,:3]+=w[:,None]*dp
    obj[:blend+1,3:7]=quats(Rotation.from_rotvec(w[:,None]*dr)*rotations(obj[:blend+1,3:7]))
    return obj,dict(method='discrete incoming SE3 tangent matched with finite Hermite correction',first_step_position_correction_m=float(np.linalg.norm(dp)),first_step_rotation_correction_rad=float(np.linalg.norm(dr)),maximum_position_correction_m=float(np.max(w)*np.linalg.norm(dp)),first_step_position_residual_m=float(np.linalg.norm(obj[1,:3]-target_p)),first_step_rotation_residual_rad=float((target_R*rotations(obj[1,3:7]).inv()).magnitude()))


def rigid_grasp_projector(geom,ref,start,end,blend,match_object_tangent=False):
    """Project arms to a single fixed wrist/object grasp (source endpoint).

    This intentionally repairs the reference upper body, not the policy. The
    change from the original nonrigid source grasp is reported. Coupled wrist
    targets share one object SE(3), not independently blended hand/object paths.
    """
    from scipy.optimize import least_squares
    from cyclic_ref import pose_matrix,matrix_pose,rotations,quats,se2_between,transform_pose
    g=geom(ref.qpos[end:end+1]);target_rel=np.linalg.inv(pose_matrix(g['hand_pose'][0]))@pose_matrix(ref.object_pose[end])
    m=se2_between(ref.qpos[start],ref.qpos[end]);prevobj=transform_pose(ref.object_pose[end],np.linalg.inv(m))
    arms=[i for i,n in enumerate(geom.names) if any(k in n for k in ('shoulder','elbow','wrist'))]
    limits=np.array([geom.model.jnt_range[geom.model.joint(geom.names[i]).id] for i in arms])
    def project(q,obj,base,original_obj):
        # Couple object trajectory to the actual previous endpoint before IK.
        obj=obj.copy();q=q.copy();B=blend
        u=np.arange(B+1)/B;w=1-3*u*u+2*u**3
        obj[:B+1,:3]+=w[:,None]*(prevobj[:3]-obj[0,:3])
        dr=(rotations(prevobj[3:7])*rotations(obj[0,3:7]).inv()).as_rotvec()
        obj[:B+1,3:7]=quats(Rotation.from_rotvec(w[:,None]*dr)*rotations(obj[:B+1,3:7]))
        tangent_stats=None
        if match_object_tangent:
            previous_previous=transform_pose(ref.object_pose[end-1],np.linalg.inv(m))
            obj,tangent_stats=tangent_object_blend(obj,prevobj,previous_previous,B)
        targets=pose_matrix(obj)[:,None]@np.linalg.inv(target_rel)[None]
        failures=[];maxpos=0;maxrot=0
        for t in range(len(q)):
            row=q[t].copy();initial=row[7+np.array(arms)].copy()
            def residual(x):
                row[7+np.array(arms)]=x
                hp=pose_matrix(geom(row[None])['hand_pose'][0])
                pos=(hp[:,:3,3]-targets[t,:,:3,3]).ravel()
                rot=(Rotation.from_matrix(targets[t,:,:3,:3])*Rotation.from_matrix(hp[:,:3,:3]).inv()).as_rotvec().ravel()
                return np.r_[10*pos,rot,.0001*(x-initial)]
            solved=least_squares(residual,np.clip(initial,limits[:,0]+1e-7,limits[:,1]-1e-7),bounds=(limits[:,0]+1e-8,limits[:,1]-1e-8),max_nfev=80,ftol=1e-9,xtol=1e-9,gtol=1e-9)
            row[7+np.array(arms)]=solved.x;q[t]=row
            hp=pose_matrix(geom(row[None])['hand_pose'][0]);pe=float(np.linalg.norm(hp[:,:3,3]-targets[t,:,:3,3],axis=-1).max());re=float((Rotation.from_matrix(hp[:,:3,:3])*Rotation.from_matrix(targets[t,:,:3,:3]).inv()).magnitude().max())
            maxpos=max(maxpos,pe);maxrot=max(maxrot,re)
            if pe>.002 or re>.02:failures.append(dict(frame=t,position_m=pe,rotation_rad=re))
        if failures:raise ValueError('rigid grasp IK infeasible: '+json.dumps(failures[:3]))
        source_rel=np.linalg.inv(pose_matrix(geom(base)['hand_pose']))@pose_matrix(original_obj)[:,None]
        delta=np.linalg.inv(target_rel)[None]@source_rel
        stats=dict(method='bounded arm IK; fixed source-endpoint wrist/object transforms',
                   arm_joint_correction_max_rad=float(np.abs(q[:,7:]-base[:,7:]).max()),
                   wrist_target_position_max_m=maxpos,wrist_target_rotation_max_rad=maxrot,
                   source_grasp_position_variation_max_m=float(np.linalg.norm(delta[...,:3,3],axis=-1).max()),
                   source_grasp_rotation_variation_max_rad=float(Rotation.from_matrix(delta[...,:3,:3].reshape(-1,3,3)).magnitude().max()),
                   physical_success_inferred=False)
        if tangent_stats is not None:stats['object_tangent_matching']=tangent_stats
        return q,obj,np.broadcast_to(target_rel,(len(q),*target_rel.shape)).copy(),stats
    return project
