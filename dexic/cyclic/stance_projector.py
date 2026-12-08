"""Reference-only stance repair: bounded leg IK, root/object/hands fixed.
Uses the supplied geometric contact schedule; never changes simulator state.
Boundary stance anchors use the unchanged period endpoint, preserving the
original first-cycle handoff. Air intervals receive Hermite offset blending.
"""
import numpy as np,mujoco
from scipy.optimize import least_squares
from cyclic_ref import rotations

def foot_data(geom,q,side=None):
    bs=[geom.model.body(s+'_ankle_pitch_link').id for s in ['left','right']]
    poses=[];clear=[]
    for row in q:
        geom.data.qpos[:]=geom.model.qpos0;geom.data.qpos[:7]=row[:7];geom.data.qpos[geom.address]=row[7:];mujoco.mj_forward(geom.model,geom.data)
        poses.append(np.c_[geom.data.xpos[bs],geom.data.xquat[bs]])
        if side is None:clear.append([min(geom._low(g)for g in gs)for gs in geom.feet])
    return np.asarray(poses)if side is not None else(np.asarray(poses),np.asarray(clear))

def runs(mask):
    out=[];a=None
    for i,on in enumerate(np.r_[mask,False]):
        if on and a is None:a=i
        if not on and a is not None:out.append((a,i-1));a=None
    return out

def project_stance(geom,q,contacts,transform,dt,sole_priority=False):
    q=q.copy();poses,clear=foot_data(geom,q);P=len(q)-1;targets=poses[:,:,:3].copy();vel=np.gradient(poses[:,:,:3],dt,axis=0);cv=np.gradient(clear,dt,axis=0);details=[]
    for side in range(2):
        mask=contacts[:,side];sr=runs(mask);desired_vel=vel[:,side].copy()
        for a,b in sr:
            if a==0 and mask[-1]:
                anchor=(np.linalg.inv(transform)@np.r_[poses[-1,side,:3],1])[:3];height=clear[-1,side]
            elif b==P:anchor=poses[-1,side,:3];height=clear[-1,side]
            else:mid=(a+b)//2;anchor=poses[mid,side,:3];height=max(0.,clear[mid,side])
            targets[a:b+1,side,:2]=anchor[:2]
            targets[a:b+1,side,2]=poses[a:b+1,side,2]-clear[a:b+1,side]+height
            desired_vel[a:b+1,:2]=0;desired_vel[a:b+1,2]=vel[a:b+1,side,2]-cv[a:b+1,side]
            details.append(dict(side=side,start=a,end=b,original_stance_xy_excursion_m=float(np.linalg.norm(np.ptp(poses[a:b+1,side,:2],axis=0)))))
        for a,b in runs(~mask):
            L=max(0,a-1);R=min(P,b+1)
            if L==R:continue
            u=np.arange(L,R+1,dtype=float);u=(u-L)/(R-L);duration=(R-L)*dt
            dL=targets[L,side]-poses[L,side,:3]if mask[L]else np.zeros(3);dR=targets[R,side]-poses[R,side,:3]if mask[R]else np.zeros(3)
            vL=desired_vel[L]-vel[L,side]if mask[L]else np.zeros(3);vR=desired_vel[R]-vel[R,side]if mask[R]else np.zeros(3)
            offset=(2*u**3-3*u*u+1)[:,None]*dL+(u**3-2*u*u+u)[:,None]*duration*vL+(-2*u**3+3*u*u)[:,None]*dR+(u**3-u*u)[:,None]*duration*vR
            sl=slice(a,b+1);targets[sl,side]=poses[sl,side,:3]+offset[a-L:b-L+1]
        # Foot-only floor correction, preserving root/object trajectory and grasp.
        targets[:,side,2]+=np.maximum(0.,-(clear[:,side]+targets[:,side,2]-poses[:,side,2]))
    failures=[];max_pos=0.;max_rot=0.;max_clear=0.;original=q.copy()
    for t,row in enumerate(q):
        for side,word in enumerate(['left','right']):
            js=[i for i,n in enumerate(geom.names)if n.startswith(word+'_')and any(x in n for x in ['hip_','knee_','ankle_'])];assert len(js)==6
            limits=np.array([geom.model.jnt_range[geom.model.joint(geom.names[i]).id]for i in js]);idx=7+np.asarray(js);initial=row[idx].copy();target_R=rotations(poses[t,side,3:7])
            def residual(x):
                row[idx]=x;actual=foot_data(geom,row[None],side=side)[0,side]
                if sole_priority:
                    actual_clear=min(geom._low(gg)for gg in geom.feet[side]);target_clear=clear[t,side]+targets[t,side,2]-poses[t,side,2]
                    return np.r_[50*(actual[:2]-targets[t,side,:2]),50*(actual_clear-target_clear),(target_R*rotations(actual[3:7]).inv()).as_rotvec(),.00001*(x-initial)]
                return np.r_[10*(actual[:3]-targets[t,side]),(target_R*rotations(actual[3:7]).inv()).as_rotvec(),.00001*(x-initial)]
            solved=least_squares(residual,np.clip(initial,limits[:,0]+1e-7,limits[:,1]-1e-7),bounds=(limits[:,0]+1e-8,limits[:,1]-1e-8),max_nfev=100,ftol=1e-10,xtol=1e-10,gtol=1e-10)
            row[idx]=solved.x;actual=foot_data(geom,row[None],side=side)[0,side];pe=float(np.linalg.norm(actual[:2]-targets[t,side,:2]))if sole_priority else float(np.linalg.norm(actual[:3]-targets[t,side]));re=float((target_R*rotations(actual[3:7]).inv()).magnitude());ce=abs(min(geom._low(gg)for gg in geom.feet[side])-(clear[t,side]+targets[t,side,2]-poses[t,side,2]));max_pos=max(max_pos,pe);max_rot=max(max_rot,re);max_clear=max(max_clear,ce)
            if pe>.002 or re>(.1 if sole_priority else .02)or(sole_priority and ce>1e-4):failures.append(dict(frame=t,side=side,position_m=pe,rotation_rad=re,sole_clearance_error_m=ce))
        q[t]=row
    if failures:raise ValueError('stance leg IK infeasible: '+str(failures[:4]))
    final,fc=foot_data(geom,q);endpoint=float(np.max(np.abs(q[[0,-1],7:]-original[[0,-1],7:])))
    if endpoint>1e-4:raise ValueError('stance repair changed endpoint joints: '+str(endpoint))
    for d in details:
        s=d['side'];a=d['start'];b=d['end'];d['repaired_stance_xy_excursion_m']=float(np.linalg.norm(np.ptp(final[a:b+1,s,:2],axis=0)))
    return q,dict(method='bounded leg IK; stance ankle XY and sole clearance fixed; soft original foot-orientation target; Hermite corrections in air'if sole_priority else'bounded leg IK; constant stance ankle XY, constant sole clearance, original foot orientations; Hermite corrections in air',contact_schedule='source geometric proxy, not measured forces',sole_priority=sole_priority,stance_intervals=details,maximum_leg_correction_rad=float(np.max(np.abs(q[:,7:]-original[:,7:]))),maximum_foot_target_error_m=max_pos,maximum_foot_rotation_error_rad=max_rot,maximum_sole_clearance_error_m=max_clear,endpoint_joint_change_max_rad=endpoint,minimum_sole_clearance_m=float(fc.min()),physical_success_inferred=False)
