"""CPU-only leg vertical-clearance repair, preserving root/object/upper-body.
No ankle XY locking: preserves heel/toe rolling orientation when feasible.
"""
import numpy as np,mujoco
from scipy.optimize import least_squares
from cyclic_ref import rotations
from stance_projector import foot_data

def project_clearance(g,q,contacts,dt,stance_height=0.):
 q=np.asarray(q).copy();original=q.copy();poses,clear=foot_data(g,q);desired=clear.copy()
 # Smooth geometric stance membership to avoid abrupt changes at label edges.
 # Five-frame cosine ramp retains original airborne heights.
 from scipy.ndimage import gaussian_filter1d
 weight=gaussian_filter1d(contacts.astype(float),1.,axis=0,mode='nearest')
 desired=clear*(1-weight)+stance_height*weight;desired=np.maximum(desired,0.)
 failures=[];peaks=dict(xy_m=0.,rotation_rad=0.,clearance_m=0.)
 for t,row in enumerate(q):
  for side,word in enumerate(['left','right']):
   js=np.array([i for i,n in enumerate(g.names)if n.startswith(word+'_')and any(k in n for k in ['hip_','knee_','ankle_'])]);assert len(js)==6
   ids=7+js;initial=row[ids].copy();lim=np.array([g.model.jnt_range[g.model.joint(g.names[i]).id]for i in js]);R=rotations(poses[t,side,3:7])
   def residual(x):
    row[ids]=x;actual=foot_data(g,row[None],side)[0,side];h=min(g._low(gg)for gg in g.feet[side])
    return np.r_[100*(actual[:2]-poses[t,side,:2]),100*(h-desired[t,side]),(R*rotations(actual[3:7]).inv()).as_rotvec(),.00001*(x-initial)]
   sol=least_squares(residual,np.clip(initial,lim[:,0]+1e-7,lim[:,1]-1e-7),bounds=(lim[:,0]+1e-8,lim[:,1]-1e-8),max_nfev=120,ftol=1e-10,xtol=1e-10,gtol=1e-10)
   row[ids]=sol.x;actual=foot_data(g,row[None],side)[0,side];pe=float(np.linalg.norm(actual[:2]-poses[t,side,:2]));re=float((R*rotations(actual[3:7]).inv()).magnitude());ce=float(abs(min(g._low(gg)for gg in g.feet[side])-desired[t,side]))
   peaks['xy_m']=max(peaks['xy_m'],pe);peaks['rotation_rad']=max(peaks['rotation_rad'],re);peaks['clearance_m']=max(peaks['clearance_m'],ce)
   if pe>.002 or re>.02 or ce>.0001:failures.append(dict(frame=t,side=side,xy_m=pe,rotation_rad=re,clearance_error_m=ce))
 if failures:raise ValueError('vertical-only leg IK infeasible: '+str(failures[:5]))
 feet=g(q)['foot_clearance']
 return q,dict(method='bounded leg IK: retain original ankle XY and orientation; smooth stance-weighted sole-height correction; no root/object/arm changes',max_errors=peaks,maximum_leg_joint_correction_rad=float(np.abs(q[:,7:]-original[:,7:]).max()),root_bitwise_unchanged=bool(np.array_equal(q[:,:7],original[:,:7])),minimum_actual_collision_sole_m=float(feet.min()),source_labels_are_geometric_proxies=True,physical_success_inferred=False)
