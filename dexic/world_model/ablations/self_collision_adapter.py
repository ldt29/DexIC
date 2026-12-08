"""Read original MJWarp contacts without changing hand labels or dynamics."""
from pathlib import Path
import json,os
import torch,warp as wp,mujoco,numpy as np
from mujoco_warp._src.support import contact_force
from dexic.evaluation.grasp_metrics import classify, compute
from dexic.paths import object_obj_path
class ContactAdapter:
 def __init__(self,env,mesh):
  self.env=env;self.sol=env.sim.backend_manager._solver;self.d=self.sol.mjw_data;self.m=self.sol.mj_model;self.device=env.device
  self.names=[self.m.geom(i).name or '' for i in range(self.m.ngeom)]
  self.tags=torch.tensor([classify(n) for n in self.names],device=self.device)
  self.object_index=torch.tensor([next((i for i in range(9) if f'/Object{i}/' in n),-1) for n in self.names],device=self.device) if hasattr(env,'active_object') else torch.where(env.geom_object,0,-1)
  hand_geoms=[i for i,t in enumerate(self.tags.tolist())if t[0]<=1]
  self.phalanx_names=list(dict.fromkeys(self.m.body(int(self.m.geom_bodyid[i])).name for i in hand_geoms))
  self.phalanx_index=torch.tensor([self.phalanx_names.index(self.m.body(int(self.m.geom_bodyid[i])).name)if i in hand_geoms else -1 for i in range(self.m.ngeom)],device=self.device)
  import re
  self.flex=[]
  for j in range(self.m.njnt):
   name=self.m.joint(j).name or ''
   if not re.search(r'([LR])_(thumb|index|middle|ring|pinky)_(proximal_pitch|proximal|intermediate|distal)_joint$|dex5_(left|right)_(Pitch_\d\d[LR]|Roll_12[LR])$',name):continue
   adr=int(self.m.jnt_qposadr[j]);neutral=float(self.m.qpos0[adr]);lo,hi=self.m.jnt_range[j];closed=float(hi if abs(hi-neutral)>=abs(lo-neutral)else lo)
   side=0 if '_L_'in name or 'left'in name else 1
   self.flex.append((side,adr,neutral,1. if closed>=neutral else -1.,max(abs(closed-neutral),1e-9)))
  self.body_ids={}
  for g,i in enumerate(self.object_index.tolist()):
   if i>=0:self.body_ids.setdefault(i,int(self.m.geom_bodyid[g]))
  import trimesh
  from scipy.spatial import ConvexHull
  vertices=np.asarray(trimesh.load(mesh,force='mesh',process=False).vertices)
  try:vertices=vertices[ConvexHull(vertices).vertices]
  except Exception:pass
  self.vertices=torch.tensor(vertices,device=self.device,dtype=torch.float32)
  self.mesh=mesh;self.last=None;self.last_detail=None
  self.mesh_vertices={};self.mesh_paths={}
  if os.environ.get('TASK_S_MIXED_MESH')=='1':
   for name in env.motion.names:
    category=name.split('_')[1]
    path=object_obj_path(category)
    vv=np.asarray(trimesh.load(path,force='mesh',process=False).vertices)
    try:vv=vv[ConvexHull(vv).vertices]
    except Exception:pass
    self.mesh_vertices[category]=torch.tensor(vv,device=self.device,dtype=torch.float32)
    self.mesh_paths[category]=str(path)
 def measure(self,detail=False):
  d=self.d;co=d.contact;env=self.env
  n=int(wp.to_torch(d.nacon)[0]);over=int(wp.to_torch(d.overflow)[0])
  if over or n<0 or n>co.geom.shape[0]:raise RuntimeError(f'unsafe solver contacts: {n=} {over=}')
  geom=wp.to_torch(co.geom)[:n].long();world=wp.to_torch(co.worldid)[:n].long();w=world.clamp(0,env.N-1)
  safe=geom.clamp(0,self.m.ngeom-1);o=self.object_index[safe]
  active=env.active_object[w] if hasattr(env,'active_object') else torch.zeros_like(w)
  obj0=o[:,0]==active;obj1=o[:,1]==active
  mask=(obj0^obj1)&(world>=0)&(world<env.N)&(geom>=0).all(-1)
  ids=torch.where(mask)[0].to(torch.int32).contiguous()
  other=torch.where(obj0,safe[:,1],safe[:,0])[ids.long()];tags=self.tags[other]
  if ids.numel():
   ff=wp.zeros(len(ids),dtype=wp.spatial_vector,device=self.device)
   contact_force(self.sol.mjw_model,d,wp.from_torch(ids,dtype=wp.int32),True,ff)
   force=wp.to_torch(ff)[:,:3]
  else:
   force=torch.empty((0,3),dtype=torch.float32,device=self.device)
  sign=torch.where(obj1[ids.long()],1.,-1.)
  normal=wp.to_torch(co.frame)[ids.long(),0,:]*sign[:,None]
  force=force*sign[:,None];fn=(force*normal).sum(-1).clamp_min(0)
  valid=wp.to_torch(co.efc_address)[ids.long(),0]>=0
  depth=-wp.to_torch(co.dist)[ids.long()]
  metrics=compute(world[ids.long()],tags[:,0],tags[:,1],tags[:,2],normal,force,fn,depth,valid,env.N)
  # Geometry transforms are from the same solver phase as these contacts.
  from dexic.world_model.h2.rotations import quat_to_mat
  bodies=torch.tensor([self.body_ids[i] for i in (env.active_object.tolist() if hasattr(env,'active_object') else [0]*env.N)],device=self.device)
  worlds=torch.arange(env.N,device=self.device)
  p=wp.to_torch(d.xpos)[worlds,bodies];q=wp.to_torch(d.xquat)[worlds,bodies]
  row=quat_to_mat(q)[:,2,:]
  clearance=p[:,2]+(row@self.vertices.T).min(-1).values
  if self.mesh_vertices:
   clips=torch.searchsorted(env.motion.clip_start,env.f,right=True)-1
   for ci,name in enumerate(env.motion.names):
    select=clips==ci
    if bool(select.any()):clearance[select]=p[select,2]+(row[select]@self.mesh_vertices[name.split('_')[1]].T).min(-1).values
  metrics['clearance_m']=clearance
  labels=env.motion.hand_contact_ref[(env.f+1).clamp_max(env.motion.num_frames-1)] if hasattr(env.motion,'hand_contact_ref') else None
  if labels is None:
   # G1 motion labels are obtained by the unchanged analytic MDP contact gate.
   labels=env.motion.contact_signed[(env.f+1).clamp_max(env.motion.num_frames-1)] if hasattr(env.motion,'contact_signed') else torch.ones(env.N,1,device=self.device)
  interaction=labels.reshape(env.N,-1).gt(0).any(-1)
  eligible=(clearance>.02) if os.environ.get('TASK_R_REQUIRES_LIFT','1')=='1' else interaction
  metrics['eligible']=eligible;metrics['reward']=metrics['reward']*eligible
  if detail:
   ph=self.phalanx_index[other];ok=(ph>=0)&valid
   values=torch.zeros(env.N,len(self.phalanx_names),device=self.device)
   values.view(-1).scatter_add_(0,world[ids.long()][ok]*len(self.phalanx_names)+ph[ok],fn[ok])
   metrics['phalanx_hit']=values>1
   metrics['phalanx_normal_force_N']=values
   qp=wp.to_torch(d.qpos);flexion=torch.zeros(env.N,2,device=self.device);normalized=flexion.clone()
   for side in range(2):
    links=[v for v in self.flex if v[0]==side]
    if links:
     rad=torch.stack([(qp[:,adr]-neutral)*sign for _,adr,neutral,sign,scale in links],-1)
     scale=torch.tensor([v[4]for v in links],device=self.device)
     flexion[:,side]=rad.mean(-1);normalized[:,side]=(rad/scale).mean(-1)
   metrics['flexion_rad']=flexion;metrics['flexion_fraction']=normalized
  self.last=metrics
  if detail:
   self.last_detail=dict(world=world[ids.long()].cpu().numpy(),geom=geom[ids.long()].cpu().numpy(),
       normal=normal.cpu().numpy(),force_world=force.cpu().numpy(),normal_force_N=fn.cpu().numpy(),
       depth_m=depth.cpu().numpy(),valid=valid.cpu().numpy(),source=tags.cpu().numpy())
  return metrics
