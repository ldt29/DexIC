"""Read-only observation at every solver substep; eager execution, solver configuration untouched."""
import os, sys, runpy, json, time
from pathlib import Path
import numpy as np, torch, warp as wp, mujoco
from mujoco_warp._src.support import contact_force
from dexic.world_model.h2.env import TrackingSim
from dexic.world_model.h2.mdp import unflatten_state
record = Path(sys.argv[sys.argv.index('--record') + 1])
stream=open(str(record)+'_substeps.jsonl','w',buffering=1)
old=TrackingSim.step

def step(env,action):
 mgr=env.sim.backend_manager; sol=mgr._solver; d=sol.mjw_data; model=sol.mj_model
 # Graph capture hides intermediate substeps. Eager execution changes dispatch only.
 mgr._cfg.use_cuda_graph=False
 original=mgr._step_solver; frame=int(env.f[0]); ix=0
 if not getattr(env,'_metadata_saved',False):
  env._metadata_saved=True
  names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,j) or '' for j in range(model.nbody)]
  joints=[{'name':mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) or '', 'qpos_address':int(model.jnt_qposadr[j]), 'dof_address':int(model.jnt_dofadr[j]), 'type':int(model.jnt_type[j])} for j in range(model.njnt)]
  mujoco.mj_saveModel(model,str(record)+'_compiled.mjb',None)
  stream.write(json.dumps({'type':'metadata','physical_pid':os.getpid(),'cwd':os.getcwd(),'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'TMPDIR':os.environ.get('TMPDIR'),'cuda_device_count':torch.cuda.device_count(),'requested_start_frame':frame,'gravity':model.opt.gravity.tolist(),'disableflags':int(model.opt.disableflags),'enableflags':int(model.opt.enableflags),'body_names':names,'joint_map':joints,'robot_joint_names':env.robot.joint_names,'active_ids':env.active_ids,'follower_pairs':env.follower_pairs,'origin_world':env.scene.env_origins[0].detach().cpu().tolist(),'initial_qpos':wp.to_torch(d.qpos)[0].cpu().tolist(),'initial_qvel':wp.to_torch(d.qvel)[0].cpu().tolist(),'initial_body_xpos':wp.to_torch(d.xpos)[0].cpu().tolist(),'initial_body_xquat':wp.to_torch(d.xquat)[0].cpu().tolist(),'note':'physics FK from refreshed simulator; body transforms follow solver evaluation phase'},allow_nan=False)+'\n')
 def capture(*args,**kwargs):
  nonlocal ix
  before={'qpos':wp.to_torch(d.qpos)[0].cpu().tolist(),'qvel':wp.to_torch(d.qvel)[0].cpu().tolist(),'body_xpos':wp.to_torch(d.xpos)[0].cpu().tolist()} if frame < 40 else None
  ret=original(*args,**kwargs); ix+=1
  n=int(wp.to_torch(d.nacon)[0]); overflow=int(wp.to_torch(d.overflow)[0]); pairs=[]
  if overflow or n<0 or n>len(wp.to_torch(d.contact.geom)): raise RuntimeError(f'unsafe producer output n={n} overflow={overflow}; no contact consumption')
  if n:
   g=wp.to_torch(d.contact.geom)[:n].cpu().numpy(); addr=wp.to_torch(d.contact.efc_address)[:n,0].cpu().numpy(); ids=wp.array(list(range(n)),dtype=int,device=env.device); forces=wp.zeros(n,dtype=wp.spatial_vector,device=env.device);contact_force(sol.mjw_model,d,ids,True,forces); ff=wp.to_torch(forces)[:n].cpu().numpy()
   for i in range(n):
    g0,g1=map(int,g[i]); names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,j) or '' for j in (g0,g1)]; pairs.append({'geom':names,'efc_valid':bool(addr[i]>=0),'force_contact_frame':ff[i].tolist(),'force_N':float(np.linalg.norm(ff[i,:3]))})
  # MJW qpos/qvel are direct substep snapshots. geom transforms are solver's contact-evaluation phase.
  qpos=wp.to_torch(d.qpos)[0].cpu().tolist();qvel=wp.to_torch(d.qvel)[0].cpu().tolist()
  # Exact lowest point of foot collision geom for meshes and primitives.
  gx=wp.to_torch(d.geom_xpos)[0].cpu().numpy(); gm=wp.to_torch(d.geom_xmat)[0].cpu().numpy().reshape(-1,3,3); feet={'left':[],'right':[]}
  for j in range(model.ngeom):
   nm=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,j) or ''
   side=next((s for s in feet if s+'_ankle_pitch_link' in nm),None)
   if side is None:continue
   typ=int(model.geom_type[j]); size=model.geom_size[j]; z=float(gx[j,2]); R=gm[j]
   if typ==int(mujoco.mjtGeom.mjGEOM_MESH):
    mid=int(model.geom_dataid[j]); adr=int(model.mesh_vertadr[mid]); count=int(model.mesh_vertnum[mid]); verts=model.mesh_vert[adr:adr+count]; low=z+float(np.min(verts @ R[2,:]))
   elif typ==int(mujoco.mjtGeom.mjGEOM_BOX):low=z-float(np.abs(R[2,:])@size)
   elif typ==int(mujoco.mjtGeom.mjGEOM_SPHERE):low=z-float(size[0])
   elif typ==int(mujoco.mjtGeom.mjGEOM_CAPSULE):low=z-float(size[0]+abs(R[2,2])*size[1])
   elif typ==int(mujoco.mjtGeom.mjGEOM_CYLINDER):low=z-float(size[1]*abs(R[2,2])+size[0]*np.linalg.norm(R[2,:2]))
   else:continue
   feet[side].append({'geom':nm,'lowest_world_z_m':low})
  row={'type':'substep','frame_pre':frame,'substep':ix,'dt':float(args[-1]),'overflow':overflow,'qpos':qpos,'qvel':qvel,'contacts':pairs,'foot_geom_lowest_world_z':feet,'before':before,'body_xpos':wp.to_torch(d.xpos)[0].cpu().tolist() if frame < 40 else None,'body_xquat':wp.to_torch(d.xquat)[0].cpu().tolist() if frame < 40 else None,'geom_phase':'solver contact evaluation; may precede final integration'}
  stream.write(json.dumps(row,allow_nan=False)+'\n'); stream.flush()
  if overflow: raise RuntimeError('solver overflow; stopped immediately after preserved substep')
  return ret
 mgr._step_solver=capture
 try:
  pre=env.state(); origin=env.scene.env_origins[0].detach().cpu().tolist(); pw=env.obj.data.root_link_pose_w.torch[0,:3].detach().cpu().tolist(); out=old(env,action);post=unflatten_state(out['s1']); f=int(out['f'][0])+1
  def lst(x):return x.detach().cpu().tolist()
  obj=post[6][0,:3]; ref=env.motion.obj_p[f]; root=post[0][0]; rootref=env.motion.root_p[f]; r=post[1][0]; rr=env.motion.root_R[f]
  row={'type':'control','frame_pre':frame,'frame_post':f,'physical_pid':os.getpid(),'qpos_integrated':wp.to_torch(d.qpos)[0].cpu().tolist(),'qvel_integrated':wp.to_torch(d.qvel)[0].cpu().tolist(),'substeps_seen':ix,'origin_world':origin,'object_world_pre':pw,'object_local_pre':lst(pre[6][0,:3]),'reference_object_pre':lst(env.motion.obj_p[frame]),'object_local_post':lst(obj),'reference_object_post':lst(ref),'object_error_pre_m':float(torch.linalg.vector_norm(pre[6][0,:3]-env.motion.obj_p[frame])),'object_error_post_m':float(torch.linalg.vector_norm(obj-ref)),'root_local_post':lst(root),'root_reference_post':lst(rootref),'root_error_xyz_m':lst(root-rootref),'root_tilt_component_error':float(abs(r[2,2]-rr[2,2])),'root_tilt_rad':float(torch.acos(r[2,2].clamp(-1,1))),'term':bool(out['term'][0]),'state_pre':lst(out['s'][0]),'state_post':lst(out['s1'][0]),'action':lst(out['a'][0]),'active_pd_target':lst(out['wm_a'][0]),'xi':lst(out['xi'][0]),'done':bool(out['done'][0])}
  stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();return out
 finally: mgr._step_solver=original
TrackingSim.step=step
runpy.run_path(os.environ['SOURCE_EVALUATOR'],run_name='__main__')
