"""Task J composition glue; original G gates and H frozen policy numerics."""
import os,math,time,json
from pathlib import Path
import numpy as np
from dexic.composition.common import T, A, save, now
from dexic.composition.loop_plan import resume, InvalidPlan

def wrap(x):return math.atan2(math.sin(x),math.cos(x))

class LoopRuntime:
 def loop_registry(self,catalog):
  return dict(catalog,skills=catalog['skills']+[dict(name='walk_cycles',signature='walk_cycles(n, heading)',preconditions=['all hand-object contacts absent','upright stable'],postconditions=['root XY to registered entry <=0.3 m','entry yaw error <15deg','upright stable','empty hands'],turn='existing velocity/AMP turn-in-place before cycles and after stopping',frozen_policy='H2 v292 50000 velocity PPO (root-command auxiliary)' if self.snapshot()['robot']=='H2' else 'G1 walk10000 body reference tracker',retries='GPT may call microstep() <=2, <=200 steps each, only within 1m')])
 def entry(self,key):
  import torch
  from dexic.world_model.h2.rotations import quat_to_mat
  sc=self.scope;robot=self.snapshot()['robot']
  stand=key=='abcdef'[self.n-1]
  if robot=='H2':m=sc['bm'] if stand else sc['motion'];f=int(sc['bf']) if stand else int(sc['first']);ob=self.object(key)
  else:m=sc['motion' if key=='a' else 'motion_'+key];f=int(m.clip_start[0]);ob=self.env.objects[self.ids[key]]
  pose=ob.data.root_link_pose_w.torch[0];actual=quat_to_mat(torch.cat((pose[6:7],pose[3:6])));ref=m.obj_R[f];theta=math.atan2(float(actual[1,0]),float(actual[0,0]))-math.atan2(float(ref[1,0]),float(ref[0,0]));c=math.cos(theta);s=math.sin(theta);rot=torch.tensor([[c,-s,0.],[s,c,0.],[0.,0.,1.]],device=pose.device,dtype=pose.dtype)
  p=pose[:3]+rot@(m.root_p[f]-m.obj_p[f]);R=rot@m.root_R[f]
  # Same transform also predicts native interaction endpoint; departure is approximate.
  clip=int(m.clip_id[f]);last=int(m.clip_start[clip])+int(m.clip_len[clip])-1
  exitp=pose[:3]+rot@(m.root_p[last]-m.obj_p[f])
  return dict(position=p.detach().cpu().tolist(),yaw=math.atan2(float(R[1,0]),float(R[0,0])),exit_position=exitp.detach().cpu().tolist(),motion=m,frame=f,rotation=rot)
 def with_routes(self,snapshot):
  robot=snapshot['robot'];stride=.591267 if robot=='H2' else .951699
  routes={};previous=snapshot['root_xyz']
  for obj in snapshot['objects']:
   e=self.entry(obj['id']);staging=np.array(e['position'])[:2]-(.6*np.array([math.cos(e['yaw']),math.sin(e['yaw'])]) if robot=='H2' else 0.);delta=staging-np.array(previous)[:2];dist=float(np.linalg.norm(delta));routes[obj['id']]=dict(staging_xy=staging.tolist(),staging_offset_m=.6 if robot=='H2' else 0.,entry_position=e['position'],entry_yaw=e['yaw'],estimated_previous_exit=previous,distance_m=dist,suggested_cycles=max(1,min(60,int(math.floor(max(.1,dist)/stride)) if robot=='H2' else int(round(max(.1,dist-.2)/stride)))),suggested_heading=round(math.atan2(delta[1],delta[0]),6),nominal_stride_m=stride)
   previous=e['exit_position']
  return dict(snapshot,routes=routes,task=snapshot['task']+' 物体间采用空手循环走路，选择每段周期数与世界朝向；到达失败可微调两次；交互失败终止。')
 def bind_routes(self):
  def provider(object_id):
   e=self.entry(object_id);loop=self.loopwalker.loop;start=self.env.state()[0][0].cpu().numpy();target=np.array(e['position'])[:2]
   if self.snapshot()['robot']=='H2':target=target-.6*np.array([math.cos(e['yaw']),math.sin(e['yaw'])])
   delta=target-start[:2];distance=float(np.linalg.norm(delta));origin=loop.frame(loop.start)['qpos'][:2];lengths=[float(np.linalg.norm(loop.frame(loop.start+n*loop.period)['qpos'][:2]-origin)) for n in range(1,31)];n=min(range(1,31),key=lambda n:abs(lengths[n-1]-distance));heading=math.atan2(delta[1],delta[0]);route=dict(cycles=n,heading=heading,root=start.tolist(),staging_xy=target.tolist(),distance_m=distance,cycle_total_displacement_m=lengths[n-1]);self.event('live_route_resolved',object=object_id,route=route);return route
  self.api.route_provider=provider
 def setup_loop(self):
  from loop_walk import FrozenWalker
  self.loopwalker=FrozenWalker(self);self.pending_seam=None;self.loop_results=[]
  self.initial_loop_state=self.snapshot();self.loopwalker.install_recorder()
  old=self.env.step
  def step(a):
   if self.pending_seam:
    self.seam(self.pending_seam);self.pending_seam=None
   return old(a)
  self.env.step=step
  # Every runtime write/reset is forbidden after the actual episode frame0.
  def forbid(*a,**kw):raise RuntimeError('task_j forbids post-frame0 state writes/resets')
  for ob in [self.env.robot,*([self.env.scene['obj'],*[self.env.scene['obj_'+x] for x in 'bc'[:self.n-1]]] if self.snapshot()['robot']=='H2' else list(self.env.objects.values()) if isinstance(self.env.objects,dict) else list(self.env.objects))]:
   for method in ['write_root_link_pose_to_sim_index','write_root_link_velocity_to_sim_index','write_joint_position_to_sim_index','write_joint_velocity_to_sim_index']:
    if hasattr(ob,method):setattr(ob,method,forbid)
  for ob in [self.env,self.env.scene,self.env.sim]:
   if hasattr(ob,'reset'):setattr(ob,'reset',forbid)
 def dispatch_walks(self,role):
  count=0
  while self.active and self.active['skill'] in ('walk_cycles','microstep'):
   cmd=self.active;count+=1
   if count>3:raise InvalidPlan('walk_retry_budget')
   e=self.entry(cmd['object']);self.event('walk_dispatch',role=role,command=cmd,target={k:v for k,v in e.items() if k in ('position','yaw')})
   if os.environ.get('TASK_J_NO_LOOP')=='1':
    outcome=dict(passed=True,ablation='no cyclic locomotion; unchanged original short approach follows',cycles_requested=cmd.get('cycles',0),cycles_executed=0)
   else:
    self.loopwalker.current_role=role;outcome=self.loopwalker.run(cmd,e)
   outcome.update(object_id=cmd['object'],skill=cmd['skill']);self.loop_results.append(outcome);save(self.d/'walk_segments.json',self.loop_results);self.event('walk_feedback',role=role,command=cmd,**{k:v for k,v in outcome.items() if k!='physics_pid'})
   try:self.active=resume(self.g,outcome['passed'])
   except StopIteration:
    self.active=None;raise InvalidPlan('generated_abort_after_walk_failure')
   if not outcome['passed'] and self.active['skill'] not in ('microstep',):raise InvalidPlan('failed_walk_cannot_dispatch_interaction')
  if self.snapshot()['robot']=='H2' and hasattr(self.loopwalker,'entry_prev'):self.scope['prev']=self.loopwalker.entry_prev.clone()
  self.pending_seam=role
 def seam(self,role):
  import torch
  st=self.env.state();m=self.env.motion;f=int(self.env.f[0]);q=st[4][0,:29];qd=st[5][0,:29];root=st[0][0]
  err=dict(root_position_delta_m=(root-m.root_p[f]).cpu().tolist(),root_position_error_m=float(torch.linalg.vector_norm(root-m.root_p[f])),joint_delta_rad=(q-m.q[f]).cpu().tolist(),joint_rms_rad=float(torch.mean((q-m.q[f])**2).sqrt()),joint_velocity_delta_rad_s=(qd-m.qd[f]).cpu().tolist(),linear_velocity_delta_m_s=(st[2][0]-m.root_v[f]).cpu().tolist(),angular_velocity_delta_rad_s=(st[3][0]-m.root_w[f]).cpu().tolist(),root_xy_speed_m_s=float(torch.linalg.vector_norm(st[2][0,:2])),upright=float(st[1][0,2,2]),root_height_m=float(root[2]),entry_frame=f)
  self.event('walking_to_interaction_seam',role=role,**err)
  save(self.d/('seam_'+role+'.json'),err)
