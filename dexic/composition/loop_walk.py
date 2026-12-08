"""Live-state adapters for H cyclic generator + frozen H2/G1 walkers.
No environment replacement, no physical reset, no training. Native G turn/stop
controllers handle heading outside cycles; each reference cycle is rigid SE2.
"""
import os,sys,math,ast,json,time
from pathlib import Path
import numpy as np
from dexic.composition.common import T, A, sha, save
from dexic.cyclic.cyclic_ref import Reference, CyclicReference, rotations
from dexic.composition.loop_runtime import wrap
class FrozenWalker:
 def __init__(self,runtime):
  import torch
  self.rt=runtime;self.env=runtime.env;self.sc=runtime.scope;self.robot=runtime.snapshot()['robot'];self.dev=self.env.state()[0].device;self.torch=torch;self.prev=torch.zeros(1,29,device=self.dev);self.phase=0;self.counter=0;self.alltrace=[]
  if self.robot=='H2':
   sys.path.insert(0,str(A/'h2-skills-v292'));from walk_ppo_adapter import Walker
   self.checkpoint=A/'h2-skills-v292/walk_ppo/official_seed1/checkpoint_050000.pt';self.actor=Walker(self.checkpoint).to(self.dev).eval();self.refpath=T/'references/h2_body_v242_straight_source.npz';s,e,b=89,137,20
   self.ids=self.env.active_ids[:29];self.home=self.env.robot.data.default_joint_pos.torch[0,self.ids].clone()
   from dexic.world_model.h2.robot import G1_JOINT_NAMES, action_scale
   self.alpha=torch.tensor([action_scale(n) for n in G1_JOINT_NAMES],device=self.dev)
  else:
   import body_tracker.networks as networks
   from body_tracker.networks import Policy
   self.checkpoint=A/'supermimic-vibed-native-v231/full-upstream/logs/v231b_limited/ckpt_010000.pt';ck=torch.load(self.checkpoint,map_location=self.dev,weights_only=False);self.H=ck['args']['hist'];self.K=ck['args']['goal_frames'];networks.AMP_DTYPE=torch.bfloat16 if ck['args'].get('amp')=='bf16' else None
   self.actor=Policy(99,73*self.K,hist=self.H).to(self.dev);self.actor.load_state_dict(ck['pi']);self.actor.eval();self.refpath=T/'references/g1_walk_source.npz';s,e,b=907,984,10;self.ids=self.env.body_ids;self.home=self.env.default_q
   from body_tracker.robot import G1_JOINT_NAMES,action_scale
   self.alpha=torch.tensor([action_scale(n) for n in G1_JOINT_NAMES],device=self.dev)
  self.loop=CyclicReference(Reference.load(self.refpath),s,e,b)
  save(runtime.d/'walker.json',dict(checkpoint=str(self.checkpoint),checkpoint_sha256=sha(self.checkpoint),reference=str(self.refpath),reference_sha256=sha(self.refpath),segment=[s,e],blend_frames=b,policy_protocol='velocity PPO root commands only' if self.robot=='H2' else 'full body tracker transferred to v291 Inspire physical asset',training_updates=0,physics_resets_after_frame0=0))
 def install_recorder(self):
  # Supplement native G traces with complete frame0 and all 50Hz physics states.
  self.capture('frame0');old=self.env.scene.update
  def update(dt):
   old(dt)
   if dt>0:self.capture(('loop '+getattr(self,'current_role','?')) if getattr(self,'running',False) else 'native')
  self.env.scene.update=update
  import atexit
  atexit.register(self.flush)
 def capture(self,stage):
  e=self.env
  row=[e.robot.data.root_link_pose_w.torch[0].cpu().numpy().copy(),e.robot.data.joint_pos.torch[0].cpu().numpy().copy()]
  for x in 'abcdef'[:self.rt.n]:
   ob=self.rt.object(x) if self.robot=='H2' else e.objects[self.rt.ids[x]]
   row.append(ob.data.root_link_pose_w.torch[0].cpu().numpy().copy())
  self.alltrace.append((stage,row));self.counter+=1
 def flush(self):
  if not self.alltrace:return
  data=dict(stage=np.array([r[0] for r in self.alltrace]),root=np.array([r[1][0] for r in self.alltrace]),joint=np.array([r[1][1] for r in self.alltrace]),joint_names=np.array(self.env.robot.joint_names),control_dt_s=.02,physics_pid=os.getpid())
  for i,x in enumerate('abcdef'[:self.rt.n]):data[x]=np.array([r[1][i+2] for r in self.alltrace])
  np.savez_compressed(self.rt.d/'fulltrace.npz',**data)
 def state(self):return self.env.state()
 def hand_contacts(self):
  import warp as wp
  torch=self.torch;solver=self.env.sim.backend_manager._solver;m=solver.mj_model;d=solver.mjw_data
  if not hasattr(self,'handsmask'):
   names=[m.geom(i).name or '' for i in range(m.ngeom)]
   self.handsmask=torch.tensor([any(s in n for s in ('hand','thumb','index','middle','ring','pinky')) and '/Robot/' in n for n in names],device=self.dev)
   self.objmask=torch.tensor(['/Object' in n for n in names],device=self.dev)
   if not bool(self.handsmask.any()) or not bool(self.objmask.any()):raise RuntimeError('missing hand/object geometry masks')
  count=int(wp.to_torch(d.nacon)[0]);gg=wp.to_torch(d.contact.geom)[:count].long();valid=wp.to_torch(d.contact.efc_address)[:count,0]>=0
  if count==0:return False
  a=gg[:,0].clamp(0,m.ngeom-1);b=gg[:,1].clamp(0,m.ngeom-1)
  return bool((valid&((self.handsmask[a]&self.objmask[b])|(self.handsmask[b]&self.objmask[a]))).any())
 def stable(self):
  s=self.state();t=self.torch
  return bool(t.isfinite(s[0]).all() and float(s[0][0,2])>(.5 if self.robot=='H2' else .4) and float(s[1][0,2,2])>.7 and float(t.linalg.vector_norm(s[2][0,:2]))<.12 and float(t.linalg.vector_norm(s[3][0]))<.5)
 def fail(self):
  s=self.state();return not bool(self.torch.isfinite(s[0]).all()) or float(s[0][0,2])<(.55 if self.robot=='H2' else .4) or float(s[1][0,2,2])<(.342 if self.robot=='H2' else .5)
 def tick(self,target):
  e=self.env;e.robot.set_joint_position_target_index(target=target);e.scene.write_data_to_sim();e.sim.step(render=False);e.scene.update(.02);e._update_hand_contact();self.phase+=1
  if self.robot=='G1':self.record_native_loop()
  if self.phase%50==0:
   st=self.state();save(self.rt.d/'loop_progress.json',dict(step=self.phase,physics_pid=os.getpid(),root=st[0][0].cpu().tolist(),up=float(st[1][0,2,2])))
 def record_native_loop(self):
  # Feed actual cyclic frames into unchanged G's native evaluator too. It
  # requires >=10 genuine empty-hand walk frames before C/E interactions.
  sc=self.sc;s=self.state();stage=dict(a=0,b=4,c=8,d=11,e=14)[self.current_role]
  sc['actions'].append(np.asarray(getattr(self,'last_action',np.zeros(29))).copy());sc['contacts'].append(s[6][0,13:15].cpu().numpy().copy());sc['records'].append(np.r_[stage,s[0][0].cpu().numpy(),s[6][0,:7].cpu().numpy(),s[4][0].cpu().numpy()]);sc['poses'].append(self.env.robot.data.root_link_pose_w.torch[0].cpu().numpy().copy());sc['joints'].append(self.env.robot.data.joint_pos.torch[0].cpu().numpy().copy())
  for x in 'abcde':
   object_id=int(sc['motion'].clip_objects[0]) if x=='a' else sc[x+'_id'];sc[x+'poses'].append(self.env.objects[object_id].data.root_link_pose_w.torch[0].cpu().numpy().copy())
 def velocity_step(self,cmd):
  t=self.torch;s=self.state();R=s[1];rt=R.transpose(-1,-2);q=s[4][:,:29];qd=s[5][:,:29]
  if self.robot=='H2':
   cmd=t.as_tensor(cmd,device=self.dev,dtype=t.float32)[None];phase=(self.phase*.02)*(2*math.pi/.6);ph=t.tensor([[math.sin(phase),math.cos(phase)]],device=self.dev)*(cmd.norm(dim=1,keepdim=True)>.1)
   obs=t.cat(((rt@s[3].unsqueeze(-1)).squeeze(-1),-R[:,2,:],cmd,ph,q-self.home,qd,self.prev),1);self.prev=self.actor(obs);target=self.env.robot.data.default_joint_pos.torch.clone();target[:,self.ids]=self.home+self.alpha*self.prev
   for f,d in self.env.follower_pairs:target[:,f]=.8526315789473684*target[:,d]
  else:
   local=(rt@s[3].unsqueeze(-1)).squeeze(-1);grav=-R[:,2,:];self.last_action,tt=self.sc['ctrl'].step(np.asarray(cmd),local[0].cpu().numpy(),grav[0].cpu().numpy(),q[0].cpu().numpy(),qd[0].cpu().numpy());target=self.sc['q'].clone();target[:,self.ids]=t.as_tensor(tt,device=self.dev)
  self.tick(target)
 def entry_step(self,cmd):
  if self.robot!='H2':return self.velocity_step(cmd)
  # Reuse G's successfully trained short approach policy at the loop exit.
  t=self.torch
  if not hasattr(self,'entry_actor'):
   from walk_warm_adapter import Walker
   self.entry_actor=Walker(os.environ['WALK_APPROACH_CHECKPOINT']).to(self.dev).eval();self.entry_prev=t.zeros(1,29,device=self.dev)
  st=self.state();R=st[1];rt=R.transpose(-1,-2);command=t.as_tensor(cmd,device=self.dev,dtype=t.float32)[None];phase=self.phase*.02*(2*math.pi/.6);ph=t.tensor([[math.sin(phase),math.cos(phase)]],device=self.dev) if float(command.norm())>=.1 else t.zeros(1,2,device=self.dev);obs=t.cat(((rt@st[3].unsqueeze(-1)).squeeze(-1),-R[:,2,:],command,ph,st[4][:,:29]-self.sc['defaults'],st[5][:,:29],self.entry_prev),-1);self.entry_prev=self.entry_actor(obs);target=self.sc['q'].clone();target[:,self.ids]=self.sc['defaults']+.25*self.entry_prev;self.tick(target)
 def local(self,e,maxsteps=200,maxdistance=1.):
  t=self.torch;target=np.asarray(e['position'])[:2];s=self.state();dist=np.linalg.norm(target-s[0][0,:2].cpu().numpy())
  if dist>maxdistance:return False
  stable=0;bias=np.zeros(2)
  for k in range(maxsteps):
   s=self.state();delta=target-s[0][0,:2].cpu().numpy();yaw=math.atan2(float(s[1][0,1,0]),float(s[1][0,0,0]));err=wrap(e['yaw']-yaw);c=math.cos(yaw);ss=math.sin(yaw);bias=np.clip(bias+.004*delta,-.18,.18);drive=delta+bias;lx=c*drive[0]+ss*drive[1];ly=-ss*drive[0]+c*drive[1]
   cmd=[float(np.clip(1.3*lx,-.25,.25)),float(np.clip(1.3*ly,-.2,.2)),float(np.clip(1.2*err,-.5,.5))]
   if self.robot=='G1':
    norm=math.hypot(cmd[0],cmd[1])
    if np.linalg.norm(delta)>.04 and 0.<norm<.22:cmd[0]*=.22/norm;cmd[1]*=.22/norm
    cmd[0]/=1.2;cmd[1]/=.8
   if np.linalg.norm(delta)<.035 and abs(err)<.08:cmd=[0.,0.,0.]
   self.entry_step(cmd)
   if self.fail() or self.hand_contacts():return False
   stable=stable+1 if np.linalg.norm(delta)<=.05 and abs(err)<.10 and self.stable() else 0
   if stable>=10:return True
  return False
 def turn(self,heading):
  bias=0.
  for k in range(500):
   s=self.state();yaw=math.atan2(float(s[1][0,1,0]),float(s[1][0,0,0]));err=wrap(heading-yaw);bias=float(np.clip(bias+.01*err,-.2,.2));self.velocity_step([0.,0.,float(np.clip(1.2*err+bias,-.5,.5))])
   if self.fail() or self.hand_contacts():return False
   if abs(err)<.10 and self.stable():return True
  return False
 def g1_cycles(self,n,heading):
  # H's motion_window reused verbatim against its copied body-tracker modules.
  torch=self.torch
  from body_tracker.motion import MotionLib
  from body_tracker.kinematics import G1Kinematics
  from body_tracker.mdp import MDP
  from body_tracker.robot import G1_JOINT_NAMES,default_joint_pos_list
  from body_tracker.rotations import quat_to_mat
  kin=G1Kinematics(self.dev);dev=self.dev;loop=self.loop;bodyidx=list(range(29));scope=dict(np=np,torch=torch,MotionLib=MotionLib,kin=kin,dev=dev,loop=loop,bodyidx=bodyidx,quat_to_mat=quat_to_mat)
  module=ast.parse((T/'vendor/frozen_eval_g1.py').read_text());node=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='motion_window');exec(compile(ast.Module(body=[node],type_ignores=[]),'<copied H motion_window>','exec'),scope);window=scope['motion_window']
  origin=loop.start;motion=window(origin);s=self.state();ref=loop.frame(origin)['qpos'];vnet=loop.frame(loop.start+n*loop.period)['qpos'][:2]-ref[:2];theta=heading-math.atan2(vnet[1],vnet[0]);c=math.cos(theta);ss=math.sin(theta);rot=torch.tensor([[c,-ss,0.],[ss,c,0.],[0.,0.,1.]],device=dev);anchor=s[0][0].clone();pivot=torch.as_tensor(ref[:3],device=dev,dtype=torch.float32)
  def align(m):
   for key in ('root_p','body_p'):setattr(m,key,(getattr(m,key)-pivot)@rot.T+anchor)
   for key in ('root_R','body_R'):setattr(m,key,rot@getattr(m,key))
   for key in ('root_v','root_w','body_v','body_w'):setattr(m,key,getattr(m,key)@rot.T)
   return m
  motion=align(motion);mdp=MDP(kin,motion,torch.tensor(default_joint_pos_list(),device=dev));hist=None;prev=torch.zeros(1,29,device=dev);xi=torch.zeros(1,32,device=dev);completed=0
  for g in range(loop.start,loop.start+n*loop.period):
   f=g-origin
   if f>=48:origin=g;motion=align(window(origin));mdp.motion=motion;f=0
   idx=torch.tensor([f],device=dev);st=self.state();body=(*st[:4],st[4][:,:29],st[5][:,:29]);obs=mdp.obs(body,prev,xi,idx);hist=obs[:,None].repeat(1,self.H,1) if hist is None else torch.cat((hist[:,1:],obs[:,None]),1);act=self.actor(hist,motion.goal(idx,self.K)).clamp(-20,20);self.last_action=act[0].cpu().numpy().copy();target=self.sc['q'].clone();target[:,self.ids]=self.home+self.alpha*act;self.tick(target);prev=act
   now=self.state();height=abs(float(now[0][0,2]-motion.root_p[f+1,2]));tilt=abs(float(now[1][0,2,2]-motion.root_R[f+1,2,2]));completed=(g+1-loop.start)/loop.period
   if self.fail() or height>mdp.cfg.term_height or tilt>mdp.cfg.term_tilt:return completed,'original_body_tracker_termination'
   if self.hand_contacts():return completed,'hand_object_contact_during_empty_walk'
  return completed,None
 def h2_cycles(self,n,heading):
  # H frozen_eval_h2_ppo.py: same reference-derived world velocity plus .4 root feedback.
  t=self.torch;loop=self.loop;first=self.state()[0][0].cpu().numpy().copy();ref=loop.frame(loop.start)['qpos'];delta=loop.frame(loop.start+n*loop.period)['qpos'][:2]-ref[:2];theta=heading-math.atan2(delta[1],delta[0]);c=math.cos(theta);ss=math.sin(theta);R=np.array([[c,-ss,0.],[ss,c,0.],[0.,0.,1.]])
  for i,f in enumerate(range(loop.start,loop.start+n*loop.period)):
   st=self.state();r=loop.frame(f);pos=st[0][0].cpu().numpy();rot=st[1][0].cpu().numpy();goalpos=first+R@(r['qpos'][:3]-ref[:3]);worldv=R@r['qvel'][:3];desired=theta+float(rotations(r['qpos'][3:7]).as_euler('xyz')[2]);yaw=math.atan2(rot[1,0],rot[0,0]);worldcmd=worldv[:2]+.4*(goalpos[:2]-pos[:2]);local=rot.T[:2,:2]@worldcmd;cmd=[float(np.clip(local[0],-.5,1.)),float(np.clip(local[1],-.5,.5)),float(np.clip(r['qvel'][5]+1.2*wrap(desired-yaw),-1.,1.))];self.velocity_step(cmd)
   if self.fail():return (i+1)/loop.period,'original_walker_fall_gate'
   if self.hand_contacts():return (i+1)/loop.period,'hand_object_contact_during_empty_walk'
  return n,None
 def run(self,cmd,e):
  t=self.torch;start=time.monotonic();startpose=self.state()[0][0].cpu().tolist();n=cmd.get('cycles',0);self.running=True;executed=0;reason=None
  if 'stage' in self.sc:self.sc['stage'][0]='loop walk'
  # Original AMP gains for turn/stop; original tracking gains during G1 cycles.
  try:
   if not self.stable():
    for k in range(150):
     self.velocity_step([0.,0.,0.])
     if self.fail():break
     if self.stable():break
   if self.hand_contacts():reason='hand_contact_precondition'
   elif not self.stable():reason='unstable_precondition'
   elif cmd['skill']=='microstep':
    passed=self.local(e,cmd['max_steps'],cmd['max_distance_m']);reason=None if passed else 'microstep_failed'
   else:
    delta=self.loop.frame(self.loop.start+n*self.loop.period)['qpos'][:2]-self.loop.frame(self.loop.start)['qpos'][:2];theta=cmd['heading']-math.atan2(delta[1],delta[0]);bodyheading=theta+float(rotations(self.loop.frame(self.loop.start)['qpos'][3:7]).as_euler('xyz')[2])
    if not self.turn(wrap(bodyheading)):reason='turn_failed'
    else:
     if self.robot=='G1':
      self.env.robot.write_joint_stiffness_to_sim_index(stiffness=self.sc['oldkp'],joint_ids=self.ids,env_ids=self.sc['ids']);self.env.robot.write_joint_damping_to_sim_index(damping=self.sc['oldkd'],joint_ids=self.ids,env_ids=self.sc['ids'])
      executed,reason=self.g1_cycles(n,cmd['heading'])
      self.env.robot.write_joint_stiffness_to_sim_index(stiffness=self.sc['kp'],joint_ids=self.ids,env_ids=self.sc['ids']);self.env.robot.write_joint_damping_to_sim_index(damping=self.sc['kd'],joint_ids=self.ids,env_ids=self.sc['ids'])
     else:executed,reason=self.h2_cycles(n,cmd['heading'])
     if reason is None:
      # Stop first, then bounded local positioning/entry yaw correction.
      for k in range(100):
       self.velocity_step([0.,0.,0.])
       if self.fail():reason='stop_fall';break
       if k>=10 and self.stable():break
      if reason is None and self.robot=='H2' and not self.turn(e['yaw']):reason='entry_turn_failed'
      if reason is None and not self.local(e,250,1.):reason='arrival_or_heading_outside_gate'
  finally:self.running=False;self.flush()
  s=self.state();xy=float(np.linalg.norm(np.array(e['position'])[:2]-s[0][0,:2].cpu().numpy()));yaw=math.atan2(float(s[1][0,1,0]),float(s[1][0,0,0]));yawerr=abs(wrap(e['yaw']-yaw));position_error=float(np.linalg.norm(np.array(e['position'])-s[0][0].cpu().numpy()));passed=reason is None and position_error<=.3 and yawerr<math.pi/12 and self.stable() and not self.hand_contacts()
  walk_post=bool(position_error<=.3 and yawerr<math.pi/12 and self.stable() and not self.hand_contacts());joint_rms=float(t.mean((s[4][0,:29]-e['motion'].q[e['frame']])**2).sqrt());entry_ready=bool(passed and joint_rms<.4)
  if reason in ('arrival_or_heading_outside_gate','microstep_failed') and walk_post:reason='interaction_entry_alignment_incomplete'
  if passed and not entry_ready:reason='interaction_entry_joint_similarity';passed=False
  return dict(passed=bool(passed),walk_postconditions_passed=walk_post,entry_ready=entry_ready,entry_joint_rms_rad=joint_rms,failure_reason=reason if reason else (None if passed else 'postcondition_failed'),cycles_requested=n,cycles_executed=float(executed),arrival_error_m=position_error,arrival_xy_error_m=xy,yaw_error_rad=yawerr,stable=bool(self.stable()),hand_object_contact=self.hand_contacts(),start_root=startpose,end_root=s[0][0].cpu().tolist(),physics_steps=self.counter,wall_s=time.monotonic()-start,physics_pid=os.getpid(),checkpoint_sha256=sha(self.checkpoint))
