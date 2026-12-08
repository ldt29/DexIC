"""Frozen G1 pure body tracker, original Newton physics and original termination.
No training. One physical episode/PID, one pre-solver initialization only.
Reference frames advance through a bounded rolling window, never physics reset.
"""
from pathlib import Path
import os,sys,argparse,json,hashlib,time
P=Path(__file__).resolve().parent;A=P.parents[1];R=A.parent
sys.path[:0]=[str(A/'supermimic-vibed-native-v231/full-upstream')]
ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--cycles',type=int,required=True)
ap.add_argument('--seed',type=int,required=True);ap.add_argument('--start-frame',type=int,default=0)
ap.add_argument('--cycle-start',type=int,default=160);ap.add_argument('--cycle-end',type=int,default=220)
ap.add_argument('--blend',type=int,default=10);ap.add_argument('--record',required=True)
ap.add_argument('--reference',default=str(P/'references/g1_walk_source.npz'))
ap.add_argument('--keep-trace',action='store_true')
from isaaclab.app import add_launcher_args,launch_simulation
add_launcher_args(ap);args=ap.parse_args();rec=Path(args.record);rec.parent.mkdir(parents=True,exist_ok=True)
import numpy as np,torch,mujoco,warp as wp
from cyclic_ref import Reference,CyclicReference,velocity
from dexic.world_model.g1.motion import MotionLib
from dexic.world_model.g1.kinematics import G1Kinematics
from dexic.world_model.g1.mdp import MDP,OBS_DIM
from dexic.world_model.g1.env import TrackingSim,make_sim
from dexic.world_model.g1.robot import G1_JOINT_NAMES,default_joint_pos_list
from dexic.world_model.g1.rotations import quat_to_mat,mat_to_quat
from dexic.world_model.g1.networks import Policy
from dexic.world_model.g1 import networks
# Reuse the audited no-fluid scratch initialization guard from v322.
import inspect
import mujoco_warp._src.io as mjwio
_original_create_array=mjwio._create_array
def _zero_fluid(data,spec,sizes,*a,**kw):
 caller=inspect.currentframe().f_back;field=getattr(caller.f_locals.get('f'),'name',None);model=caller.f_locals.get('mjm')
 if caller.f_code.co_name=='put_data' and field=='efm_fluid' and model is not None and model.opt.density==0 and model.opt.viscosity==0 and data is not None:data=np.zeros_like(data)
 return _original_create_array(data,spec,sizes,*a,**kw)
mjwio._create_array=_zero_fluid

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

torch.set_num_threads(1);torch.set_grad_enabled(False);torch.manual_seed(args.seed)
dev=args.device;kin=G1Kinematics(dev);ref=Reference.load(args.reference)
meta=json.loads(Path(args.reference).with_suffix('.json').read_text());names=meta['joint_names']
bodyidx=[names.index(n) for n in G1_JOINT_NAMES]
from robot_reference import MujocoGeometry
geometry=MujocoGeometry(meta['xml'],names)
loop=CyclicReference(ref,args.cycle_start,args.cycle_end,args.blend,geometry)

ck=torch.load(args.checkpoint,map_location=dev,weights_only=False);a_=ck['args'];h=a_['hist'];k=a_['goal_frames']
networks.AMP_DTYPE=torch.bfloat16 if a_.get('amp','none')=='bf16' else None
actor=Policy(OBS_DIM,73*k,hist=h).to(dev);actor.load_state_dict(ck['pi']);actor.eval()


def motion_window(origin,count=96):
 # Include neighbors outside buffer when computing velocity, so rebuilding
 # never introduces one-sided differences into policy goals or rewards.
 rows=[loop.frame(i) for i in range(origin,origin+count)]
 q=np.stack([x['qpos'] for x in rows]);v=np.stack([x['qvel'] for x in rows]);src=np.array([x['source_frame'] for x in rows])
 m=MotionLib.__new__(MotionLib);m.device=dev;m.names=['walk1_subject1'];f=lambda x:torch.as_tensor(x,device=dev,dtype=torch.float32)
 m.root_p=f(q[:,:3]);m.root_R=quat_to_mat(f(q[:,3:7]));m.root_v=f(v[:,:3]);m.root_w=f(v[:,3:6]);m.q=f(q[:,7:][:,bodyidx]);m.qd=f(v[:,6:][:,bodyidx])
 m.body_p,m.body_R,m.body_v,m.body_w=kin.forward(m.root_p,m.root_R,m.root_v,m.root_w,m.q,m.qd)
 rt=m.root_R.transpose(-1,-2);m.root_v_local=(rt@m.root_v[...,None]).squeeze(-1);m.root_w_local=(rt@m.root_w[...,None]).squeeze(-1);m.root_gz=m.root_R[:,2,2]
 m.clip_len=torch.tensor([count],device=dev);m.clip_start=torch.tensor([0],device=dev);m.clip_end=torch.tensor([count-1],device=dev);m.clip_id=torch.zeros(count,dtype=torch.long,device=dev);m.num_frames=count
 m.bin_clip=torch.tensor([0],device=dev);m.bin_start=torch.tensor([0],device=dev);m.num_bins=1;m.frame_bin=torch.zeros(count,dtype=torch.long,device=dev)
 return m

origin=args.start_frame;motion=motion_window(origin);mdp=MDP(kin,motion,torch.tensor(default_joint_pos_list(),device=dev));cfg=make_sim(dev,args)
end_global=loop.start+args.cycles*loop.period
result=dict(pid=os.getpid(),checkpoint=str(Path(args.checkpoint).resolve()),checkpoint_sha256=sha(args.checkpoint),
 cycles_requested=args.cycles,seed=args.seed,start_frame=args.start_frame,segment=[loop.start,loop.end],blend_frames=loop.blend,
 reference_generator='runtime unbounded SE2, 96-frame rolling buffer; rebase reference index only',
 physics_resets_after_first_step=0,training_updates=0,original_termination_preserved=True,device=dev,
 reference_sha256=sha(args.reference),geometry_certified=loop.validation['foot_ground_verified'],reference_validation=loop.validation,validation_note='collision sole height verified during CPU construction; no object')
metrics=[];poses=[];joints=[];objects=[];frames=[];seams=[];window_rebases=0;begin=time.time()
with launch_simulation(cfg,args):
 env=TrackingSim(cfg,1,motion,mdp,eval_mode=True,max_episode_steps=10**9,reset_noise=False)
 env.reset(torch.tensor([0],device=dev),torch.tensor([0],device=dev));env.refresh()
 # Guard every exposed runtime state writer. Only targets/forces may change.
 def forbid(*a,**kw):raise RuntimeError('Forbidden runtime physical state reset/write')
 for obj_,methods in [(env,['reset']),(env.scene,['reset']),(env.robot,['write_root_link_pose_to_sim_index','write_root_link_velocity_to_sim_index','write_joint_position_to_sim_index','write_joint_velocity_to_sim_index']),(env.scene,[])]:
  for method in methods:setattr(obj_,method,forbid)
 solver=env.sim.backend_manager._solver
 model=solver.mj_model
 template=P/'g1_compiled_physics.mjb'
 if not template.exists():mujoco.mj_saveModel(model,str(template))
 result['physics_model_sha256']=sha(template)
 result['runner_sha256']=sha(__file__);result['generator_sha256']=sha(P/'cyclic_ref.py')
 hist=None;first_root=None;reason=[];first_strict_failure=None
 def capture(global_frame,st):
  poses.append(torch.cat((st[0][0],mat_to_quat(st[1])[0])).cpu().numpy().copy())
  joints.append(env.robot.data.joint_pos.torch[0].cpu().numpy().copy())
  frames.append(global_frame)
 capture(origin,env.state())
 while origin+int(env.f[0])<end_global:
  f=int(env.f[0]);global_f=origin+f
  if f>=48:
   origin=global_f;motion=motion_window(origin);mdp.motion=motion;env.motion=motion;env.f.zero_();f=0;window_rebases+=1
  st=env.state();o=mdp.obs(st,env.a_prev,env.xi,env.f)
  hist=o[:,None].repeat(1,h,1) if hist is None else torch.cat((hist[:,1:],o[:,None]),1)
  act=actor(hist,motion.goal(env.f,k)).clamp(-20,20)
  if first_root is None:first_root=st[0][0].cpu().numpy().copy()
  out=env.step(act);st=env.state();idx=int(env.f[0]);global_f=origin+idx
  er=float(torch.sqrt(torch.mean((st[4][0,:29]-motion.q[idx])**2)));rooterr=float(torch.linalg.vector_norm(st[0][0]-motion.root_p[idx]));objerr=0.;z=float(st[0][0,2]);up=float(st[1][0,2,2]);height_err=abs(z-float(motion.root_p[idx,2]));tilterr=abs(up-float(motion.root_R[idx,2,2]))
  metrics.append([global_f,er,rooterr,objerr,z,up,height_err,tilterr])
  capture(global_f,st)
  if first_strict_failure is None and (z<=.5 or up<=.7):first_strict_failure=dict(frame=global_f,root_height=z,upright=up)
  if bool(out['term'][0]):
   if height_err>mdp.cfg.term_height:reason.append('root_height_tracking')
   if tilterr>mdp.cfg.term_tilt:reason.append('root_tilt_tracking')
   if not reason:reason.append('other_original_termination')
   break
  if not torch.isfinite(out['s1']).all():reason=['nonfinite_state'];break
  if len(metrics)%250==0:print('PROGRESS',global_f,end_global,flush=True)
 last=env.state()[0][0].cpu().numpy();finished=origin+int(env.f[0]);survived=max(0.,(finished-loop.start)/loop.period)
 for boundary in range(loop.end,end_global,loop.period):
  local=[x for x in metrics if abs(x[0]-boundary)<=5]
  if local:
   a=np.array(local);seams.append(dict(frame=boundary,cycle=(boundary-loop.start)//loop.period+1,
    joint_rms_peak_rad=float(a[:,1].max()),root_error_peak_m=float(a[:,2].max()),object_error_peak_m=float(a[:,3].max()),samples=len(local)))
 result.update(steps=len(metrics),last_reference_frame=finished,survived_cycles_fraction=min(args.cycles,survived),survived_cycles=int(min(args.cycles,np.floor(survived))),
  completed_requested_cycles=finished>=end_global and not reason,failure_stage=None if not reason else ('prefix' if finished<=loop.start else 'cycle'),first_failure_cycle=None if not reason else (0 if finished<=loop.start else (finished-loop.start-1)//loop.period+1),failure_reasons=reason,
  root_net_displacement_m=float(np.linalg.norm(last[:2]-first_root[:2])),duration_s=len(metrics)*ref.dt,
  average_speed_m_s=float(np.linalg.norm(last[:2]-first_root[:2]))/max(len(metrics)*ref.dt,1e-12),
  first_absolute_standing_gate_failure=first_strict_failure,strict_standing_pass=first_strict_failure is None,
  seams=seams,reference_window_rebases=window_rebases,elapsed_wall_s=time.time()-begin,
  joint_names=list(env.robot.joint_names),robot_body_names=list(env.robot.body_names))
 trajectory=np.asarray(poses)[:,:3];global_frames=np.asarray(frames)
 path_length=float(np.linalg.norm(np.diff(trajectory[:,:2],axis=0),axis=-1).sum())
 result['root_path_length_m']=path_length
 result['mean_planar_speed_m_s']=path_length/max(len(metrics)*ref.dt,1e-12)
 result['average_net_speed_m_s']=result['average_speed_m_s']
 in_cycle=global_frames>=loop.start
 if in_cycle.sum()>=2:
  cycle_trajectory=trajectory[in_cycle];cycle_duration=(int(global_frames[in_cycle][-1])-int(global_frames[in_cycle][0]))*ref.dt
  result['cycle_root_net_displacement_m']=float(np.linalg.norm(cycle_trajectory[-1,:2]-cycle_trajectory[0,:2]))
  result['cycle_duration_s']=cycle_duration
  result['cycle_mean_planar_speed_m_s']=float(np.linalg.norm(np.diff(cycle_trajectory[:,:2],axis=0),axis=-1).sum())/max(cycle_duration,1e-12)
 result['strict_success']=bool(result['completed_requested_cycles'] and result['strict_standing_pass'])
 # Keep scalar telemetry for every denominator; full render states for sampled
 # failures and all candidate successes. No reference animation is recorded.
 np.savez_compressed(str(rec)+'.metrics.npz',metrics=np.array(metrics))
 if args.keep_trace or result['completed_requested_cycles']:
  np.savez_compressed(str(rec)+'.physics.npz',root_pose_wxyz=np.array(poses),joint_pos=np.array(joints),reference_frame=np.array(frames),joint_names=np.array(env.robot.joint_names))
 rec.with_suffix('.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps({k:v for k,v in result.items() if k not in ['seams','joint_names','robot_body_names']}),flush=True)
