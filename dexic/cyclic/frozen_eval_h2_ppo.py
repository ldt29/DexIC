"""v292 object-free velocity PPO, driven by cyclic root velocity/heading.
Auxiliary protocol: the frozen 98D policy has NO qpos reference input. This
tests continuous locomotion from cyclic commands, not full qpos tracking.
Scene, action decoder and observations are reused from v292/walk_ppo/evaluate.py.
"""
from pathlib import Path
import os,sys,json,argparse,hashlib,time,math
P=Path(__file__).resolve().parent;A=P.parents[1]
sys.path[:0]=[str(A/'contact-reward-h2-v270/h2_v13/upstream'),str(A/'h2-skills-v292')]
ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--cycles',type=int,required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--start-frame',type=int,default=0);ap.add_argument('--cycle-start',type=int,required=True);ap.add_argument('--cycle-end',type=int,required=True);ap.add_argument('--blend',type=int,default=20);ap.add_argument('--reference',required=True);ap.add_argument('--record',required=True);ap.add_argument('--keep-trace',action='store_true')
from isaaclab.app import add_launcher_args,launch_simulation
add_launcher_args(ap);args=ap.parse_args()
import numpy as np,torch,mujoco,warp as wp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass,instantiate,replace
from isaaclab_newton.physics import MJWarpSolverCfg,NewtonCfg
from dexic.world_model.h2.robot import DATA_DIR,G1_CFG,G1_JOINT_NAMES,FOLLOWERS,action_scale
from dexic.world_model.h2.rotations import quat_to_mat,mat_to_quat
from walk_ppo_adapter import Walker
from cyclic_ref import Reference,CyclicReference,rotations
# Reuse the established zero-density scratch initialization, without physics changes.
import inspect,mujoco_warp._src.io as io
from mujoco_warp._src.support import contact_force
create=io._create_array
def zero_fluid(data,spec,sizes,*a,**kw):
 c=inspect.currentframe().f_back;m=c.f_locals.get('mjm')
 if c.f_code.co_name=='put_data'and getattr(c.f_locals.get('f'),'name',None)=='efm_fluid'and m is not None and m.opt.density==0 and m.opt.viscosity==0 and data is not None:data=np.zeros_like(data)
 return create(data,spec,sizes,*a,**kw)
io._create_array=zero_fluid
torch.set_num_threads(1);torch.set_grad_enabled(False);torch.manual_seed(args.seed);dev=args.device;DT=.02
ref=Reference.load(args.reference);loop=CyclicReference(ref,args.cycle_start,args.cycle_end,args.blend);actor=Walker(args.checkpoint).to(dev).eval();rec=Path(args.record);rec.parent.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
@configclass
class Scene(InteractiveSceneCfg):
 ground=AssetBaseCfg(prim_path='/World/ground',spawn=sim_utils.GroundPlaneCfg(usd_path=f'{DATA_DIR}/ground/default_ground_plane.usda'))
 robot=replace(G1_CFG,prim_path='{ENV_REGEX_NS}/Robot')
cfg=sim_utils.SimulationCfg(dt=DT,device=dev,physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=4096,nconmax=1024,cone='pyramidal',integrator='implicitfast',use_mujoco_contacts=True),num_substeps=4))
begin=time.time();poses=[];joints=[];frames=[];metrics=[];forces_log=[];commands=[]
with launch_simulation(cfg,args):
 sim=SimulationContext(cfg);scene=instantiate(Scene(num_envs=1,env_spacing=0.,replicate_physics=True));sim.reset();robot=scene['robot'];names=list(robot.joint_names);ids=[names.index(n)for n in G1_JOINT_NAMES];followers=[(names.index(n),names.index(d))for n,d in FOLLOWERS.items()]
 default=robot.data.default_joint_pos.torch[0].clone();home=default[ids].clone();alpha=torch.tensor([action_scale(n)for n in G1_JOINT_NAMES],device=dev);env_ids=torch.tensor([0],device=dev);prev=torch.zeros(1,29,device=dev)
 pose=robot.data.default_root_state.torch[:,:7].clone();initial_yaw=(torch.rand(1,device=dev)-.5)*.1;pose[:,3:6]=0;pose[:,5]=torch.sin(initial_yaw/2);pose[:,6]=torch.cos(initial_yaw/2)
 robot.write_root_link_pose_to_sim_index(root_pose=pose,env_ids=env_ids);robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(1,6,device=dev),env_ids=env_ids);q=default[None].clone();q[:,ids]+=(torch.rand(1,29,device=dev)-.5)*.06
 for f,d in followers:q[:,f]=.8526315789473684*q[:,d]
 robot.write_joint_position_to_sim_index(position=q,env_ids=env_ids);robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q),env_ids=env_ids);robot.set_joint_position_target_index(target=q,env_ids=env_ids);scene.reset(env_ids);scene.update(0.)
 def forbid(*a,**kw):raise RuntimeError('Forbidden post-initialization physical reset/write')
 for o,methods in [(robot,['write_root_link_pose_to_sim_index','write_root_link_velocity_to_sim_index','write_joint_position_to_sim_index','write_joint_velocity_to_sim_index']),(scene,['reset']),(sim,['reset'])]:
  for method in methods:setattr(o,method,forbid)
 def state():
  d=robot.data;p=d.root_link_pose_w.torch;qt=p[:,3:7];R=quat_to_mat(torch.cat((qt[:,3:4],qt[:,:3]),1));return p,R,d.root_link_vel_w.torch,d.joint_pos.torch[:,ids],d.joint_vel.torch[:,ids]
 def capture(f):
  p,R,*_=state();poses.append(torch.cat((p[0,:3],mat_to_quat(R)[0])).cpu().numpy().copy());joints.append(robot.data.joint_pos.torch[0].cpu().numpy().copy());frames.append(f)
 solver=sim.backend_manager._solver;model=solver.mj_model;modelpath=P/'h2_ppo_compiled_physics.mjb'
 if not modelpath.exists():mujoco.mj_saveModel(model,str(modelpath))
 gn=[model.geom(i).name or ''for i in range(model.ngeom)];ground=torch.tensor([model.geom_type[i]==0 for i in range(model.ngeom)],device=dev);footmasks=[torch.tensor(['/'+s+'_ankle_pitch_link/'in n for n in gn],device=dev)for s in ['left','right']]
 first=pose[0,:3].cpu().numpy().copy();reference_start=loop.frame(args.start_frame)['qpos'];yaw0=float(initial_yaw[0]);refyaw0=float(rotations(reference_start[3:7]).as_euler('xyz')[2]);theta=yaw0-refyaw0;T=np.array([[math.cos(theta),-math.sin(theta),0],[math.sin(theta),math.cos(theta),0],[0,0,1]])
 end=loop.start+args.cycles*loop.period;reason=[];strict_failure=None;capture(args.start_frame)
 for f in range(args.start_frame,end):
  p,R,v,q,qd=state();rt=R.transpose(1,2);r=loop.frame(f);goalpos=first+T@(r['qpos'][:3]-reference_start[:3]);worldv=T@r['qvel'][:3];desired_yaw=theta+float(rotations(r['qpos'][3:7]).as_euler('xyz')[2]);yaw=float(torch.atan2(R[0,1,0],R[0,0,0]));yawerr=math.atan2(math.sin(desired_yaw-yaw),math.cos(desired_yaw-yaw))
  # Same command ranges as original v292. Root correction uses measured state;
  # no qpos goal is passed into this velocity-only frozen policy.
  worldcmd=torch.tensor(worldv[:2],device=dev,dtype=torch.float32)+.4*(torch.tensor(goalpos[:2],device=dev,dtype=torch.float32)-p[0,:2]);local=rt[0,:2,:2]@worldcmd;rawcmd=torch.cat((local,torch.tensor([r['qvel'][5]+1.2*yawerr],device=dev,dtype=torch.float32)));cmd=torch.stack((rawcmd[0].clamp(-.5,1.),rawcmd[1].clamp(-.5,.5),rawcmd[2].clamp(-1,1)))[None]
  phase=(f-args.start_frame)*DT*(2*math.pi/.6);phase=torch.tensor([[math.sin(phase),math.cos(phase)]],device=dev)*(cmd.norm(dim=1,keepdim=True)>.1);ang=(rt@v[:,3:6,None]).squeeze(-1);obs=torch.cat((ang,-R[:,2,:],cmd,phase,q-home,qd,prev),1);act=actor(obs);target=default[None].clone();target[:,ids]=home+alpha*act
  for follower,driver in followers:target[:,follower]=.8526315789473684*target[:,driver]
  robot.set_joint_position_target_index(target=target);scene.write_data_to_sim();sim.step(render=False);scene.update(DT);prev=act
  p,R,v,q,qd=state();g=f+1;capture(g);joint_error=float(torch.sqrt(torch.mean((q[0]-torch.tensor(loop.frame(g)['qpos'][7:],device=dev,dtype=q.dtype))**2)));rooterr=float(np.linalg.norm(p[0,:3].cpu().numpy()-goalpos));z=float(p[0,2]);up=float(R[0,2,2]);metrics.append([g,joint_error,rooterr,0.,z,up,0.,0.]);commands.append([g,*cmd[0].cpu().tolist(),*rawcmd.cpu().tolist()])
  d=solver.mjw_data;n=int(wp.to_torch(d.nacon)[0]);overflow=int(wp.to_torch(d.overflow)[0]);peak=[0.,0.]
  if n<0 or n>len(wp.to_torch(d.contact.geom))or overflow:reason=['contact_buffer_overflow'];break
  if n:
   force=wp.zeros(n,dtype=wp.spatial_vector,device=dev);contact_force(solver.mjw_model,d,wp.array(list(range(n)),dtype=int,device=dev),True,force);norm=torch.linalg.vector_norm(wp.to_torch(force)[:,:3],dim=-1);gg=wp.to_torch(d.contact.geom)[:n].long();a=gg[:,0].clamp(0,model.ngeom-1);b=gg[:,1].clamp(0,model.ngeom-1);valid=wp.to_torch(d.contact.efc_address)[:n,0]>=0
   for side,mask in enumerate(footmasks):
    selected=valid&((ground[a]&mask[b])|(ground[b]&mask[a]))
    if bool(selected.any()):peak[side]=float(norm[selected].max())
  forces_log.append([g,*peak,overflow])
  if strict_failure is None and(z<=.5 or up<=.7):strict_failure=dict(frame=g,root_height=z,upright=up)
  if z<.55 or up<.342:reason=['original_walker_fall_gate'];break
  if not torch.isfinite(robot.data.joint_pos.torch).all():reason=['nonfinite'];break
  if len(metrics)%500==0:print('PROGRESS',g,end,flush=True)
 last=poses[-1];duration=len(metrics)*DT;finished=frames[-1];survival=max(0.,(finished-loop.start)/loop.period);path=float(np.linalg.norm(np.diff(np.asarray(poses)[:,:2],axis=0),axis=1).sum());net=float(np.linalg.norm(last[:2]-first[:2]));support=np.asarray(forces_log)[:,1:3]>5.;touch=((~support[:-1])&support[1:]).sum(0)
 seams=[]
 for boundary in range(loop.end,end,loop.period):
  a=np.asarray([x for x in metrics if abs(x[0]-boundary)<=5])
  if len(a):seams.append(dict(frame=boundary,joint_rms_peak_rad=float(a[:,1].max()),root_error_peak_m=float(a[:,2].max()),object_error_peak_m=0.))
 result=dict(pid=os.getpid(),checkpoint=args.checkpoint,checkpoint_sha256=sha(args.checkpoint),cycles_requested=args.cycles,seed=args.seed,start_frame=args.start_frame,segment=[loop.start,loop.end],blend_frames=loop.blend,reference_sha256=sha(args.reference),runner_sha256=sha(__file__),generator_sha256=sha(P/'cyclic_ref.py'),physics_model_sha256=sha(modelpath),joint_names=names,steps=len(metrics),last_reference_frame=finished,survived_cycles_fraction=min(args.cycles,survival),survived_cycles=int(min(args.cycles,survival)),completed_requested_cycles=finished>=end and not reason,failure_stage=None if not reason else('prefix'if finished<=loop.start else'cycle'),first_failure_cycle=None if not reason else(0 if finished<=loop.start else int((finished-loop.start-1)//loop.period+1)),failure_reasons=reason,root_net_displacement_m=net,root_path_length_m=path,duration_s=duration,mean_planar_speed_m_s=path/duration,average_speed_m_s=net/duration,strict_standing_pass=strict_failure is None,first_absolute_standing_gate_failure=strict_failure,strict_success=finished>=end and not reason and strict_failure is None,seams=seams,training_updates=0,physics_resets_after_first_step=0,device=dev,elapsed_wall_s=time.time()-begin,policy_protocol='AUXILIARY frozen v292 velocity PPO; cyclic reference supplies root velocity/heading only',supports_full_reference_tracking=False,policy_phase_period_s=.6,reference_period_s=loop.period*DT,measured_force_touchdowns_left_right=touch.tolist(),force_sampling='50Hz last substep, active foot-ground force norm>5N',source_clip=Path(args.reference).stem)
 np.savez_compressed(str(rec)+'.metrics.npz',metrics=np.asarray(metrics),footforces=np.asarray(forces_log),commands=np.asarray(commands))
 if args.keep_trace or result['completed_requested_cycles']:np.savez_compressed(str(rec)+'.physics.npz',root_pose_wxyz=np.asarray(poses),joint_pos=np.asarray(joints),reference_frame=np.asarray(frames),joint_names=np.asarray(names))
 rec.with_suffix('.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps({k:v for k,v in result.items()if k not in ['joint_names','seams']}))
