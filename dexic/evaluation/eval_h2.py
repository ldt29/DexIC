"""Replay a checkpoint with one deterministic reference start, or an RSI start."""
import argparse,sys,json
from pathlib import Path
p=Path(__file__).resolve().parents[2] / 'supermimic-newton-h2-fingers-v264'
here=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--object',choices=['largebox','smallbox','trashcan','clothesstand','tripod','floorlamp','woodchair'],required=True);ap.add_argument('--split',choices=['train','holdout'],required=True);ap.add_argument('--kind',choices=['sm','ppo'],required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--clip',type=int,required=True);ap.add_argument('--rsi',type=int,choices=[0,1,2,3],required=True);ap.add_argument('--record',required=True);ap.add_argument('--data',required=True);ap.add_argument('--start-frame',type=int,default=-1)
sys.path.insert(0,str(here/'upstream'))
from isaaclab.app import add_launcher_args,launch_simulation
add_launcher_args(ap);args=ap.parse_args()
import torch,numpy as np,warp as wp,mujoco
# Isolated evaluator guard: zero unused no-fluid scratch at the actual Warp conversion.
# The solver's put_data may modify MjData after entry, so pre-zeroing MjData is insufficient.
import inspect
import mujoco_warp._src.io as _mjw_io
_original_create_array = _mjw_io._create_array
def _create_array_no_fluid_scratch(data, spec, sizes, *args, **kwargs):
 caller = inspect.currentframe().f_back
 field = getattr(caller.f_locals.get('f'), 'name', None)
 model = caller.f_locals.get('mjm')
 if caller.f_code.co_name == 'put_data' and field == 'efm_fluid' and model is not None and model.opt.density == 0 and model.opt.viscosity == 0 and data is not None:
  data = np.zeros_like(data)
 return _original_create_array(data, spec, sizes, *args, **kwargs)
_mjw_io._create_array = _create_array_no_fluid_scratch
from mujoco_warp._src.support import contact_force
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from dexic.world_model.h2.env import TrackingSim,make_sim
from dexic.world_model.h2.kinematics import G1Kinematics
from dexic.world_model.h2.motion import MotionLib
from dexic.world_model.h2.mdp import MDP,OBS_DIM,unflatten_state
from dexic.world_model.h2.robot import default_joint_pos_list
from dexic.world_model.h2.rotations import mat_to_quat,quat_to_mat,rot_angle_sq
from dexic.world_model.h2.networks import Policy
from dexic.world_model.h2 import networks
dev=args.device;torch.manual_seed(262);kin=G1Kinematics(dev);data=Path(args.data);motion=MotionLib.from_dir(str(data/'motions'),kin,dev);mdp=MDP(kin,motion,torch.tensor(default_joint_pos_list(),device=dev));cfg=make_sim(dev,args)
ck=torch.load(args.checkpoint,map_location=dev,weights_only=False)
if args.kind=='sm':
 a_=ck['args'];h=a_['hist'];k=a_['goal_frames'];networks.AMP_DTYPE=torch.bfloat16 if a_.get('amp','none')=='bf16' else None
 actor=Policy(OBS_DIM,132*k,hist=h).to(dev);actor.load_state_dict(ck['pi'])
else:
 h=10;k=10;td=TensorDict({'policy':torch.zeros(1,h*OBS_DIM+1320,device=dev)},batch_size=[1]);actor=MLPModel(td,{'actor':['policy']},'actor',61,hidden_dims=[1024,512,256],obs_normalization=True,distribution_cfg={'class_name':'GaussianDistribution','init_std':0.5}).to(dev);actor.load_state_dict(ck['actor'])
actor.eval();length=int(motion.clip_len[args.clip]);start=int(motion.clip_start[args.clip]);rng=np.random.default_rng(262000+args.clip*17+args.rsi);offset=0 if args.rsi==0 else int(rng.integers(0,length-1));offset = args.start_frame if args.start_frame >= 0 else offset; first=start+offset
with launch_simulation(cfg,args):
 env=TrackingSim(cfg,1,motion,mdp,eval_mode=True,max_episode_steps=length+1);env.reset_noise=False;env.reset(torch.tensor([0],device=dev),torch.tensor([first],device=dev));env.refresh();solver=env.sim.backend_manager._solver; model=solver.mj_model
 names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or '' for i in range(model.ngeom)]
 masks=[torch.tensor([('/dex5_'+side+'_') in n for n in names],device=dev) for side in ('left','right')]+[env.geom_left,env.geom_right]
 assert all(bool(m.any()) for m in masks)
 ground_mask=torch.tensor([int(model.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_PLANE) for i in range(model.ngeom)],device=dev);assert bool(ground_mask.any())
 hand_names=[name for name in env.robot.body_names if name.startswith(('dex5_', 'L_thumb_', 'R_thumb_', 'L_index_', 'R_index_', 'L_middle_', 'R_middle_', 'L_ring_', 'R_ring_', 'L_pinky_', 'R_pinky_'))]
 hand_set=set(hand_names)
 geom_hand=[next((part for part in reversed(x.split('/')) if part in hand_set),None) for x in names]
 phalanx_masks={name:torch.tensor([n==name for n in geom_hand],device=dev) for name in hand_names}
 labelled_phalanx_hits=0; lift_errors=[]; phalanx_hits={name:0 for name in phalanx_masks}; finger_vel=[]; finger_delta=[]; relative_speeds=[]; prev_action=None; weave_scores=[]; opposition_scores=[]
 ref=np.load(data/'references'/(motion.names[args.clip]+'.npz'));hand_labels=ref['hand_contact']; hist=None;ret=0.;errs=[];orient=[];joint=[];body=[];tilt=[];slip=[];ground_slip=[];reasons=[]
 count=np.zeros((4,4),dtype=int);traj={x:[] for x in ['root_p','root_quat','q','object','f','alive','state','next_state','action','xi','done','hand_object_hit','hand_label','wrist_object_rel_speed','phalanx_hit','object_step_displacement']}
 with torch.no_grad():
  while not bool(env.done_eval.all()):
   S=env.state();o=mdp.obs(S,env.a_prev,env.xi,env.f);hist=o[:,None].repeat(1,h,1) if hist is None else torch.cat((hist[:,1:],o[:,None]),1);goal=motion.goal(env.f,k)
   act=actor(hist,goal) if args.kind=='sm' else actor(TensorDict({'policy':torch.cat((hist.flatten(1),goal),1)},batch_size=[1]))
   act=act.clamp(-20,20)
   for name,val in [('root_p',S[0]),('root_quat',mat_to_quat(S[1])),('q',S[4]),('object',S[6]),('f',env.f),('alive',~env.done_eval)]:traj[name].append(val.cpu().clone())
   out=env.step(act);
   for key, val in [('state',out['s']),('next_state',out['s1']),('action',out['a']),('xi',out['xi']),('done',out['done'])]: traj[key].append(val.cpu().clone())
   ret+=float(out['r'][0]);s=unflatten_state(out['s1']);f=out['f']+1;local=int(f[0]-start)
   err=torch.linalg.vector_norm(s[6][:,:3]-motion.obj_p[f],dim=-1);errs.append(float(err[0]));orient.append(float(rot_angle_sq(quat_to_mat(s[6][:,3:7]),motion.obj_R[f]).clamp_min(0).sqrt()[0]))
   joint.append(float((s[4][:,:29]-motion.q[f]).abs().mean())); finger_vel.append(s[5][0,29:].cpu().numpy().copy()); finger_delta.append(float((out['a'][0,29:] - out['a_prev'][0,29:]).abs().mean())); bp,bR,bv,_=kin.forward(*s[:4],s[4][:,:29],s[5][:,:29]);body.append(float(torch.linalg.vector_norm(bp-motion.body_p[f],dim=-1).mean()));tilt.append(torch.acos(bR[0,mdp.foot_idx,2,2].clamp(-1,1)).cpu().numpy().tolist())
   foot_p=bp[0,mdp.foot_idx];foot_v=bv[0,mdp.foot_idx]; grounded=foot_p[:,2]<.16
   if grounded.any():slip.extend(torch.linalg.vector_norm(foot_v[grounded,:2],dim=-1).cpu().tolist())
   strengths={};phalanx_step={name:False for name in phalanx_masks}
   contacts=solver.mjw_data.contact; n=int(wp.to_torch(solver.mjw_data.nacon)[0]);hits=[False]*4
   if n:
    geom=wp.to_torch(contacts.geom)[:n].long();g0=geom[:,0].clamp(0,len(names)-1);g1=geom[:,1].clamp(0,len(names)-1);valid=wp.to_torch(contacts.efc_address)[:n,0]>=0
    ids=wp.array(list(range(n)),dtype=int,device=dev); forces=wp.zeros(n,dtype=wp.spatial_vector,device=dev);contact_force(solver.mjw_model,solver.mjw_data,ids,True,forces);force=wp.to_torch(forces)[:n,:3]
    for i,mask in enumerate(masks[2:]):
     sel=valid & ((ground_mask[g0]&mask[g1]) | (ground_mask[g1]&mask[g0])); grounded_force=bool((torch.linalg.vector_norm(force,dim=-1)[sel]>1).any())
     if grounded_force:ground_slip.append(float(torch.linalg.vector_norm(foot_v[i,:2])))
    strengths={}
    for name,mask in phalanx_masks.items():
     sel=valid & ((env.geom_object[g0]&mask[g1]) | (env.geom_object[g1]&mask[g0])); phalanx_step[name]=bool((torch.linalg.vector_norm(force,dim=-1)[sel]>1).any()); phalanx_hits[name]+=int(phalanx_step[name]); strengths[name]=float((torch.linalg.vector_norm((force[sel] * torch.where(env.geom_object[g0[sel]],1.,-1.)[:,None]).sum(0))/5).clamp(0,1))
    for i,mask in enumerate(masks):
     sel=valid & ((env.geom_object[g0]&mask[g1]) | (env.geom_object[g1]&mask[g0]));hits[i]=bool((torch.linalg.vector_norm(force,dim=-1)[sel]>1).any())
   active_names=[name for name in phalanx_masks if (name.startswith(('dex5_left_', 'L_')) and hand_labels[local,0]) or (name.startswith(('dex5_right_', 'R_')) and hand_labels[local,1])]
   labelled_phalanx_hits += sum(int(phalanx_step[n]) for n in active_names if 'palm' not in n.lower())
   if local>0 and hand_labels[local].any() and ref['object_pos'][local,2]-ref['object_pos'][local-1,2] > .0002:
    lift_errors.append(abs(float(s[6][0,2])-float(ref['object_pos'][local,2])))
   weave_scores.append(float(np.mean([strengths.get(name,0.) for name in active_names])) if n and active_names else 0.)
   opposition_scores.append(float(out['terms']['contact_opp'][0]/.02))
   labelled=hand_labels[local].astype(bool)
   wrist_pos=bp[0,mdp.wrist_idx]; obj=s[6][0]; rigid_v=obj[7:10]+torch.cross(obj[10:13].expand_as(wrist_pos),wrist_pos-obj[:3],dim=-1)
   rel=torch.linalg.vector_norm(bv[0,mdp.wrist_idx]-rigid_v,dim=-1).cpu().numpy()
   relative_speeds.extend(rel[labelled].tolist())
   traj['hand_object_hit'].append(torch.tensor([hits[:2]],dtype=torch.bool))
   traj['hand_label'].append(torch.from_numpy(labelled.copy()).unsqueeze(0))
   traj['wrist_object_rel_speed'].append(torch.from_numpy(rel.copy()).unsqueeze(0))
   traj['phalanx_hit'].append(torch.tensor([[phalanx_step[name] for name in phalanx_masks]],dtype=torch.bool))
   traj['object_step_displacement'].append((s[6][:,:3]-S[6][:,:3]).norm(dim=-1).cpu())
   labels=list(hand_labels[local].astype(bool))+list((motion.obj_contact[f][0]>.5).cpu().numpy())
   for i,(label,hit) in enumerate(zip(labels,hits)):count[i,0 if label and hit else 1 if label else 2 if hit else 3]+=1
   if bool(out['term'][0]):
    if abs(float(s[0][0,2]-motion.root_p[f][0,2]))>mdp.cfg.term_height:reasons.append('root_height')
    if abs(float(s[1][0,2,2]-motion.root_R[f][0,2,2]))>mdp.cfg.term_tilt:reasons.append('root_tilt')
    if float(err[0])>float(__import__('os').environ.get('H2_TERM_OBJECT_M','0.25')):reasons.append('object_pos')
   env.f=torch.minimum(env.f,motion.clip_end[motion.clip_id[env.f]]-1)
 steps=len(errs);remaining=length-1-offset;complete=steps>=remaining and not bool(env.failed_eval[0]);rec=Path(args.record);rec.parent.mkdir(parents=True,exist_ok=True)
 result={'clip':motion.names[args.clip],'split':args.split,'object':args.object,'start_offset':offset,'rsi':args.rsi,'steps':steps,'remaining_steps':remaining,'survival_fraction':steps/remaining,'completion':complete,'return':ret,'object_position_error_m':float(np.mean(errs)),'object_rotation_error_rad':float(np.mean(orient)),'joint_mae_rad':float(np.mean(joint)),'body_mpjpe_m':float(np.mean(body)),'foot_tilt_rad':float(np.mean(tilt)),'foot_slip_height_gated_m_s':float(np.mean(slip)) if slip else None,'foot_slip_contact_m_s':float(np.mean(ground_slip)) if ground_slip else None,'termination':reasons,'finger_acceleration_rms_rad_s2':float(np.sqrt(np.mean((np.diff(np.asarray(finger_vel),axis=0)/.02)**2))) if len(finger_vel)>1 else None,'finger_action_delta_mean_abs':float(np.mean(finger_delta)), 'weave_contact_score_mean':float(np.mean(weave_scores)), 'opposition_mean':float(np.mean(opposition_scores)), 'per_phalanx_contact_hit_steps':phalanx_hits,'per_phalanx_collision_geom_count':{k:int(v.sum()) for k,v in phalanx_masks.items()},'contact_counts_tp_fn_fp_tn':count.tolist(),'contact_definition':'any contact pair >1 N in final substep; left/right hand geometry then left/right ankle geometry','foot_slip_definition':'tracked ankle xy speed when a foot-ground contact pair exceeds 1 N in final substep; height-gated proxy also reported'}
 result['labelled_wrist_object_relative_speed_mean_m_s']=float(np.mean(relative_speeds)) if relative_speeds else None
 result['labelled_wrist_object_relative_speed_median_m_s']=float(np.median(relative_speeds)) if relative_speeds else None
 result['labelled_wrist_object_relative_speed_samples']=len(relative_speeds)
 result['relative_speed_note']='wrist velocity relative to rigid object velocity at wrist; not contact-point slip'
 result['labelled_fraction_speed_below_0_2']=float(np.mean(np.array(relative_speeds)<.2)) if relative_speeds else None
 result['labelled_phalanx_hit_samples']=labelled_phalanx_hits
 result['lift_height_error_m']=float(np.mean(lift_errors)) if lift_errors else None
 labeled_hit=torch.stack(traj['hand_object_hit']) & torch.stack(traj['hand_label'])
 result['labelled_hand_hit_samples']=int(labeled_hit.sum())
 result['labelled_hand_hit_relative_speed_mean_m_s']=float(torch.stack(traj['wrist_object_rel_speed'])[labeled_hit].mean()) if labeled_hit.any() else None
 frame_hit=labeled_hit.any(-1)
 displacement=torch.stack(traj['object_step_displacement'])
 result['object_displacement_on_labelled_hand_hit_steps_m']=float(displacement[frame_hit].sum())
 result['contact_motion_note']='summed object displacement on hit steps includes reset transients and does not establish causality'
 if args.kind=='sm':
  from dexic.world_model.h2.networks import WorldModel
  from dexic.world_model.h2.mdp import normalize_xi
  from dexic.world_model.h2.robot import G1_JOINT_NAMES,FINGER_NAMES,FOLLOWERS,action_scale
  wm=WorldModel().to(dev);wm.load_state_dict(ck['wm']);wm.eval()
  sx=torch.stack(traj['state']).to(dev);nx=torch.stack(traj['next_state']).to(dev);acts=torch.stack(traj['action']).to(dev);xis=torch.stack(traj['xi']).to(dev);frames=torch.stack(traj['f']).to(dev).long()
  alpha=torch.tensor([action_scale(n) for n in G1_JOINT_NAMES],device=dev);default=torch.tensor(default_joint_pos_list(),device=dev)
  def hand_points(state):
   pp,rr,_,_=kin.forward(*state[:4],state[4][...,:29],state[5][...,:29])
   angles=dict(zip(FINGER_NAMES,state[4][...,29:].unbind(-1)));angles.update(zip(FOLLOWERS,state[7].unbind(-1)))
   _,geom=mdp.hand_fk(pp[...,mdp.wrist_idx,:],rr[...,mdp.wrist_idx,:,:],angles)
   return torch.stack([geom[name] for side in ('left','right') for name in mdp.hand_body_names[side]],-2)
  diagnostics={}
  with torch.no_grad():
   for horizon in (1,8,16):
    count=steps-horizon+1
    if count<=0:continue
    idx=torch.arange(count,device=dev); pred=unflatten_state(sx[idx,0])
    for j in range(horizon):
     x=xis[idx+j,0]; aa=acts[idx+j,0]; fr=frames[idx+j,0]
     targets=torch.cat((default+x[...,1:30]+alpha*aa[...,:29],motion.finger_q[fr]+.25*aa[...,29:]),-1)
     pred=wm.step(pred,targets,normalize_xi(x))
    target=unflatten_state(nx[idx+horizon-1,0]);gerr=(hand_points(pred)-hand_points(target)).norm(dim=-1)
    diagnostics[str(horizon)]={'windows':count,'follower_position_rmse_rad':float((pred[7]-target[7]).square().mean().sqrt()),'follower_velocity_rmse_rad_s':float((pred[8]-target[8]).square().mean().sqrt()),'phalanx_mean_error_m':float(gerr.mean()),'phalanx_max_error_m':float(gerr.max()),'per_phalanx_mean_error_m':dict(zip([side+':'+name for side in ('left','right') for name in mdp.hand_body_names[side]],gerr.mean(0).cpu().tolist()))}
  result['wm_prediction']=diagnostics
 rec.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n');np.savez_compressed(rec,names=np.array(motion.names),phalanx_names=np.array(list(phalanx_masks)),selected_clip=np.array(args.clip),**{key:torch.stack(v).numpy() for key,v in traj.items()},ref_root_p=motion.root_p.cpu().numpy(),ref_root_R=motion.root_R.cpu().numpy(),ref_q=motion.q.cpu().numpy(),ref_obj_p=motion.obj_p.cpu().numpy(),ref_obj_R=motion.obj_R.cpu().numpy(),clip_start=motion.clip_start.cpu().numpy(),clip_len=motion.clip_len.cpu().numpy());print(json.dumps(result),flush=True)
