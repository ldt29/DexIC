import argparse, os, sys, json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--setting',choices=['multi_movable'],required=True);p.add_argument('--motion_dir',required=True);p.add_argument('--method',choices=['sm','ppo'],required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--record');p.add_argument('--starts-json');args,unknown=p.parse_known_args()
here=Path(__file__).resolve().parent;P=here.parent/'supermimic-newton-g1-scale-v263';sys.path.insert(0,str(P/'multi/upstream' if os.environ.get('FIXED_FINGERS')=='1' else here/'g1_gain_target/upstream'));sys.argv=[sys.argv[0],*unknown]
from isaaclab.app import add_launcher_args,launch_simulation
q=argparse.ArgumentParser();add_launcher_args(q);simargs=q.parse_args()
import torch,numpy as np,warp as wp,mujoco,mujoco_warp as mjw
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from dexic.world_model.g1.env import TrackingSim,make_sim
from dexic.world_model.g1.kinematics import G1Kinematics
from dexic.world_model.g1.motion import MotionLib
from dexic.world_model.g1.mdp import MDP,OBS_DIM,MAX_STEP_REWARD
from dexic.world_model.g1.robot import default_joint_pos_list
from dexic.world_model.g1.networks import Policy
from dexic.world_model.g1.rotations import mat_to_quat,quat_to_mat,rot_angle_sq
from dexic.world_model.g1 import networks
torch.manual_seed(263);root=P.parent/'supermimic-weave-g1-v238/step3';dev='cuda:0';kin=G1Kinematics(dev);motion=MotionLib.from_dir(args.motion_dir,kin,dev);mdp=MDP(kin,motion,torch.tensor(default_joint_pos_list(),device=dev));cfg=make_sim(dev,simargs)
rng=np.random.default_rng(263); indices=np.repeat(np.arange(len(motion.names)),4); starts_map=json.loads(Path(args.starts_json).read_text()) if args.starts_json else {}; starts=np.array([starts_map[motion.names[int(indices[j])]][j%4] if starts_map else (0 if j%4==0 else int(rng.integers(0,int(motion.clip_len[int(indices[j])])-1))) for j in range(len(indices))]);C=len(indices);ci=torch.tensor(indices,device=dev,dtype=torch.long);starts_t=torch.tensor(starts,device=dev,dtype=torch.long)+motion.clip_start[ci]
with launch_simulation(cfg,simargs),torch.no_grad():
 env=TrackingSim(cfg,C,motion,mdp,eval_mode=True);env.reset(torch.arange(C,device=dev),starts_t);ck=torch.load(args.checkpoint,map_location=dev,weights_only=False)
 if args.method=='sm':
  H=ck['args']['hist'];K=ck['args']['goal_frames'];networks.AMP_DTYPE=torch.bfloat16 if ck['args'].get('amp')=='bf16' else None;actor=Policy(OBS_DIM,(90 if os.environ.get('FIXED_FINGERS')=='1' else 112)*K,hist=H).to(dev);actor.load_state_dict(ck['pi'])
 else:
  H=K=10;D=29 if os.environ.get('FIXED_FINGERS')=='1' else 41;td=TensorDict({'policy':torch.zeros(C,H*OBS_DIM+(90 if D==29 else 112)*K,device=dev)},batch_size=[C]);actor=MLPModel(td,{'actor':['policy']},'actor',D,hidden_dims=[1024,512,256],obs_normalization=True,distribution_cfg={'class_name':'GaussianDistribution','init_std':0.5}).to(dev);actor.load_state_dict(ck['actor'])
 actor.eval();solver=env.sim.backend_manager._solver;model=solver.mj_model;names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or '' for i in range(model.ngeom)]
 parts=['palm']+[f'{finger}_{part}' for finger in ('thumb','index','middle','ring','pinky') for part in ('proximal','intermediate','distal')];groups=[f'{side}_{part}' for side in 'LR' for part in parts]
 def classify(path,side,part):
  seg=path.split('/'); hand=f'{side}_hand_base_link'
  if hand not in seg:return False
  found=[x for x in seg[seg.index(hand)+1:] if x.startswith(side+'_') and not x.startswith(hand+'_')]
  body=found[-1] if found else hand
  return body==(hand if part=='palm' else f'{side}_{part}')
 masks=torch.tensor([[classify(name,side,part) for name in names] for side in 'LR' for part in parts],device=dev); ids=wp.array(list(range(solver.mjw_data.contact.geom.shape[0])),dtype=wp.int32,device=dev);forces=wp.zeros(ids.shape[0],dtype=wp.spatial_vector,device=dev)
 ret=torch.zeros(C,device=dev);steps=ret.clone();pos=ret.clone();ori=ret.clone();body=ret.clone();mpjpe=ret.clone();joint=ret.clone();opp_sum=ret.clone();acc_sum=ret.clone();hist=None;reasons=[[] for _ in range(C)];traj={k:[] for k in ('root_p','root_quat','q','hand_q','hand_q_after','object','f','force_f','alive','force_N','state','next_state','action','xi','done')}
 while not bool(env.done_eval.all()):
  S=env.state();o=mdp.obs(S,env.a_prev,env.xi,env.f);hist=o[:,None].repeat(1,H,1) if hist is None else torch.cat((hist[:,1:],o[:,None]),1);goal=motion.goal(env.f,K)
  action=actor(hist,goal) if args.method=='sm' else actor(TensorDict({'policy':torch.cat((hist.flatten(1),goal),1)},batch_size=[C]));action=action.clamp(-20,20);alive=~env.done_eval.clone();f=env.f.clone()
  hand_before=env.robot.data.joint_pos.torch.clone() if os.environ.get('FIXED_FINGERS')!='1' else torch.zeros(C,0,device=dev)
  out=env.step(action);now=env.state();ff=env.f.clone();ret+=torch.where(alive,out['r'],0);steps+=alive.float();pos+=torch.where(alive,torch.linalg.vector_norm(now[6][:,:3]-motion.obj_p[ff],dim=-1),0);ori+=torch.where(alive,rot_angle_sq(quat_to_mat(now[6][:,3:7]),motion.obj_R[ff]).clamp(min=0).sqrt(),0);body+=torch.where(alive,out['terms']['e_body_pos'].clamp(min=0).sqrt(),0);body_world=kin.forward(*now[:6])[0];mpjpe+=torch.where(alive,torch.linalg.vector_norm(body_world-motion.body_p[ff],dim=-1).mean(-1),0);joint+=torch.where(alive,(now[4]-motion.q[ff]).abs().mean(-1),0)
  if getattr(mdp,'contact_variant',0): opp_sum+=torch.where(alive,mdp.contact_reward(now,ff)[1],0)
  if os.environ.get('FIXED_FINGERS')!='1': acc_sum+=torch.where(alive,((torch.cat((now[8]-S[8],now[10]-S[10]),-1)/0.02)**2).mean(-1),0)
  co=solver.mjw_data.contact;geom=wp.to_torch(co.geom).long();world=wp.to_torch(co.worldid).long();valid=(torch.arange(len(geom),device=dev)<wp.to_torch(solver.mjw_data.nacon)[0])&(world>=0)&(world<C)&(wp.to_torch(co.efc_address)[:,0]>=0);g0=geom[:,0].clamp(0,len(names)-1);g1=geom[:,1].clamp(0,len(names)-1);mjw.contact_force(solver.mjw_model,solver.mjw_data,ids,False,forces);normal=wp.to_torch(forces)[:,0].clamp(min=0);vals=torch.zeros(C,len(groups),device=dev)
  for j,mask in enumerate(masks):
   hit=valid&((env.geom_object[g0]&mask[g1])|(env.geom_object[g1]&mask[g0]));vals[:,j].scatter_add_(0,world.clamp(0,C-1),normal*hit.float())
  for i in (out['term']&alive).nonzero().flatten().tolist():
   if abs(float(now[0][i,2]-motion.root_p[ff[i],2]))>mdp.cfg.term_height:reasons[i].append('height')
   if abs(float(now[1][i,2,2]-motion.root_R[ff[i],2,2]))>mdp.cfg.term_tilt:reasons[i].append('tilt')
   if float(torch.linalg.vector_norm(now[6][i,:3]-motion.obj_p[ff[i]]))>0.25:reasons[i].append('object_position')
  hand=torch.zeros(C,0,device=dev)
  for key,value in [('root_p',S[0]),('root_quat',mat_to_quat(S[1])),('q',S[4]),('hand_q',hand_before),('hand_q_after',hand),('object',S[6]),('f',f),('force_f',ff),('alive',alive),('force_N',vals),('state',out['s']),('next_state',out['s1']),('action',out['a']),('xi',out['xi']),('done',out['done'])]:traj[key].append(value.cpu().clone())
  env.f=torch.minimum(env.f,motion.clip_end[ci]-1)
 manifest=json.loads((here/'data/combined_manifest.json').read_text())['clips'];lookup={x['name']:x for x in manifest};lookup['sub17_floorlamp_000_v00']={'name':'sub17_floorlamp_000_v00','source':str(P.parent/'weave-vanilla-v197/repos/Weave/data/reference/test/floorlamp_33clip_var5.npz'),'object':'floorlamp'};loaded={}
 contract=json.loads((P.parent/'reference-repro-v187/run/upstream-a-bodymap/body-alignment-before.json').read_text());body_names=contract['source_order'];frame_data=torch.stack(traj['force_f']).numpy();alive_data=torch.stack(traj['alive']).numpy();force_data=torch.stack(traj['force_N']).numpy();contact_metrics=[]
 for i in range(C):
  entry=lookup[motion.names[indices[i]]];sourcepath=entry['source']
  if sourcepath not in loaded: loaded[sourcepath]=np.load(sourcepath)
  source=loaded[sourcepath];clip_index=list(source['motion_names']).index(entry['name']);offsets=np.r_[0,np.cumsum(source['motion_lengths'])];labels=source['contact_label'][offsets[clip_index]:offsets[clip_index+1]]; groups_result={}
  for j,name in enumerate(groups):
   idx=np.minimum(frame_data[:,i]-int(motion.clip_start[indices[i]]),len(labels)-1)
   if name.endswith('_palm'):
    side=name[0];ids=[k for k,n in enumerate(body_names) if n.startswith(side+'_') and any(f in n for f in ('thumb','index','middle','ring','pinky'))];v=labels[idx][:,ids];label=np.where((v>0).any(1),1,np.where((v<0).all(1),-1,0));key=name+'_vs_any_finger_ref'
   elif name in body_names:label=labels[idx,body_names.index(name)];key=name
   else:continue
   valid=alive_data[:,i];hit=force_data[:,i,j]>1.;posmask=valid&(label>0);negmask=valid&(label<0)
   groups_result[key]={'reference_positive_frames':int(posmask.sum()),'reference_negative_frames':int(negmask.sum()),'hit_frames':int((posmask&hit).sum()),'false_contact_frames':int((negmask&hit).sum())}
  valid=alive_data[:,i]; label_names=[f'{s}_{p}' for s in 'LR' for p in ('thumb_intermediate','thumb_distal','index_intermediate','middle_intermediate','ring_intermediate','pinky_intermediate')]; label_ids=[body_names.index(n) for n in label_names]; group_ids=[groups.index(n) for n in label_names]
  frame_idx=np.minimum(frame_data[:,i]-int(motion.clip_start[indices[i]]),len(labels)-1)
  raw=labels[frame_idx][:,label_ids]; strength=np.clip(force_data[:,i][:,group_ids]/5.,0,1); mask=valid[:,None] & (raw!=0)
  score=np.where(raw>0,strength,1-strength)
  groups_result['_weave_score']={'sum':float(score[mask].sum()),'count':int(mask.sum()),'mean':float(score[mask].mean()) if mask.any() else None}
  contact_metrics.append(groups_result)
 wall_h=ck.get('wall_h',ck.get('wall_time',0.)/3600 if 'wall_time' in ck else None)
 if wall_h is None:
  import csv
  curve=Path(args.checkpoint).parent/'curve.csv'
  if curve.exists():
   with curve.open() as f: rows=list(csv.DictReader(f))
   if rows: wall_h=float(rows[-1]['wall_h'])
 denom=(motion.clip_end[ci]-starts_t).float(); result={'setting':args.setting,'method':args.method,'checkpoint':args.checkpoint,'iteration':ck['iteration'],'training_wall_h':wall_h,'training_env_steps':ck.get('sim_steps',ck['iteration']*24*128 if args.method=='ppo' else None),'force_groups':groups,'force_geometry_count':dict(zip(groups,masks.sum(1).tolist())),'episodes':[{'clip':motion.names[indices[i]],'start_frame':int(starts[i]),'steps':int(steps[i]),'first_termination_step':int(steps[i]) if env.failed_eval[i] else None,'termination_reference_frame':int(starts[i])+int(steps[i]) if env.failed_eval[i] else None,'termination':reasons[i],'contact_by_body':contact_metrics[i],'completion':not bool(env.failed_eval[i]),'survival':float(steps[i]/denom[i]),'norm_return':float(ret[i]/(denom[i]*MAX_STEP_REWARD)),'object_position_mean_m':float(pos[i]/steps[i].clamp(min=1)),'object_orientation_mean_rad':float(ori[i]/steps[i].clamp(min=1)),'body_position_rms_m':float(body[i]/steps[i].clamp(min=1)),'mpjpe_world_m':float(mpjpe[i]/steps[i].clamp(min=1)),'joint_abs_error_rad':float(joint[i]/steps[i].clamp(min=1))} for i in range(C)],'force_note':'control-step final instantaneous normal force N; force channels are per identified geometry body and missing or merged geometry has zero channels; RSI resets may cause initial overlap impulses; see geometry counts'}
 for i,episode in enumerate(result['episodes']):
  episode['opposition_mean'] = float(opp_sum[i]/steps[i].clamp(min=1))
  episode['finger_accel_rms_rad_s2'] = float((acc_sum[i]/steps[i].clamp(min=1)).sqrt())
 Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
 if args.record:np.savez_compressed(args.record,names=np.array([motion.names[j] for j in indices]),joint_names=np.array(env.robot.joint_names),force_groups=np.array(groups),**{k:torch.stack(v).numpy() for k,v in traj.items()},ref_root_p=motion.root_p.cpu().numpy(),ref_root_R=motion.root_R.cpu().numpy(),ref_q=motion.q.cpu().numpy(),ref_obj_p=motion.obj_p.cpu().numpy(),ref_obj_R=motion.obj_R.cpu().numpy(),clip_start=motion.clip_start.cpu().numpy(),clip_len=motion.clip_len.cpu().numpy())
