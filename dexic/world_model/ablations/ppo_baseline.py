"""RSL-RL PPO comparison on unchanged SuperMimic TrackingSim."""
import argparse, os, sys, time, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'upstream'))
from isaaclab.app import add_launcher_args, launch_simulation
p=argparse.ArgumentParser(); p.add_argument('--resume',default=''); p.add_argument('--num_envs',type=int,default=1024); p.add_argument('--seconds',type=int,default=7200); p.add_argument('--iterations',type=int,default=0); p.add_argument('--seed',type=int,default=0); p.add_argument('--motion-dir',required=True); p.add_argument('--outdir',required=True); add_launcher_args(p); args=p.parse_args()
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from dexic.world_model.h2.env import TrackingSim,make_sim
from dexic.world_model.h2.kinematics import G1Kinematics
from dexic.world_model.h2.motion import MotionLib
from dexic.world_model.h2.mdp import MDP,OBS_DIM
from dexic.world_model.h2.robot import default_joint_pos_list
N=args.num_envs; dev='cuda:0'; torch.manual_seed(args.seed)
kin=G1Kinematics(dev); root=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'upstream')
motion=MotionLib.from_dir(args.motion_dir,kin,dev); mdp=MDP(kin,motion,torch.tensor(default_joint_pos_list(),device=dev))
cfg=make_sim(dev,args)
with launch_simulation(cfg,args):
 env=TrackingSim(cfg,N,motion,mdp); hist=torch.zeros(N,10,OBS_DIM,device=dev)
 # Guard before environment bookkeeping: otherwise NaN returns poison reset sampling.
 raw_reward,raw_termination=mdp.reward,mdp.termination
 def safe_reward(*args,**kwargs):
  value=raw_reward(*args,**kwargs)
  if isinstance(value,tuple): return (torch.nan_to_num(value[0],nan=0.0,posinf=100.0,neginf=-100.0).clamp(-100,100),*value[1:])
  return torch.nan_to_num(value,nan=0.0,posinf=100.0,neginf=-100.0).clamp(-100,100)
 def safe_termination(state,*args,**kwargs):
  bad=torch.zeros(N,dtype=torch.bool,device=dev)
  for x in state: bad |= (~torch.isfinite(x) | (x.abs()>1000)).reshape(N,-1).any(dim=1)
  return raw_termination(state,*args,**kwargs) | bad
 mdp.reward=safe_reward; mdp.termination=safe_termination
 def observe():
  global hist
  o=mdp.add_noise(mdp.obs(env.state(),env.a_prev,env.xi,env.f)); o=torch.nan_to_num(o,nan=0.0,posinf=100.0,neginf=-100.0).clamp(-100,100); fresh=env.ep_step==0
  hist=torch.where(fresh[:,None,None],o.unsqueeze(1).expand_as(hist),torch.cat((hist[:,1:],o.unsqueeze(1)),1))
  return TensorDict({'policy':torch.nan_to_num(torch.cat((hist.flatten(1),motion.goal(env.f,10)),dim=1),nan=0.0,posinf=100.0,neginf=-100.0).clamp(-100,100)},batch_size=[N])
 obs=observe(); groups={'actor':['policy'],'critic':['policy']}
 actor=MLPModel(obs,groups,'actor',61,hidden_dims=[1024,512,256],obs_normalization=True,distribution_cfg={'class_name':'GaussianDistribution','init_std':0.2,'std_range':(0.05,0.3)})
 critic=MLPModel(obs,groups,'critic',1,hidden_dims=[512,256,128],obs_normalization=True)
 storage=RolloutStorage('rl',N,24,obs,[61],dev); alg=PPO(actor,critic,storage,device=dev,learning_rate=0.0002, schedule='fixed', max_grad_norm=1.0)
 outdir=args.outdir; os.makedirs(outdir,exist_ok=True)
 start=time.monotonic(); it=0; base_h=0.0; saved=set()
 if args.resume:
  ck=torch.load(args.resume,map_location=dev,weights_only=False)
  for key in ('actor','critic'):
   if any(not torch.isfinite(v).all() for v in ck[key].values() if v.is_floating_point()): raise ValueError('nonfinite checkpoint '+args.resume)
  actor.load_state_dict(ck['actor']); critic.load_state_dict(ck['critic']); it=int(ck['iteration']); base_h=float(ck['wall_h']); saved={h for h in (.5,1,1.5,2,2.5,3,4,6) if base_h>=h}; print('RESUMED',args.resume,it,base_h,flush=True)
 with open(os.path.join(outdir,'curve.csv'),'a' if args.resume else 'w',buffering=1) as f:
  w=csv.writer(f); args.resume or w.writerow(['iteration','wall_h','sim_steps','sim_rew','ep_len','ep_ret_norm','body_pos_error'])
  while (not args.iterations or it < args.iterations):
   rs=[]; lens=[]; rets=[]; errors=[]
   with torch.inference_mode():
    for _ in range(24):
     a=alg.act(obs); result=env.step(a.clamp(-20,20)); obs=observe()
     reward=torch.nan_to_num(result['r'],nan=0.0,posinf=100.0,neginf=-100.0).clamp(-100,100)
     alg.process_env_step(obs,reward,result['done'],{'time_outs':result['done'] & ~result['term']})
     rs.append(result['r'].mean().item()/0.1); errors.append(result['terms']['e_body_pos'].mean().item())
     if 'ep_len' in result: lens.extend(result['ep_len'].tolist()); rets.extend(result['ep_ret_norm'].tolist())
    alg.compute_returns(obs)
   loss=alg.update(); it+=1
   row=[it,base_h+(time.monotonic()-start)/3600,it*24*N,sum(rs)/len(rs),sum(lens)/max(len(lens),1),sum(rets)/max(len(rets),1),sum(errors)/len(errors)]
   w.writerow(row); print('PPO',row,loss,flush=True)
   if it%500==0:
    ck={'actor':actor.state_dict(),'critic':critic.state_dict(),'iteration':it,'wall_h':row[1],'sim_steps':row[2]}
    path=os.path.join(outdir,f'ckpt_{it:06d}.pt')
    torch.save(ck,path+'.tmp'); os.replace(path+'.tmp',path)
    torch.save(ck,os.path.join(outdir,'last.pt.tmp')); os.replace(os.path.join(outdir,'last.pt.tmp'),os.path.join(outdir,'last.pt'))
   if row[1]>=args.seconds/3600 and it%500==0: break
 torch.save({'actor':actor.state_dict(),'critic':critic.state_dict(),'iteration':it,'wall_h':base_h+(time.monotonic()-start)/3600,'sim_steps':it*24*N},os.path.join(outdir,'last.pt'))
