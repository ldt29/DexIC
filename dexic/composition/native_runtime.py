"""Step-free planning pause; native controller alone steps Newton at .02 s."""
import os,sys,time,json,atexit,subprocess,traceback
from pathlib import Path
from dexic.composition.common import T, R, PY, save, sha, now, read
from dexic.composition.registry import registry
from dexic.composition.loop_plan import generate, coroutine, InvalidPlan, resume
def registered_endpoint(pose,motion,frame):
 import math
 clip=int(motion.clip_id[frame]);last=int(motion.clip_start[clip])+int(motion.clip_len[clip])-1
 d=(motion.obj_p[last]-motion.obj_p[frame]).tolist();ref=motion.obj_R[frame];refyaw=math.atan2(float(ref[1,0]),float(ref[0,0]));x,y,z,w=pose[3:7];actual=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z));yaw=actual-refyaw;c=math.cos(yaw);ss=math.sin(yaw)
 return [float(pose[0]+c*d[0]-ss*d[1]),float(pose[1]+ss*d[0]+c*d[1]),float(pose[2]+d[2])]
from loop_runtime import LoopRuntime
class Runtime(LoopRuntime):
 def __init__(self,args,n):
  self.args=args;self.n=n;self.d=Path(os.environ['TASK_G_RUN']);self.d.mkdir(parents=True,exist_ok=True);self.mode=os.environ.get('TASK_G_MODE','gpt');self.env=None;self.api=None;self.g=None;self.active=None;self.finished=False;self.events=[];self.meta={};self.mapping={x:x for x in 'abcdef'[:n]};self.scope=None;self._closed=False
  self.ledger=self.d/'stages.jsonl';atexit.register(self.close)
 def event(self,kind,**kw):
  e=dict(time=now(),physics_pid=os.getpid(),physics_step=(self.loopwalker.counter-1 if hasattr(self,'loopwalker') else None),kind=kind,**kw);self.events.append(e)
  with self.ledger.open('a') as f:f.write(json.dumps(e,allow_nan=False)+'\n');f.flush()
 def object(self,key):
  x=self.mapping.get(key,key);return self.env.scene['obj' if x=='a' else 'obj_'+x]
 def geom(self,key):
  x=self.mapping.get(key,key);return '/Object/' if x=='a' else '/Object'+x.upper()+'/'
 def snapshot(self):
  env=self.env;s=env.state();objects=[]
  for x in 'abcdef'[:self.n]:
   ob=env.scene['obj' if x=='a' else 'obj_'+x];_pose=ob.data.root_link_pose_w.torch[0].tolist();_stand=x=='abcdef'[self.n-1];_m=self.scope['bm'] if _stand else self.scope['motion'];_f=int(self.scope['bf']) if _stand else int(self.scope['first']);objects.append({'id':x,'category':'clothesstand' if x=='abcdef'[self.n-1] else 'largebox','pose_xyzw':_pose,'registered_target_position_m':registered_endpoint(_pose,_m,_f),'target_alignment':'reference endpoint at measured initialization; native entry alignment refreshed before execution','twist':ob.data.root_link_vel_w.torch[0].tolist(),'target':'B_'+x if x=='abcdef'[self.n-1] else 'A_'+x})
  return {'provenance':'measured Newton live tensors','physics_pid':os.getpid(),'robot':'H2','root_xyz':s[0][0].tolist(),'root_up':float(s[1][0,2,2]),'root_velocity':s[2][0].tolist(),'objects':objects,'task':'依次处理所有箱子到各自注册 A 区，最后将晾衣架放至注册 B 区并交回、离开。根据实测位置自行选择箱子顺序。第一入口仅 a 有历史支持。目标仅为原技能已验证的参考终点，不支持任意远距离搬运。','control_dt_s':.02}
 def start(self,env,scope):
  self.env=env;self.scope=scope;before=self.with_routes(self.snapshot());self.save_initial();t=time.monotonic();self.event('planning_begin',state=before,physics_paused=True)
  source,self.meta=generate(before,self.loop_registry(registry()),self.d/'planning',self.mode)
  after=self.with_routes(self.snapshot());save(self.d/'planning_pause.json',{'seconds':time.monotonic()-t,'state_equal':before==after,'before':before,'after':after,'physics_steps_during_http':0,'scope':'pre-episode after actual initialization; no stage-boundary HTTP'})
  if before!=after:raise InvalidPlan('physics_changed_during_plan')
  self.api,self.g=coroutine(source,[x['id'] for x in before['objects']]);self.setup_loop();self.bind_routes();self.active=resume(self.g)
  for role,physical in zip('abcdef'[:self.n],self.api.sequence):self.mapping[role]=physical
  self.event('planning_accepted',meta=self.meta,mapping=self.mapping)
  self.dispatch_walks('a');self.precheck('a');self.event('dispatch',role='a',command=self.active,snapshot=self.snapshot())
 def save_initial(self):
  import numpy as np
  e=self.env;data={'root':e.robot.data.root_link_pose_w.torch[0].cpu().numpy(),'joint':e.robot.data.joint_pos.torch[0].cpu().numpy(),'joint_names':np.array(e.robot.joint_names if hasattr(e.robot,'joint_names') else e.joint_names)}
  for x in 'abcdef'[:self.n]:
   ob=e.objects[self.ids[x]] if hasattr(self,'ids') and self.ids else e.scene['obj' if x=='a' else 'obj_'+x]
   data[x]=ob.data.root_link_pose_w.torch[0].cpu().numpy()
  np.savez_compressed(self.d/'frame0.npz',**data)
 def precheck(self,role):
  s=self.env.state();root=s[0][0];up=float(s[1][0,2,2]);height=float(root[2]);speed=float(s[2][0].norm())
  if not bool(root.isfinite().all()) or height<.5 or up<.5:raise InvalidPlan('native_upright_precondition')
  if self.active is None or self.active['object']!=self.mapping[role]:raise InvalidPlan('generated_dispatch_mismatch')
 def audit(self,role):
  prefix=str(self.args.record)+('' if role=='a' else '_'+role);p=Path(prefix)
  if not p.with_suffix('.json').exists() or not p.with_suffix('.npz').exists():return {'verified_floor_lift':False,'reason':'unreached_no_record'}
  cat='clothesstand' if role=='abcdef'[self.n-1] else 'largebox'
  proc=subprocess.run([str(PY),str(T/'vendor/audit_object.py'),prefix,cat],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=60)
  if proc.returncode:return {'verified_floor_lift':False,'reason':'audit_error','stderr':proc.stderr[-1000:]}
  return read(p.with_suffix('.audit.json'),{})
 def verify(self,role,scope,final=False):
  aud=self.audit(role);c=scope.get('chain',{});last=role=='abcdef'[self.n-1]
  completion=bool(scope.get('complete')) if role=='a' else bool(c.get('stage_'+role+'_completion'))
  if last:tail=bool(c.get('stand_placed',{}).get('verified') and c.get('stand_handback')=='placed' and c.get('stand_departure',{}).get('reason')=='clear')
  elif role=='a':tail=c.get('release_exit')=='settled' and c.get('departure',{}).get('exit')=='clear' and c.get('approach_transition',{}).get('verified_stop',False)
  else:tail=c.get('box_'+role+'_release_exit')=='settled' and c.get('box_'+role+'_departure',{}).get('exit')=='clear' and c.get('box_'+role+'_approach_transition',{}).get('verified_stop',False)
  ok=bool(aud.get('verified_floor_lift') and completion and tail)
  self.event('feedback',role=role,physical=self.mapping[role],passed=ok,audit=aud,completion=completion,native_tail=tail)
  return ok
 def advance(self,role,scope):
  previous='abcdef'['abcdef'.index(role)-1];self.scope=scope;_before=self.snapshot();_t=time.monotonic();ok=self.verify(previous,scope);_after=self.snapshot();self.event('local_validation_pause',seconds=time.monotonic()-_t,state_equal=_before==_after,physics_steps=0,after_role=previous)
  if _before!=_after:raise InvalidPlan('physics_changed_during_local_validation')
  try:self.active=resume(self.g,ok)
  except StopIteration:
   self.active=None
   if not ok:raise InvalidPlan('generated_abort_after_native_failure')
   raise InvalidPlan('generated_plan_ended_early')
  if not ok:raise InvalidPlan('failed_stage_no_registered_recovery')
  self.dispatch_walks(role);self.precheck(role);self.event('dispatch',role=role,command=self.active,snapshot=self.snapshot())
 def finish(self,scope):
  self.scope=scope;ok=self.verify('abcdef'[self.n-1],scope,True)
  try:
   extra=resume(self.g,ok);raise InvalidPlan('extra_command')
  except StopIteration:pass
  self.finished=True;self.close()
 def close(self):
  if self._closed or (self.d/'runtime.json').exists():return
  self._closed=True
  if self.scope and self.scope.get('traces'):
   import numpy as np
   tr=self.scope['traces'];data={'stage':np.array([x[0] for x in tr]),'root':np.array([x[1] for x in tr]),'joint':np.array([x[2] for x in tr]),'joint_names':np.array(self.env.robot.joint_names)}
   for i,x in enumerate('abcdef'[:self.n]):data[x]=np.array([v[i+3] for v in tr])
   np.savez_compressed(str(self.args.record)+'.chaintrace.npz',**data)
  self.event('episode_end',completed_native=self.finished,active=self.active)
  save(self.d/'runtime.json',{'physics_pid':os.getpid(),'completed_native':self.finished,'mode':self.mode,'plan':self.meta,'mapping':self.mapping,'events':self.events,'replanning_requests':0})
