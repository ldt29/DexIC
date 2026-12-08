import os,time,subprocess
from pathlib import Path
from dexic.composition.common import T, R, PY, save, read, now
from dexic.composition.native_runtime import Runtime, registered_endpoint
from dexic.composition.loop_plan import generate, coroutine, InvalidPlan, resume
from dexic.composition.registry import registry
class G1Runtime(Runtime):
 def __init__(self,args,n):
  super().__init__(args,n);self.args=args;self.ids={};self.robot='G1'
 def snapshot(self):
  s=self.env.state();objects=[]
  for x in 'abcdef'[:self.n]:
   ob=self.env.objects[self.ids[x]];_pose=ob.data.root_link_pose_w.torch[0].tolist();_m=self.scope['motion' if x=='a' else 'motion_'+x];_f=int(_m.clip_start[0]);cat='largebox' if x in ('a','b','f') else 'clothesstand'
   objects.append({'id':x,'category':cat,'physics_object_id':self.ids[x],'pose_xyzw':_pose,'registered_target_position_m':registered_endpoint(_pose,_m,_f),'target_alignment':'reference endpoint at measured initialization; native entry alignment refreshed before execution','twist':ob.data.root_link_vel_w.torch[0].tolist(),'target':('A_' if cat=='largebox' else 'B_')+x})
  return {'provenance':'measured Newton live tensors','robot':'G1','physics_pid':os.getpid(),'root_xyz':s[0][0].tolist(),'root_up':float(s[1][0,2,2]),'root_velocity':s[2][0].tolist(),'objects':objects,'task':'完成场景所有物体的注册参考动作并稳定放下；自行选择满足已验证技能入口和类别兼容约束的对象顺序。仅第一入口 a 与协议最后对象固定；每个槽位仅允许同类别技能，不能交换箱/晾衣架策略。目标为注册参考终点。','control_dt_s':.02,'protocol':'settled_protocol.txt unchanged'}
 def start(self,env,scope):
  self.env=env;self.scope=scope;self.ids={'a':int(scope['motion'].clip_objects[0]),**{x:scope[x+'_id'] for x in 'bcdef'[:self.n-1]}}
  before=self.with_routes(self.snapshot());self.save_initial();t=time.monotonic();self.event('planning_begin',state=before,physics_paused=True)
  source,self.meta=generate(before,self.loop_registry(registry('G1')),self.d/'planning',self.mode);after=self.with_routes(self.snapshot())
  save(self.d/'planning_pause.json',{'seconds':time.monotonic()-t,'state_equal':before==after,'before':before,'after':after,'physics_steps_during_http':0,'pre_episode_settling_steps':150})
  if before!=after:raise InvalidPlan('physics_changed_during_plan')
  specs={x['id']:('box_cycle' if x['category']=='largebox' else 'stand_cycle') for x in before['objects']};self.api,self.g=coroutine(source,list(self.ids),specs);self.setup_loop();self.bind_routes();self.active=resume(self.g)
  self.mapping=dict(zip(self.ids,self.api.sequence))
  # Rebind IDs, initial poses, approach targets and result metadata together; no physical mutation.
  entries={x:scope[x+'_ref'].clone() for x in 'bcdef'[:self.n-1]};poses={x:scope[x+'pose'].clone() for x in 'bcdef'[:self.n-1]};meta={x:dict(scope['result']['object_'+x]) for x in 'bcdef'[:self.n-1]}
  for role in 'bcdef'[:self.n-1]:
   physical=self.mapping[role];scope[role+'_id']=self.ids[physical];scope[role+'_ref']=entries[physical];scope[role+'pose']=poses[physical];scope['result']['object_'+role]=dict(meta[physical],physical_id_label=physical)
  self.event('planning_accepted',meta=self.meta,mapping=self.mapping);self.dispatch_walks('a');self.precheck('a');self.event('dispatch',role='a',command=self.active,snapshot=self.snapshot())
 def precheck(self,role):
  s=self.env.state()
  if not bool(s[0].isfinite().all()) or float(s[0][0,2])<.4 or float(s[1][0,2,2])<.5:raise InvalidPlan('native_upright_precondition')
  if self.active is None or self.active['object']!=self.mapping[role]:raise InvalidPlan('generated_dispatch_mismatch')
 def export(self):
  import numpy as np
  sc=self.scope
  if not sc or 'result' not in sc:return
  out=Path(sc['out']);out.mkdir(parents=True,exist_ok=True)
  sc['result']['collision_events_by_previous_stage']=sc.get('collision_events',{})
  sc['result']['a_ground_contact_last_10']=sc.get('a_ground',[])[-10:];sc['result']['b_ground_contact_last_10']=sc.get('b_ground',[])[-10:]
  save(out/'result.json',sc['result'])
  if sc.get('force_records'):
   np.savez_compressed(out/'force_trace.npz',force_N=np.array(sc['force_records']),state=np.array(sc['state_records']),next_state=np.array(sc['next_records']),force_f=np.array(sc['force_frames']),force_groups=np.array(sc['groups']),ref_obj_p=sc['motion'].obj_p.cpu().numpy())
  if sc.get('records'):
   data=dict(actions=np.array(sc['actions'],dtype=object),contacts=np.array(sc['contacts']),rows=np.array(sc['records']),root_pose_xyzw=np.array(sc['poses']),object_a_pose_xyzw=np.array(sc['aposes']),joint_pos=np.array(sc['joints']),joint_names=np.array(sc['env'].joint_names))
   for x in 'bcdef'[:self.n-1]:data['object_'+x+'_pose_xyzw']=np.array(sc[x+'poses'])
   np.savez_compressed(out/'trace.npz',**data)
 def audit(self,role):
  self.export();out=Path(self.scope['out']);file='verify_lift_first_repeat.py' if role=='a' else 'verify_lift_general_'+role+'.py'
  fp=out/('force_trace'+('' if role=='a' else '_'+role)+'.npz')
  if not fp.exists():return {'lift_verified':False,'reason':'unreached_no_trace'}
  p=subprocess.run([str(PY),str(T/'src/g1_verifiers'/file),str(out)],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=90)
  if p.returncode:return {'lift_verified':False,'reason':'audit_error','stderr':p.stderr[-2000:]}
  return read(out/('lift_result'+('' if role=='a' else '_'+role)+'.json'),{})
 def verify(self,role,scope,final=False):
  self.scope=scope;aud=self.audit(role);r=scope.get('result',{});release=r.get('release_settle' if role=='a' else 'release_'+role,{})
  completion=bool(aud.get('completion'));tail=release.get('steps')==180 and release.get('exit')!='fall';ok=bool(aud.get('lift_verified') and completion and tail)
  self.event('feedback',role=role,physical=self.mapping[role],passed=ok,audit=aud,completion=completion,native_tail=tail)
  return ok
 def close(self):
  if self._closed or (self.d/'runtime.json').exists():return
  self.export();super().close()
