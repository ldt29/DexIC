"""Bounded empty-hand cyclic locomotion + skill composition plan validator."""
import math
from pathlib import Path

from dexic.composition import code_plan as G
from dexic.composition.common import save, sha
InvalidPlan=G.InvalidPlan
resume=G.resume
class API(G.API):
 def __init__(self,objects,skills=None):
  super().__init__(objects,skills);self.budget=60;self.cursor=0;self.walks=0;self.retries=0
 def cycles(self,object_id):
  self.budget-=1
  if self.sequence is None or object_id!=self.sequence[self.cursor] or self.budget<0:raise InvalidPlan('live_route_object')
  return int(self.route_provider(object_id)['cycles']) if hasattr(self,'route_provider') else 1
 def heading(self,object_id):
  self.budget-=1
  if self.sequence is None or object_id!=self.sequence[self.cursor] or self.budget<0:raise InvalidPlan('live_route_object')
  return float(self.route_provider(object_id)['heading']) if hasattr(self,'route_provider') else 0.
 def walk_cycles(self,n,heading):
  self.budget-=1
  if self.sequence is None or self.cursor>=len(self.objects) or self.budget<0 or type(n)!=int or not 1<=n<=60 or type(heading) not in (int,float) or not math.isfinite(heading) or abs(heading)>math.pi or self.walks:raise InvalidPlan('walk_cycles_contract')
  self.walks+=1
  return dict(skill='walk_cycles',object=self.sequence[self.cursor],cycles=n,heading=float(heading))
 def microstep(self):
  self.budget-=1;self.retries+=1
  if self.sequence is None or self.cursor>=len(self.objects) or self.budget<0 or self.walks!=1 or self.retries>2:raise InvalidPlan('microstep_contract')
  return dict(skill='microstep',object=self.sequence[self.cursor],max_steps=200,max_distance_m=1.)
 def skill(self,name,object_id,target):
  if self.walks!=1 or object_id!=self.sequence[self.cursor]:raise InvalidPlan('interaction_requires_walk')
  q=super().skill(name,object_id,target);self.cursor+=1;self.walks=0;self.retries=0
  return q
G.API=API
coroutine=G.coroutine

def dryrun(source,objects,fail_at=None,skills=None):
 api,g=coroutine(source,objects,skills);commands=[];feedback=None
 for i in range(60):
  try:q=resume(g) if i==0 else resume(g,feedback)
  except StopIteration:break
  if not isinstance(q,dict):raise InvalidPlan('yield_command')
  commands.append(q);feedback=i!=fail_at
 else:raise InvalidPlan('yield_budget')
 if fail_at is None:
  if [q['object'] for q in commands if q['skill'] in ('box_cycle','stand_cycle')]!=api.sequence:raise InvalidPlan('complete_sequence')
  if len([q for q in commands if q['skill']=='walk_cycles'])!=len(objects):raise InvalidPlan('missing_loop')
 return api.sequence,commands
G.dryrun=dryrun
G.SYSTEM+='''
TASK J overrides the navigation contract: before EVERY interaction including a, yield api.walk_cycles(n, heading).
n is an integer 1..60, heading is a literal world travel bearing in radians [-pi,pi].
The measured snapshot contains routes[id] with suggested_cycles and suggested_heading calculated from registered entry/exit geometry and cyclic displacement. Decide values yourself, using those hints. No math/builtins/subscripts are allowed in code; use literals.
walk_cycles wraps task H's frozen walker, turns using the existing velocity/AMP turn controller, executes exactly n reference cycles, then attempts a bounded local stop/arrival. Feedback true requires empty hands, upright stable, target root XY within .3m and entry yaw within 15 degrees.
On false feedback you may yield api.microstep() at most twice for the current object, each at most 200 steps and only within 1m, then return on failure. No interaction retry is registered; abort on interaction failure.
Order and skill semantics remain task G's category constraints. Keep a first and final object last; choose among compatible middle instances.
Example syntax: if not (yield api.walk_cycles(7, 1.2)):\n        if not (yield api.microstep()): return
Then if not (yield api.skill("box_cycle", "a", "A_a")): return
No navigation HTTP during physics. Each walking cycle is empty hand; original short interaction transports are unchanged.
'''

G.SYSTEM+='''
LIVE GEOMETRY OVERRIDE FOR TASK J: earlier route hints predict departure and can be wrong after interaction. In your generated code, compute each leg from live stage-boundary state using registered api.cycles(object_id) and api.heading(object_id). Both are read-only, nonblocking local geometry APIs available when the generator resumes. They return an integer number of frozen-reference cycles and a world travel heading to the registered safe staging point. They account for actual current root position and the total SE2 displacement of n cycles, rather than assuming the previous skill's reference endpoint equals its actual departure.
You may put these values in variables or call them inline: yield api.walk_cycles(api.cycles("c"), api.heading("c")). You still choose the object order, routing method, explicit literal overrides if justified, and up to two local retries in Python. Prefer live geometry for EVERY leg. No new HTTP is performed at a boundary. All resolved n/heading values are logged with the actual root and staging point. Other sandbox and category constraints remain unchanged.
'''
def generate(snapshot,catalog,directory,mode='gpt'):
 if mode=='gpt':
  source,meta=G.generate(snapshot,catalog,directory,mode)
  specs={x['id']:('box_cycle' if x['category']=='largebox' else 'stand_cycle') for x in snapshot['objects']};ids=list(specs);_,commands=dryrun(source,ids,skills=specs)
  for i in range(len(commands)):dryrun(source,ids,i,specs)
  return source,meta
 d=Path(directory);d.mkdir(parents=True,exist_ok=True);save(d/'snapshot.json',snapshot);save(d/'registry.json',catalog)
 objects=[x['id'] for x in snapshot['objects']];skills={x['id']:('box_cycle' if x['category']=='largebox' else 'stand_cycle') for x in snapshot['objects']}
 source='def plan(api):\n    api.order('+repr(objects)+')\n'
 for x in objects:
  r=snapshot['routes'][x]
  source+=f"    if not (yield api.walk_cycles(api.cycles({x!r}), api.heading({x!r}))):\n        if not (yield api.microstep()):\n            if not (yield api.microstep()): return\n"
  source+=f"    if not (yield api.skill({skills[x]!r}, {x!r}, {('A_' if skills[x]=='box_cycle' else 'B_')+x!r})): return\n"
 (d/'plan.py').write_text(source);sequence,commands=dryrun(source,objects,skills=skills)
 for i in range(len(commands)):dryrun(source,objects,i,skills)
 meta=dict(source='handwritten_baseline',response_id=None,requests=0,latency_s=0,usage=None,status='accepted',order=sequence,code_path=str(d/'plan.py'),code_sha256=sha(d/'plan.py'),snapshot_sha256=sha(d/'snapshot.json'))
 save(d/'attempt.json',meta);return source,meta
