"""Restricted, bounded executable Python coroutine. No generated process/file/network API."""
import ast
import hashlib
import json
import os
import signal
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from dexic.composition.common import save, sha, now


class InvalidPlan(ValueError):
    pass


class PlannerNetworkError(RuntimeError):
    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


def _call_openai_planner(instructions: str, user_payload: dict, timeout_s: float = 60.0) -> tuple[str, dict]:
    """Call an OpenAI-compatible chat/responses API for offline plan synthesis.

    Configure via environment variables:
      - ``OPENAI_API_KEY``: API key (required for ``mode='gpt'``)
      - ``OPENAI_BASE_URL``: Base URL (default: ``https://api.openai.com/v1``)
      - ``DEXIC_LLM_MODEL``: Model name (default: ``gpt-4o``)
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise PlannerNetworkError("missing_api_key", "Set OPENAI_API_KEY to synthesize plans with an LLM.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("DEXIC_LLM_MODEL", "gpt-4o")
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            env = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PlannerNetworkError("network_failure", str(exc)) from exc
    text = env["choices"][0]["message"]["content"]
    # Strip optional markdown fences if returned by the model.
    if text.strip().startswith("```"):
        lines = text.strip().splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    meta = {
        "source": "gpt",
        "response_id": env.get("id"),
        "requests": 1,
        "latency_s": time.monotonic() - t0,
        "usage": env.get("usage"),
        "model": env.get("model", model),
    }
    return text, meta
ALLOWED=(ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Expr,ast.Call,ast.Attribute,ast.Name,ast.Load,ast.Store,ast.Constant,ast.List,ast.Tuple,ast.Assign,ast.If,ast.UnaryOp,ast.Not,ast.USub,ast.Return,ast.Yield,ast.For,ast.Compare,ast.Eq,ast.NotEq,ast.BoolOp,ast.And,ast.Or,ast.Pass)
def validate(source):
 if len(source.encode())>24000:raise InvalidPlan('source_size')
 try:tree=ast.parse(source)
 except (SyntaxError,RecursionError) as e:raise InvalidPlan('syntax') from e
 if len(list(ast.walk(tree)))>900:raise InvalidPlan('node_limit')
 if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):raise InvalidPlan('one_function')
 fn=tree.body[0]
 if fn.name!='plan' or fn.decorator_list or fn.returns or fn.type_comment or len(fn.args.args)!=1 or fn.args.args[0].arg!='api' or fn.args.defaults or fn.args.kw_defaults or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs or fn.args.kwonlyargs:raise InvalidPlan('signature')
 variables={'api'}
 for n in ast.walk(tree):
  if not isinstance(n,ALLOWED):raise InvalidPlan('forbidden_'+type(n).__name__)
  if isinstance(n,ast.FunctionDef) and n is not fn:raise InvalidPlan('nested_function')
  if isinstance(n,ast.Name) and (n.id.startswith('_') or n.id in {'eval','exec','open','compile','globals','locals'}):raise InvalidPlan('name')
  if isinstance(n,ast.arg) and n.annotation:raise InvalidPlan('annotation')
  if isinstance(n,(ast.List,ast.Tuple)) and (len(n.elts)>6 or any(not isinstance(v,ast.Constant) for v in n.elts)):raise InvalidPlan('flat_literal_sequence_only')
  if isinstance(n,ast.Attribute) and (not isinstance(n.value,ast.Name) or n.value.id!='api' or n.attr not in {'order','skill','walk_cycles','microstep','cycles','heading'}):raise InvalidPlan('attribute')
  if isinstance(n,ast.Call) and (not isinstance(n.func,ast.Attribute) or n.keywords):raise InvalidPlan('call')
  if isinstance(n,ast.Assign):
   if len(n.targets)!=1 or not isinstance(n.targets[0],ast.Name) or n.targets[0].id=='api':raise InvalidPlan('assignment')
   variables.add(n.targets[0].id)
  if isinstance(n,ast.For):
   if not isinstance(n.target,ast.Name) or n.target.id=='api' or not isinstance(n.iter,(ast.List,ast.Tuple)) or len(n.iter.elts)>6 or any(not isinstance(x,ast.Constant) for x in n.iter.elts):raise InvalidPlan('bounded_for')
   variables.add(n.target.id)
 for n in ast.walk(tree):
  if isinstance(n,ast.Name) and n.id not in variables:raise InvalidPlan('unbound_name')
 # Bounded for nesting at most two, no recursion or dynamic function calls.
 def depth(n,d=0):
  d+=isinstance(n,ast.For)
  if d>2:raise InvalidPlan('loop_depth')
  for ch in ast.iter_child_nodes(n):depth(ch,d)
 depth(tree)
 return compile(tree,'<gpt-plan>','exec')
_FIRST=object()
def resume(generator,feedback=_FIRST,max_seconds=1.):
 if threading.current_thread() is not threading.main_thread():raise InvalidPlan('planner_requires_main_thread_deadline')
 def expired(signum,frame):raise InvalidPlan('code_timeout')
 old_handler=signal.getsignal(signal.SIGALRM);old_timer=signal.getitimer(signal.ITIMER_REAL);start=time.monotonic()
 signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,min(max_seconds,old_timer[0]) if old_timer[0]>0 else max_seconds)
 try:return next(generator) if feedback is _FIRST else generator.send(feedback)
 finally:
  signal.setitimer(signal.ITIMER_REAL,0.);signal.signal(signal.SIGALRM,old_handler)
  if old_timer[0]>0:signal.setitimer(signal.ITIMER_REAL,max(.000001,old_timer[0]-(time.monotonic()-start)),old_timer[1])
class API:
 def __init__(self,objects,skills=None):self.objects=objects;self.skills=skills or {x:((skills or {})[x] if skills else ("stand_cycle" if x==objects[-1] else "box_cycle")) for x in objects};self.sequence=None;self.budget=32
 def order(self,sequence):
  self.budget-=1
  if self.budget<0 or self.sequence is not None or type(sequence)!=list or sorted(sequence)!=sorted(self.objects) or sequence[0]!='a' or sequence[-1]!=self.objects[-1]:raise InvalidPlan('order_contract')
  
  if any(self.skills[a]!=self.skills[b] for a,b in zip(self.objects,sequence)):raise InvalidPlan("category_role_binding")
  self.sequence=sequence
 def skill(self,name,object_id,target):
  self.budget-=1
  if self.budget<0 or self.sequence is None or object_id not in self.objects:raise InvalidPlan('skill_contract')
  expected=self.skills[object_id]
  if name!=expected or target!=('B_'+object_id if expected=='stand_cycle' else 'A_'+object_id):raise InvalidPlan('unsupported_skill_or_target')
  return {'skill':name,'object':object_id,'target':target}
def coroutine(source,objects,skills=None):
 c=validate(source);space={'__builtins__':{}};exec(c,space);api=API(objects,skills);g=space['plan'](api)
 if not hasattr(g,'send'):raise InvalidPlan('generator_required')
 return api,g
def dryrun(source,objects,fail_at=None,skills=None):
 api,g=coroutine(source,objects,skills);commands=[];feedback=None
 for i in range(32):
  try:q=resume(g) if i==0 else resume(g,feedback)
  except StopIteration:break
  if not isinstance(q,dict):raise InvalidPlan('yield_command')
  commands.append(q);feedback=i!=fail_at
 else:raise InvalidPlan('yield_budget')
 if fail_at is None and [q['object'] for q in commands]!=api.sequence:raise InvalidPlan('complete_sequence')
 return api.sequence,commands
SYSTEM='''Write only executable Python, exactly def plan(api):, a generator. No Markdown.
Allowed API: api.order(list of object IDs), then yield api.skill(skill_name, object_id, target_id).
Only api methods, assignments, if/not/return, and for over a literal list (max 6) are allowed. No imports, subscripts, arithmetic, builtins, annotations, decorators, network, files, process, while, exceptions, or other calls.
Call order once before any skill. It must be a permutation, anchored first object a (the only historically tested initial entry) and final object the stand. Choose the middle order yourself using measured state and historical evidence. For G1 final is the protocol's final object; this route will declare its constraints explicitly.
Each box uses box_cycle with target A_ID, stand uses stand_cycle with target B_ID. Targets are the measured, registered reference endpoints; you cannot invent long transport goals. Each cycle performs native approach, interaction, release, handback and departure if applicable. Feedback bool is the unchanged historical lift/completion/release check. On failure choose to return (skip remaining task; counted failure); no retry is registered. Example syntax only: if not (yield api.skill("box_cycle", "a", "A_a")): return
Return after all commands. Never claim success in code. No HTTP occurs in 50 Hz physics.'''
def generate(snapshot,catalog,directory,mode='gpt'):
 d=Path(directory);d.mkdir(parents=True,exist_ok=True);save(d/'snapshot.json',snapshot);save(d/'registry.json',catalog)
 objects=[x['id'] for x in snapshot['objects']]
 skills={x['id']:('box_cycle' if x.get('category')=='largebox' else 'stand_cycle') for x in snapshot['objects']} if all('category' in x for x in snapshot['objects']) else None
 if mode=='fixed':
  source='def plan(api):\n    api.order('+repr(objects)+')\n'
  for x in objects:source+=f'    if not (yield api.skill({(skills or {})[x] if skills else ("stand_cycle" if x==objects[-1] else "box_cycle")!r}, {x!r}, {("B_" if (skills[x]=="stand_cycle" if skills else x==objects[-1]) else "A_")+x!r})): return\n'
  meta={'source':'handwritten_baseline','response_id':None,'requests':0,'latency_s':0,'usage':None}
 else:
  payload={'task':snapshot['task'],'measured_snapshot':snapshot,'registry':catalog}
  save(d/'request.json',payload);save(d/'attempt.json',{'started':now(),'physics_pid':snapshot.get('physics_pid'),'status':'pending'})
  try:
   source,meta=_call_openai_planner(SYSTEM,payload,timeout_s=60.)
  except PlannerNetworkError as e:
   save(d/'attempt.json',{'status':'network_failure','code':e.code});raise
 (d/'plan.py').write_text(source);meta.update(code_path=str(d/'plan.py'),code_sha256=sha(d/'plan.py'),snapshot_sha256=sha(d/'snapshot.json'))
 try:
  sequence,commands=dryrun(source,objects,skills=skills)
  for i in range(len(objects)):dryrun(source,objects,i,skills)
 except Exception as e:
  save(d/'attempt.json',dict(meta,status='rejected',reason=str(e)));raise
 meta.update(status='accepted',order=sequence);save(d/'attempt.json',meta)
 return source,meta
