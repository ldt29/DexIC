"""Replan only after the preceding native gate, without writing physical state."""
import hashlib
import itertools
import math
import os
from pathlib import Path
import sys
import numpy as np
from dexic.composition.common import save,read,sha


def attach(runtime, scope, far):
    if not far and scope.get('kin') is not None:
        import random
        import torch
        seed=int(os.environ['TASK_G_SEED']);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    from dexic.composition.geometry import obstacle_cost
    from dexic.composition.geometry_planner import choose
    from code_plan import InvalidPlan
    if far:
        from loop_plan import dryrun,coroutine,resume
    else:
        from code_plan import dryrun,coroutine,resume
    original = runtime.dispatch_walks if far else runtime.precheck
    mode = os.environ['DE_METHOD']; roles = list('abcdef'[:runtime.n]); previous = []
    bindings={}
    def boundary(role):
        state = runtime.snapshot(); state['seed']=int(os.environ['TASK_G_SEED']);state['role']=role
        state['root_pose_xyzw']=runtime.env.robot.data.root_link_pose_w.torch[0].tolist()
        objects={row['id']:row for row in state['objects']}; robot=state['robot']; root=np.asarray(state['root_xyz'][:2]); is_g1=robot=='G1'
        if not previous and is_g1:
            for key in roles[1:]:bindings[key]=(scope[key+'_id'],scope[key+'pose'],scope[key+'_ref'],scope['result']['object_'+key].copy())
        specs={key:('box_cycle' if row['category']=='largebox' else 'stand_cycle') for key,row in objects.items()}
        entries={key:np.asarray(row['pose_xyzw'][:2]) for key,row in objects.items()}
        routes={}
        if far:
            for key in objects:
                entry=runtime.entry(key); goal=np.asarray(entry['position'][:2]); heading=entry['yaw']
                if not is_g1:goal-=.6*np.array([math.cos(heading),math.sin(heading)])
                entries[key]=goal; delta=goal-root
                if hasattr(runtime.api,'route_provider'):
                    native=runtime.api.route_provider(key); cycles=native['cycles']
                else:cycles=max(1,min(60,round((np.linalg.norm(delta)-.2)/.951699)))
                routes[key]=(cycles,math.atan2(delta[1],delta[0]))
        state['entries']={key:val.tolist() for key,val in entries.items()}
        state['task']='Select one legal remaining order and next registered walk. Only the next stage is dispatched. Keep category constraints and avoid other objects.'
        menus=[];rank=len(previous); assert roles[rank]==role
        for perm in itertools.permutations(sorted(set(roles)-set(previous))):
            seq=previous+list(perm)
            if seq[0]!='a' or seq[-1]!=roles[-1] or any(specs[a]!=specs[b] for a,b in zip(roles,seq)):continue
            target=perm[0]; commands=[(0,0.)]
            if far:
                commands=[routes[target]]
                if is_g1:
                    nominal=read(runtime.d/'planning/snapshot.json',{})['routes'][target]
                    commands.insert(0,(nominal['suggested_cycles'],nominal['suggested_heading']))
                cycles,bearing=routes[target];commands.extend((cycles,math.atan2(math.sin(bearing+angle),math.cos(bearing+angle))) for angle in (-.12,.12))
            for cycles,bearing in dict.fromkeys(commands):
                locations={key:np.array(row['pose_xyzw'][:2]) for key,row in objects.items()}; start=root; walk=blocked=0.
                for pos,key in enumerate(perm):
                    obstacles=[value for other,value in locations.items() if key!=other]
                    path=[entries[key]]
                    if far and not pos:
                        path.insert(0,root+cycles*(.951699 if is_g1 else .591267)*np.array([math.cos(bearing),math.sin(bearing)]))
                    for point in path:
                        walk+=float(np.linalg.norm(point-start));blocked+=obstacle_cost(start,point,obstacles);start=point
                    locations[key]=np.array(objects[key]['registered_target_position_m'][:2]);start=locations[key]
                menus.append(dict(order=seq,cycles=int(cycles),heading=float(bearing),walk_m=walk,obstruction=blocked))
        fixed=menus[0];geo=min(menus,key=lambda opt:opt['walk_m']+6*opt['obstruction']);key='dispatch_'+role
        selected=choose(runtime.d,key,mode,state,menus) if mode=='gpt' and len(menus)>1 else geo if mode=='geo' else fixed
        seq=selected['order'];current=seq[rank]
        def action(opt):return [opt['order'][rank],opt['cycles'],opt['heading']]
        path=runtime.d/'plans'/key;save(path/'comparison.json',dict(state=state,options=menus,selected=action(selected),fixed=action(fixed),geo=action(geo),selected_plan=selected,fixed_plan=fixed,geo_plan=geo,forced=len(menus)==1))
        code='def plan(api):\n    api.order('+repr(seq)+')\n'
        for obj in seq:
            if far:
                count,angle=(selected['cycles'],selected['heading']) if obj==current else routes[obj]
                code+=f'    if not (yield api.walk_cycles({count}, {angle!r})):\n        if not (yield api.microstep()):\n            if not (yield api.microstep()): return\n'
            name=specs[obj];target=('A_' if name=='box_cycle' else 'B_')+obj
            code+=f'    if not (yield api.skill({name!r}, {obj!r}, {target!r})): return\n'
        dryrun(code,roles,skills=specs)
        api,gen=coroutine(code,roles,specs);cmd=resume(gen)
        while cmd['object']!=current:cmd=resume(gen,True)
        if is_g1:
            tracks={runtime.mapping[r]:scope[r+'poses'] for r in roles[1:]}
            for position,physical in zip(roles[rank:],seq[rank:]):
                if position=='a':continue
                num,pose,entry,record=bindings[physical];scope[position+'_id']=num;scope[position+'pose']=pose;scope[position+'_ref']=entry;scope[position+'poses']=tracks[physical];scope['result']['object_'+position]=record.copy()
        runtime.mapping=dict(zip(roles,seq));runtime.api=api;runtime.g=gen;runtime.active=cmd
        if far and hasattr(runtime,'bind_routes'):runtime.bind_routes()
        (path/'plan.py').write_text(code); main=runtime.d/'planning/plan.py';main.write_text(code)
        reply=read(path/'gpt.json',{})
        runtime.meta.update(order=seq,code_sha256=sha(main),source='DE '+mode,response_id=reply.get('response_id',runtime.meta.get('response_id')),requests=runtime.meta.get('requests',0)+int(bool(reply)))
        save(runtime.d/'planning/attempt.json',runtime.meta);previous.append(current)
        after=runtime.snapshot()
        unchanged=(after['root_xyz']==state['root_xyz'] and after['root_velocity']==state['root_velocity'] and [row['pose_xyzw'] for row in after['objects']]==[row['pose_xyzw'] for row in state['objects']])
        save(path/'pause.json',dict(unchanged=unchanged))
        if not unchanged:raise InvalidPlan('planning advanced physics')
        return original(role)
    if far:runtime.dispatch_walks=boundary
    else:runtime.precheck=boundary
