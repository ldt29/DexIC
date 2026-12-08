"""Physical identity bindings and a shared menu of legal CT approaches."""
import itertools
import math
import os
from pathlib import Path
import numpy as np
from dexic.composition.common import save
from dexic.composition.geometry import obstacle_cost
from dexic.composition.geometry_planner import choose as ask


def initialize(scope):
    roles = 'abcdef'[:len(scope['active_ids'])]
    return {role:(scope[role+'_id'], scope[role+'pose'], scope[role+'_ref'], scope['result']['object_'+role].copy()) for role in roles[1:]}


def decide(scope, stage, bindings, order):
    env = scope['env']; directory = Path(scope['out']).parent
    phase = order.index(stage) if stage == 'a' else ord(stage)-97
    remaining = sorted(order[phase:]); root = env.state()[0][0,:2].numpy().copy()
    current = {key:env.objects[num].data.root_link_pose_w.torch[0].numpy().copy() for key,num in [('a',1)]+[(key,b[0]) for key,b in bindings.items()]}
    entries = {key:(bindings[key][2][:2].numpy()+current[key][:2]-bindings[key][1][0,:2].numpy()) for key in remaining}
    last = current[order[phase-1]][:2]; away = root-last; away /= max(np.linalg.norm(away),1.e-6)
    menus = []
    for perm in itertools.permutations(remaining):
        for angle in ((0.,-math.pi/4,math.pi/4) if phase==1 else (0.,)):
            start = root; obstruction = length = 0.; rotated = np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]]) @ away
            positions = {key:pose[:2] for key,pose in current.items()}
            for index,key in enumerate(perm):
                obstacles = [pos for other,pos in positions.items() if other!=key]
                path = ([root+.55*rotated] if phase==1 and index==0 else [])+[entries[key]]
                for point in path:
                    length += float(np.linalg.norm(point-start)); obstruction += obstacle_cost(start,point,obstacles); start=point
                motion = scope['motion']; offset = (motion.obj_p[-1]-motion.obj_p[0])[:2].numpy(); positions[key]=positions[key]+offset
                start=entries[key]+(motion.root_p[-1]-motion.root_p[0])[:2].numpy()
            menus.append(dict(order=list(perm), first_departure_rad=angle, walk_m=length, obstruction=obstruction,
                              route='AMP departure waypoint' if phase==1 else 'CT live A* grid'))
    state = dict(seed=int(os.environ['BP_SEED']),stage=stage,root=env.robot.data.root_link_pose_w.torch[0].tolist(),
                 objects={key:pose.tolist() for key,pose in current.items()},entries={key:value.tolist() for key,value in entries.items()},
                 task='Pick one remaining object order and registered departure direction; only the next stage executes. Minimize blocked paths and distance.')
    fixed = menus[0]; geo = min(menus,key=lambda option: option['walk_m']+6*option['obstruction'])
    mode=os.environ['DE_METHOD']; key='next_'+stage
    selected=ask(directory,key,mode,state,menus) if mode=='gpt' and len(menus)>1 else geo if mode=='geo' else fixed
    path=directory/'plans'/key; path.mkdir(parents=True,exist_ok=True)
    def first(option):return [option['order'][0],option['first_departure_rad']]
    save(path/'comparison.json',dict(state=state,options=menus,selected=first(selected),fixed=first(fixed),geo=first(geo),
         selected_plan=selected,fixed_plan=fixed,geo_plan=geo,forced=len(menus)==1))
    order[phase:]=selected['order']
    for rank,physical in enumerate(order[phase:],phase):
        role=chr(97+rank); num,pose,entry,metadata=bindings[physical]
        scope.update({role+'_id':num,role+'pose':pose,role+'_ref':entry});scope['result']['object_'+role]=metadata.copy()
    save(directory/'order.json',order)
    return selected['first_departure_rad']
