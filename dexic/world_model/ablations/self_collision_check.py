import itertools
import sys
from pathlib import Path
import mujoco as mj
import numpy as np
from settings import ROOT,H
sys.path.append(str(H/'task_cp'))
from diagnose import classify,adjacency,groups
def pair_map(m,arm):
    anatomy=[classify(m,i) for i in range(m.ngeom)]
    ids=[i for i,a in enumerate(anatomy) if a[1]]
    exclude=set(m.exclude_signature)
    assert len(ids)==63 and m.npair==0
    result={}
    for g,h in itertools.combinations(ids,2):
        adj=adjacency(m,g,h)
        tags=set(groups(anatomy[g],anatomy[h],adj)) & {'different_digits_L','different_digits_R','cross_digits','cross_hands','hand_opposite_forearm'}
        a,b=sorted(map(int,m.geom_bodyid[[g,h]]))
        allowed=not adj and ((a<<16)|b) not in exclude and bool(m.geom_contype[g]&m.geom_conaffinity[h] or m.geom_contype[h]&m.geom_conaffinity[g])
        assert allowed==(arm=='on' and bool(tags) and not adj),(g,h,m.nexclude,allowed,tags)
        if allowed: result[g,h]=tags
    assert len(result)==(845 if arm=='on' else 0)
    return result
def replay(case,cat):
    from diagnose import load_case
    import csv,json
    info,root,names,qs=load_case(case)
    out=ROOT/'validation_v296'/cat/'on'
    m=mj.MjModel.from_binary_path(str(out/'compiled.mjb'));d=mj.MjData(m)
    pairs=pair_map(m,'on')
    addresses=[next(m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.endswith('_'+n)) for n in names]
    tags=sorted(set.union(*pairs.values()))
    rows=[]
    for i,q in enumerate(qs):
        d.qpos[:7]=root[i];d.qpos[addresses]=q;mj.mj_forward(m,d)
        depth=dict.fromkeys(tags,0.)
        for c in d.contact:
            key=tuple(sorted(map(int,c.geom)))
            if c.efc_address>=0:
                for tag in pairs.get(key,()):depth[tag]=max(depth[tag],-1000*c.dist)
        rows.append(depth)
    with (out/f'{case}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=tags);w.writeheader();w.writerows(rows)
    (out/f'{case}.json').write_text(json.dumps({t:dict(max_mm=max(r[t] for r in rows),frames=sum(r[t]>0 for r in rows),total=len(rows)) for t in tags},indent=2))
if __name__=='__main__':replay(*sys.argv[1:])
