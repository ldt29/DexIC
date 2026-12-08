import json, sys
from pathlib import Path
import numpy as np
obj=sys.argv[2] if len(sys.argv)>2 else 'largebox'; p=Path(sys.argv[1]); info=json.loads(p.with_suffix('.json').read_text()); z=np.load(p.with_suffix('.npz'))
mesh=Path('data/raw/hoi-retarget-hf-20261022/assets/objects/objects')/obj/(obj+'.obj')
verts=np.array([[float(x) for x in line.split()[1:4]] for line in mesh.open() if line.startswith('v ')])
q=z['object'][:,0,3:7]; w,x,y,zz=q.T
rot_z=np.stack([2*(x*zz-w*y),2*(y*zz+w*x),1-2*(x*x+y*y)],axis=1)
pos=z['object'][:,0,:3]; low=(rot_z@verts.T).min(axis=1)+pos[:,2]
f=z['f'][:,0].astype(int); ref=z['ref_obj_p'][f]; labels=z['hand_label'][:,0].astype(bool); hit=z['hand_object_hit'][:,0].astype(bool)&labels; speed=z['wrist_object_rel_speed'][:,0]
rise=float(pos[:,2].max()-pos[0,2]); refrise=float(ref[:,2].max()-ref[0,2]); raised=low>.02; n=int((raised&hit.any(axis=1)).sum()); fraction=float((speed[labels]<.2).mean()) if labels.any() else None
carry=bool(info['completion'] and refrise>.05 and rise>.05 and n>=10 and n>=.2*max(1,int(raised.sum())) and fraction is not None and fraction>=.2)
result={'verified_floor_lift':bool(carry and low[0]<=.02),'carried':carry,'initial_clearance_m':float(low[0]),'max_clearance_m':float(low.max()),'actual_rise_m':rise,'reference_rise_m':refrise,'height_mae_m':float(np.mean(np.abs(pos[:,2]-ref[:,2]))),'raised_contact_frames':n,'raised_frames':int(raised.sum()),'labelled_speed_fraction_below_0_2':fraction,'completion':info['completion']}
p.with_suffix('.audit.json').write_text(json.dumps(result,indent=2)+'\n')
