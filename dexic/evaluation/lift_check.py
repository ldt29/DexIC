import json
from pathlib import Path
import numpy as np,trimesh
from scipy.spatial.transform import Rotation
R=Path.cwd();O=R/'artifacts/h2-walkdata-v289';data=json.load(open(O/'preliminary_candidates.json'));cache={};result=[]
for row in data['candidates']:
 obj=row['object']
 if obj not in cache:
  mesh=trimesh.load(R/f'data/raw/hoi-retarget-hf-20261022/assets/objects/objects/{obj}/{obj}.obj',force='mesh',process=False);cache[obj]=np.asarray(mesh.convex_hull.vertices)
 with np.load(row['path']) as z:
  pos=z['object_pos_30hz']; q=z['object_quat_wxyz_30hz']; rot=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix(); vert=cache[obj];low=np.min(rot[:,2,:]@vert.T,axis=1)+pos[:,2];flags=z['contact_flags_30hz'][:,:2].astype(bool)
  gate=np.load(Path(row['path']).parent/'finger/candidate_finger.npz')['gate']; assert gate.shape==flags.shape
  lifted=low>.02; rising=np.r_[False,np.diff(pos[:,2])*30>.01]; eligible=lifted&(flags&gate).any(axis=1);speed=np.linalg.norm(np.diff(pos,axis=0)*30,axis=1)
  vz=np.r_[0,np.diff(pos[:,2])*30]; rising_speeds=vz[eligible&rising]; row.update(rising_vertical_speed_p95_m_s=float(np.percentile(rising_speeds,95)) if len(rising_speeds) else None,initial_clearance_m=float(low[0]),max_clearance_m=float(low.max()),labelled_close_lift_frames=int(eligible.sum()),labelled_close_rising_frames=int((eligible&rising).sum()),object_speed_p95_m_s=float(np.percentile(speed,95)))
  result.append(row)
result.sort(key=lambda x:(x['object'],x['object_speed_p95_m_s']>.5,-x['labelled_close_rising_frames'],-x['labelled_close_lift_frames']))
(O/'lift_checks.json').write_text(json.dumps(result,indent=2)+'\n');print('checked',len(result))
for o in ('largebox','clothesstand','tripod','floorlamp','woodchair'):
 print(o,[(x['clip_id'],round(x['max_clearance_m'],2),x['labelled_close_lift_frames'],x['labelled_close_rising_frames'],round(x['object_speed_p95_m_s'],2)) for x in result if x['object']==o][:6])
