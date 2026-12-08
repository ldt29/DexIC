import json,sys
from pathlib import Path
import numpy as np, trimesh, igl
R=Path.cwd(); O=R/'artifacts/h2-walkdata-v289'; obj=sys.argv[1]; ids={'clothesstand':'60a20e223309f3f8','tripod':'435265929e6841c5','floorlamp':'b6886bfd29cbaf80','woodchair':'734847bd49d0c015'}; h=ids[obj]; base=O/'assets-finer'/h if obj in ('clothesstand','tripod','floorlamp','woodchair') else R/'artifacts/orchestrator-preview/hand-h2-training-object-alignment-v1/precise025'/h
src=trimesh.load(R/f'data/raw/hoi-retarget-hf-20261022/assets/objects/objects/{obj}/{obj}.obj',force='mesh',process=False)
vs=[];fs=[];off=0
for p in sorted(base.glob('part-*.npz')):
 a=np.load(p); v=a['vertices']; f=a['faces']; vs.append(v);fs.append(f+off);off+=len(v)
v=np.concatenate(vs).astype('float64'); f=np.concatenate(fs).astype('int32'); pts=[]
for row in json.load(open(O/'preliminary_candidates.json'))['candidates']:
 if row['object']!=obj:continue
 with np.load(row['path']) as z:
  flags=z['contact_flags_50hz'][:,:2].astype(bool);points=z['contact_targets_object_50hz'][:,:2];pts.extend(points[flags])
pts=np.asarray(pts,dtype='float64'); pts=pts[np.linspace(0,len(pts)-1,min(len(pts),5000),dtype=int)]; a=np.sqrt(igl.point_mesh_squared_distance(pts,np.asarray(src.vertices,dtype='float64'),np.asarray(src.faces,dtype='int32'))[0]);b=np.sqrt(igl.point_mesh_squared_distance(pts,v,f)[0]);d=float(np.median(abs(a-b))*1000)
out={'object':obj,'samples':len(pts),'median_abs_contact_distance_discrepancy_mm':d,'contact_gate_pass':d<2,'source_vs_part_bounds_max_mm':float(np.max(abs(src.bounds-np.stack([v.min(axis=0),v.max(axis=0)])))*1000),'limitations':'part triangles, not Newton-compiled; Newton centroid and 2 s drop/rest still required'}
(O/f'{obj}_finer_part_contact_gate.json').write_text(json.dumps(out,indent=2)+'\n'); print(out,flush=True)
