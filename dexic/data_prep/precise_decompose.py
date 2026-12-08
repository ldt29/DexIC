import os,sys,json,hashlib,traceback
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np,trimesh,coacd
from pxr import Usd,UsdGeom,UsdPhysics,Gf,Vt
R=Path.cwd();D=R/'artifacts/orchestrator-preview/hand-h2-training-object-alignment-v1';manifest=json.loads((D/'all4510-assets/manifest.json').read_text());idx=int(sys.argv[1]);item=manifest['results'][idx];src=Path(item['source']);assert hashlib.sha256(src.read_bytes()).hexdigest()==item['source_sha256'];out=R/'artifacts/h2-walkdata-v289/assets'/item['source_sha256'][:16];out.mkdir(parents=True,exist_ok=False);mesh=trimesh.load(src,process=False,force='mesh');processed=trimesh.load(src,process=True,force='mesh');assert len(processed.faces)>0;params={'threshold':.01,'preprocess_mode':'on','preprocess_resolution':200,'resolution':2000,'mcts_max_depth':1,'mcts_nodes':20,'mcts_iterations':5,'merge':False,'decimate':False,'seed':0};print('START',idx,str(src),flush=True);parts=coacd.run_coacd(coacd.Mesh(processed.vertices,processed.faces),**params);assert parts
stage=Usd.Stage.CreateNew(str(out/'asset.usda'));UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);root=UsdGeom.Xform.Define(stage,'/Object');stage.SetDefaultPrim(root.GetPrim());UsdPhysics.RigidBodyAPI.Apply(root.GetPrim());UsdGeom.Xform.Define(stage,'/Object/geometry')
def add(name,v,f,collision=False):
 m=UsdGeom.Mesh.Define(stage,'/Object/geometry/'+name);m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in v]));m.CreateFaceVertexCountsAttr(Vt.IntArray([3]*len(f)));m.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(f).reshape(-1).tolist()));m.CreateSubdivisionSchemeAttr().Set('none')
 if collision:m.CreateVisibilityAttr().Set('invisible');UsdPhysics.CollisionAPI.Apply(m.GetPrim()).CreateCollisionEnabledAttr().Set(True);UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr().Set('convexHull')
add('visual',mesh.vertices,mesh.faces)
for i,(v,f) in enumerate(parts):
 np.savez_compressed(out/f'part-{i:04d}.npz',vertices=v,faces=f);add(f'part_{i:04d}',v,f,True)
stage.GetRootLayer().Save();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();(out/'build.json').write_text(json.dumps({'source':str(src),'source_sha256':sha(src),'asset_sha256':sha(out/'asset.usda'),'parameters':params,'parts':len(parts),'source_vertices':len(mesh.vertices),'source_faces':len(mesh.faces),'source_watertight':bool(mesh.is_watertight),'processed_for_decomposition':True,'training_accepted':False,'physical_mass_status':'not specified','note':'Source visual uses unprocessed exact OBJ; collision uses CoACD on processed mesh; acceptance/dynamics not validated.'},indent=2));print('DONE',idx,len(parts),flush=True)
