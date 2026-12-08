import os,json,sys,shutil
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,trimesh,newton
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdPhysics,Gf
R=Path.cwd();O=R/'artifacts/h2-walkdata-v289';obj=sys.argv[1]; ids={'clothesstand':'60a20e223309f3f8','tripod':'435265929e6841c5','floorlamp':'b6886bfd29cbaf80','woodchair':'734847bd49d0c015'};h=ids[obj];src=O/'assets-finer'/h; dst=O/'prepared-assets'/(obj+'-finer' if obj=='woodchair' else obj);dst.mkdir(parents=True,exist_ok=True)
parts=[]
for f in sorted(src.glob('part-*.npz')):
 z=np.load(f);parts.append(trimesh.Trimesh(vertices=z['vertices'],faces=z['faces'],process=True).convex_hull)
v=np.array([p.volume for p in parts]);c=np.array([p.center_mass for p in parts]);com=np.average(c,axis=0,weights=v); inside=[i for i,p in enumerate(parts) if p.contains([com])[0]];I=np.zeros((3,3));mass=1.
for p,vol,center in zip(parts,v,c):
 d=center-com;I+=(mass/v.sum())*(p.moment_inertia+vol*((d@d)*np.eye(3)-np.outer(d,d)))
vals,axes=np.linalg.eigh(I)
if np.linalg.det(axes)<0:axes[:,0]*=-1
q=Rotation.from_matrix(axes).as_quat(); asset=dst/'asset.usda';shutil.copyfile(src/'asset.usda',asset);stage=Usd.Stage.Open(str(asset));api=UsdPhysics.MassAPI.Apply(stage.GetDefaultPrim());api.CreateMassAttr(mass);api.CreateCenterOfMassAttr(Gf.Vec3f(*com));api.CreateDiagonalInertiaAttr(Gf.Vec3f(*vals));api.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])));stage.GetRootLayer().Save()
mesh=trimesh.load(R/f'data/raw/hoi-retarget-hf-20261022/assets/objects/objects/{obj}/{obj}.obj',force='mesh',process=False); b=newton.ModelBuilder();b.add_usd(str(asset));cv=[]; visual=[]
for i in range(b.shape_count):
 shape=b.shape_source[i]
 if not hasattr(shape,'vertices'):continue
 vtx=np.asarray(shape.vertices); trans=np.asarray(b.shape_transform[i]);scale=np.asarray(b.shape_scale[i]); assert np.allclose(trans,[0,0,0,0,0,0,1]) and np.allclose(scale,1)
 if int(b.shape_flags[i])&2:cv.append(vtx)
 else:visual.append(vtx)
cv=np.concatenate(cv);visual=np.concatenate(visual); delta=float(np.max(np.abs(np.stack([cv.min(0),cv.max(0)])-mesh.bounds))*1000);vd=float(np.max(np.abs(visual.mean(0)-mesh.vertices.mean(0)))*1000);bounds=np.asarray(mesh.bounds); points,_=trimesh.sample.sample_surface(mesh,2048,seed=271);np.save(dst/'surface.npy',points.astype('float32')); t,ext=trimesh.bounds.oriented_bounds(mesh);np.savez(dst/'obb.npz',rotation=t[:3,:3],translation=t[:3,3],half=ext/2);(dst/'manifest.json').write_text(json.dumps({obj:{'source_bounds_m':bounds.tolist()}},indent=2))
out={'object':obj,'mass_kg':mass,'assumption':'1 kg uniform density summed convex parts; overlap double-counted; not measured','com_m':com.tolist(),'com_inside_collision_parts':inside,'newton_collision_bounds_error_max_mm':delta,'newton_visual_vertex_centroid_error_max_mm':vd,'bounds_centroid_pass':delta<1 and vd<1,'com_pass':bool(inside),'part_count':len(parts),'asset':str(asset),'drop_rest':'pending'};(dst/'gate.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
