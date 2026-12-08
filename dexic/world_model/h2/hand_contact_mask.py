"""Independent candidate: change hand geom masks, preserve foot masks and contact threshold."""
import numpy as np

def classify(geom_names,geom_body_names,robot_body_names):
 if len(geom_names)!=len(geom_body_names):raise ValueError("geom/body size mismatch")
 groups={}
 for side,alias in (("left","L_"),("right","R_")):
  bodies=[n for n in robot_body_names if n.startswith(("dex5_"+side+"_",alias))]
  if len(bodies)!=21 or len(set(bodies))!=21:raise ValueError(f"unexpected {side} hand bodies: {len(bodies)}")
  mask=np.zeros(len(geom_names),bool);found=set()
  for i,(geom,body) in enumerate(zip(geom_names,geom_body_names)):
   if "/Robot/" not in geom:continue
   matched=[n for n in bodies if body.endswith("_"+n)]
   if len(matched)>1:raise ValueError("ambiguous hand body "+body)
   if matched:mask[i]=True;found.add(matched[0])
  if set(bodies)!=found:raise ValueError("uncovered hand bodies: "+str(set(bodies)-found))
  groups[side]=mask
 if np.any(groups["left"]&groups["right"]):raise ValueError("cross-hand geometry overlap")
 return groups

def install(env,model,mujoco):
 import torch,warp as wp,types
 names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or "" for i in range(model.ngeom)];body=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[i])) or "" for i in range(model.ngeom)];groups=classify(names,body,env.robot.body_names)
 env.geom_hand_left=torch.as_tensor(groups["left"],device=env.device);env.geom_hand_right=torch.as_tensor(groups["right"],device=env.device)
 if bool((env.geom_hand_left&env.geom_left).any()) or bool((env.geom_hand_right&env.geom_right).any()):raise RuntimeError("hand and foot masks overlap")
 def update(self):
  contact=self._mjc_data.contact;geom=wp.to_torch(contact.geom).long();worlds=wp.to_torch(contact.worldid).long();nacon=wp.to_torch(self._mjc_data.nacon)[0];valid=(torch.arange(geom.shape[0],device=self.device)<nacon)&(worlds>=0)&(worlds<self.N);valid&=(wp.to_torch(contact.efc_address)[:,0]>=0);g0=geom[:,0].clamp(0,len(self.geom_object)-1);g1=geom[:,1].clamp(0,len(self.geom_object)-1);obj0,obj1=self.geom_object[g0],self.geom_object[g1];out=torch.zeros(self.N,2,device=self.device)
  for i,hand in enumerate((self.geom_hand_left,self.geom_hand_right)):
   hit=valid&((obj0&hand[g1])|(obj1&hand[g0]));out[:,i].scatter_add_(0,worlds.clamp(0,self.N-1),hit.float())
  self.hand_contact=(out>0).float()
 env._update_hand_contact=types.MethodType(update,env)
 return groups
