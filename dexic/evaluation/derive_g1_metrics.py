import json,sys
from pathlib import Path
import os
h=Path(__file__).resolve().parent;sys.path.insert(0,str(h.parent/'supermimic-newton-g1-scale-v263/multi/upstream' if os.environ.get('FIXED_FINGERS')=='1' else h/'g1_gain_target/upstream'))
import numpy as np,torch
from dexic.world_model.g1.kinematics import G1Kinematics
from dexic.world_model.g1.mdp import unflatten_state
z=np.load(sys.argv[1]); T,C=z['f'].shape; kin=G1Kinematics('cpu'); idx=[kin.body_names.index(s+'_wrist_yaw_link') for s in ('left','right')];groups=list(z['force_groups'].astype(str)); rows=[]
for i,name in enumerate(z['names'].astype(str)):
 refpath=next((p/name/'reference.npz' for p in [h/'data/clips_train',h/'data/clips_holdout_original',h/'data/clips_holdout_new'] if (p/name/'reference.npz').exists()),None)
 if refpath is None:raise RuntimeError(f'missing reference {name}')
 ref=np.load(refpath); S=unflatten_state(torch.from_numpy(z['next_state'][:,i,:]));bp,bR,bv,bw=kin.forward(*S[:4],S[4],S[5],all_bodies=True);wrist=bp[:,idx];obj=S[6]; speed=(bv[:,idx]-obj[:,None,7:10]-torch.cross(obj[:,None,10:13].expand_as(wrist),wrist-obj[:,None,:3],dim=-1)).norm(dim=-1).numpy()
 clipidx=list(dict.fromkeys(z['names'].astype(str))).index(name); frame=np.clip(z['force_f'][:,i].astype(int)-int(z['clip_start'][clipidx]),0,len(ref['time'])-1);labels=ref['hand_contact_signed'][frame].reshape(T,2,6)>0; active=z['alive'][:,i].astype(bool); hands=labels.any(-1)&active[:,None]; names=ref['hand_contact_signed_names'].astype(str); hit=np.stack([z['force_N'][:,i,groups.index(n)] for n in names],axis=-1).reshape(T,2,6)>1;hit &= labels & active[:,None,None]; lift=(np.gradient(ref['object_pos'][:,2],.02)>.01)[frame]&active&hands.any(-1)
 rows.append(dict(episode=i,clip=name,labelled_hand_samples=int(hands.sum()),labelled_phalanx_hit_samples=int(hit.sum()),relative_wrist_object_speed_mean_m_s=float(speed[hands].mean()) if hands.any() else None,fraction_labelled_hand_speed_under_0_2=float((speed[hands]<.2).mean()) if hands.any() else None,lift_object_height_abs_error_m=float(np.abs(obj[:,2].numpy()-ref['object_pos'][frame,2])[lift].mean()) if lift.any() else None))
Path(sys.argv[2]).write_text(json.dumps({'episodes':rows,'note':'positive source-labelled phalanx >1 N; wrist speed corrects rigid object rotation'},indent=2)+'\n')
