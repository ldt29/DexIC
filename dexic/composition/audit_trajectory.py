"""Independent recorded-state diagnostics; never change native success thresholds."""
import sys,json
from pathlib import Path
import numpy as np
from dexic.composition.common import read,save
p=Path(sys.argv[1]);o=read(p/'outcome.json');robot=o['job']['robot'];n=o['job']['n'];letters='abcdef'[:n]
if robot=='H2':z=np.load(p/'episode.chaintrace.npz');root=z['root'];objects={x:z[x] for x in letters};phase=z['stage'].astype(str)
else:z=np.load(p/'native/trace.npz',allow_pickle=True);root=z['root_pose_xyzw'];objects={x:z['object_'+x+'_pose_xyzw'] for x in letters};phase=z['rows'][:,0].astype(str)
q=root[:,3:7];up=1-2*(q[:,0]**2+q[:,1]**2)/np.sum(q*q,axis=-1)
audit={'physics_pid':o['physics_pid'],'recorded_steps':len(root),'duration_s':len(root)*.02,'root_height_min_m':float(root[:,2].min()),'root_up_min':float(up.min()),'phase_counts':dict(zip(*[x.tolist() for x in np.unique(phase,return_counts=True)])),'objects':{},'diagnostic_only':True}
if robot=='H2':
 for x in letters:
  path=str(p/'episode')+('' if x=='a' else '_'+x)+'.npz'
  if not Path(path).exists():continue
  t=np.load(path);e=np.linalg.norm(t['object'][:,0,:3]-t['ref_obj_p'][t['f'][:,0]],axis=-1)
  audit['objects'][x]={'tracking_error_max_m':float(e.max()),'tracking_error_mean_m':float(e.mean()),'all_recorded_frames_within_0_25m':bool((e<=.25).all()),'lift_audit':read(str(p/'episode')+('' if x=='a' else '_'+x)+'.audit.json',{})}
save(p/'trajectory_diagnostics.json',audit)
print(json.dumps({k:v for k,v in audit.items() if k not in ['objects','phase_counts']},indent=2))
