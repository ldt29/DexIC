import json,subprocess,sys,shutil
from pathlib import Path
O=Path('artifacts/h2-walkdata-v289'); rows=json.loads((O/'lift_checks.json').read_text()); obj=sys.argv[1]
rows=[x for x in rows if x['object']==obj and x['max_clearance_m']>.04 and x['labelled_close_rising_frames']>=10]
rows.sort(key=lambda x:(x['object_speed_p95_m_s'], -x['labelled_close_rising_frames']))
rows=rows[:10]; assert len(rows)==10
out=O/f'{obj}-multi';(out/'motions').mkdir(parents=True,exist_ok=True);(out/'references').mkdir(exist_ok=True);(out/'heldout/motions').mkdir(parents=True,exist_ok=True);(out/'heldout/references').mkdir(exist_ok=True)
for i,r in enumerate(rows):
 name=r['clip_id'].split('/')[-1]; tmp=O/'exports'/name
 if not tmp.exists():
  subprocess.run([str(Path.cwd()/'artifacts/supermimic-vibed-native-v231/venv-cuda/bin/python'),'artifacts/h2-separate-walk-pilot-v2-code-20261109/export_supermimic_candidate.py','--input',r['path'],'--output',str(tmp),'--name',name],check=True)
 target=out if i<8 else out/'heldout'
 for part,ext in [('motions','csv'),('references','npz')]:shutil.copyfile(tmp/part/f'{name}.{ext}',target/part/f'{name}.{ext}')
(out/'selection.json').write_text(json.dumps({'selection_method':'lowest object speed among clips with >=10 close labelled rising frames and >4cm peak clearance; not visually matched','train':rows[:8],'heldout':rows[8:]},indent=2)+'\n')
