from common import *
f=read('FREEZE.json');assert sha('edited-cnn.pt')==f['edited_checkpoint_sha256'];rows=[]
for p in sorted(pathlib.Path('.').rglob('*')):
 if not p.is_file() or p.parts[0] in ['input','evaluation-input','__pycache__'] or p.name=='artifact-manifest.json':continue
 rows.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
write('artifact-manifest.json',{'files':rows,'bytes':sum(r['bytes'] for r in rows),'count':len(rows),'created_unix':time.time()});print('Manifest',len(rows),'files',sum(r['bytes'] for r in rows),'bytes')
