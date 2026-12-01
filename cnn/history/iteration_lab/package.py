"""Hash and package the completed experiment for local retention."""
import hashlib,json,tarfile
from pathlib import Path
root=Path('artifacts/iteration-run')
manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in str(p)}
Path('results/iteration-run-files.json').write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open('artifacts/iteration-run-completed.tar.gz','w:gz',compresslevel=3) as t:
 for p in manifest:t.add(p,arcname=p)
 for p in ['results/iteration-run.json','results/iteration-run-files.json','preparation.log','audit.log','evaluation.log']:t.add(p,arcname=p)
print('packaged',len(manifest),'files',Path('artifacts/iteration-run-completed.tar.gz').stat().st_size)
