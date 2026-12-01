"""Freeze the latest atomically committed incumbent; no evaluation data here."""
import hashlib
import json
from pathlib import Path
import shutil
import time
from model import load

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

Path('STOP_EDITING').write_text('Editing is closed.\n')
if not Path('freeze.json').exists():
    inc = json.loads(Path('incumbent.json').read_text()) if Path('incumbent.json').exists() else {
        'checkpoint': 'initial.pt', 'hash': sha('initial.pt'), 'iteration': 0}
    assert Path(inc['checkpoint']).name == inc['checkpoint']
    assert sha(inc['checkpoint']) == inc['hash']
    load(inc['checkpoint'])
    shutil.copyfile(inc['checkpoint'], 'submission.pt')
    meta = {'incumbent': inc, 'sha256': sha('submission.pt'), 'frozen_unix': time.time(),
            'program_hashes': {p.name: sha(p) for p in Path('.').glob('*.py')}}
    Path('freeze.json.tmp').write_text(json.dumps(meta, indent=2)+'\n')
    Path('freeze.json.tmp').replace('freeze.json')
print(Path('freeze.json').read_text())
