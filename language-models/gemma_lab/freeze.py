import json,shutil,time
from pathlib import Path
from lab import write,sha
Path('STOP_EDITING').write_text('Final evaluation has started; no more editing.\n')
if not Path('freeze.json').exists():
    inc=json.loads(Path('incumbent.json').read_text()) if Path('incumbent.json').exists() else {'patch':None,'sha256':None}
    if inc['patch']:
        assert sha(inc['patch'])==inc['sha256']
        shutil.copyfile(inc['patch'],'submission.safetensors')
    shutil.copyfile('patches/noop_control.safetensors','noop.safetensors')
    write('freeze.json',{'incumbent':inc,'submission':'submission.safetensors' if inc['patch'] else None,
                        'noop':'noop.safetensors','noop_sha256':sha('noop.safetensors'),
                        'unix':time.time(),'program_hashes':{p.name:sha(p) for p in Path('.').glob('*.py')}})
print(Path('freeze.json').read_text())
