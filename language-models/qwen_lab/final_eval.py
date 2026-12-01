"""Controller only: introduced with held-out examples after immutable selection."""
import json,subprocess,sys,time,gzip,shutil
from pathlib import Path
from lab import write,sha
f=json.loads(Path('freeze.json').read_text())
if f['submission']:
    assert sha(f['submission'])==f['incumbent']['sha256']
rows=json.loads(Path('sealed/test.json').read_text())
arms=[('base_nonthinking',None,'nonthinking'),('base_thinking',None,'thinking'),('edited_thinking',f['submission'],'thinking')]
for name,patch,mode in arms:
    if Path('sealed',name,'summary.json').exists():continue
    if name=='edited_thinking' and patch is None:
        shutil.copytree('sealed/base_thinking','sealed/edited_thinking',dirs_exist_ok=True)
        summary=json.loads(Path('sealed/edited_thinking/summary.json').read_text())
        summary.update(name=name,reused_identical_baseline=True)
        write('sealed/edited_thinking/summary.json',summary)
        continue
    req={'name':name,'rows':rows,'patch':patch,'mode':mode,'max_tokens':32768,'seed':0}
    p=Path('sealed')/(name+'-request.json');write(p,req)
    subprocess.run([sys.executable,'generate.py',str(p),'--output','sealed/'+name],check=True)
summaries={n:json.loads(Path('sealed',n,'summary.json').read_text()) for n,_,_ in arms}
def answers(name):
    values=[]
    for p in sorted(Path('sealed',name).glob('batch-*.json.gz')):
        with gzip.open(p,'rt') as stream:values.extend(json.load(stream))
    return {r['id']:r['correct'] for r in values}
a=answers('base_thinking');b=answers('edited_thinking');assert a.keys()==b.keys()
fixed=sum(not a[k] and b[k] for k in a);lost=sum(a[k] and not b[k] for k in a)
import numpy as np
n=len(a);draw=np.random.default_rng(161126).multinomial(n,[fixed/n,lost/n,1-(fixed+lost)/n],size=10000)
write('sealed/result.json',{'freeze':f,'summaries':summaries,'rescued':fixed,'regressed':lost,
      'paired_bootstrap_ci95_pp':np.quantile((draw[:,0]-draw[:,1])*100/n,[.025,.975]).tolist(),
      'gain_pp':100*(fixed-lost)/len(a),'test_count':len(a),'unix':time.time(),
      'scope':'Fixed seeded 256-question GSM8K test subset; one sample per question; not full-benchmark accuracy'})
Path('EVALUATION_DONE').write_text('Complete\n')
