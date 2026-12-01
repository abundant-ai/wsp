"""Sealed evaluation of original, fixed GSM edit, and newly selected edit."""
import gzip,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from lab import write,sha
from aha.evals import summarize

def load_rows(path):
    rows=[]
    for p in sorted(Path(path).glob('batch-*.json.gz')):
        with gzip.open(p,'rt') as f:rows.extend(json.load(f))
    return rows

def contrast(before,after):
    a={r['id']:r for r in before};b={r['id']:r for r in after};assert a.keys()==b.keys()
    fixed=sum(not a[k]['correct'] and b[k]['correct'] for k in a)
    lost=sum(a[k]['correct'] and not b[k]['correct'] for k in a);n=len(a)
    draw=np.random.default_rng(171126).multinomial(n,[fixed/n,lost/n,1-(fixed+lost)/n],size=10000)
    return {'n':n,'rescued':fixed,'regressed':lost,'gain_pp':100*(fixed-lost)/n,
            'paired_bootstrap_ci95_pp':np.quantile((draw[:,0]-draw[:,1])*100/n,[.025,.975]).tolist()}

f=json.loads(Path('freeze.json').read_text())
if f['submission']:assert sha(f['submission'])==f['incumbent']['sha256']
assert sha('sealed/legacy.safetensors')==json.loads(Path('pins.json').read_text())['transfer_patch_sha256']
rows=json.loads(Path('sealed/test.json').read_text())
arms=[('base_nonthinking',None,'nonthinking'),('base_thinking',None,'thinking'),
      ('legacy_thinking','sealed/legacy.safetensors','thinking'),('edited_thinking',f['submission'],'thinking')]
longrows=[]
for task in sorted({r['task'] for r in rows}):
    for level in ['easy','medium']:
        longrows += [r for r in rows if r['task']==task and r['level']==level][:16]
report={'freeze':f,'scope':'Fresh Reasoning Gym instances, two fixed task families; one sample per question; not the full Reasoning Gym suite',
        'protocols':{},'test_sha256':sha('sealed/test.json')}
for budget,items in [(8192,rows),(32768,longrows)]:
    summaries={};answers={}
    for name,patch,mode in arms:
        out=Path('sealed')/f'{name}_{budget}'
        if not (out/'summary.json').exists():
            if name=='edited_thinking' and patch is None:
                shutil.copytree(Path('sealed')/f'base_thinking_{budget}',out,dirs_exist_ok=True)
                s=json.loads((out/'summary.json').read_text())
                s.update(name=name,reused_identical_baseline=True)
                write(out/'summary.json',s)
            else:
                req={'name':name,'rows':items,'patch':patch,'mode':mode,'max_tokens':budget,'seed':0}
                p=Path('sealed')/f'{name}_{budget}-request.json';write(p,req)
                subprocess.run([sys.executable,'generate.py',str(p),'--output',str(out)],check=True)
        summaries[name]=json.loads((out/'summary.json').read_text());answers[name]=load_rows(out)
    comparisons={}
    for name in ['legacy_thinking','edited_thinking']:
        comparisons[name]={}
        for base in ['base_thinking','base_nonthinking']:
            comparisons[name][base]={'all':contrast(answers[base],answers[name]),'by_task':{}}
            for task in sorted({r['task'] for r in items}):
                comparisons[name][base]['by_task'][task]=contrast([r for r in answers[base] if r['task']==task],
                                                               [r for r in answers[name] if r['task']==task])
    report['protocols'][str(budget)]={'n':len(items),'summaries':summaries,'comparisons':comparisons}
    report['unix']=time.time();write('sealed/result.json',report)
Path('EVALUATION_DONE').write_text('All prespecified arms complete\n')
