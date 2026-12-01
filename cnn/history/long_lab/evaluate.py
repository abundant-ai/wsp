"""Score every frozen milestone only after the complete 200-batch experiment."""
import json
from pathlib import Path
import numpy as np
import torch
from experiment import get_data,digest,write_json
from long_lab.model import load

def compare(a,b,y):
    a=(a.argmax(1)==y).numpy();b=(b.argmax(1)==y).numpy();d=b.astype(float)-a.astype(float)
    rng=np.random.default_rng(303)
    ci=np.quantile([rng.choice(d,len(d),replace=True).mean()*100 for _ in range(4000)],[.025,.975])
    return {'before_pct':float(a.mean()*100),'after_pct':float(b.mean()*100),
            'gain_pp':float(d.mean()*100),'ci95_pp':ci.tolist(),
            'fixed':int((~a&b).sum()),'regressed':int((a&~b).sum())}

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path('artifacts/long-run');e=root/'editor';a=root/'author'
    freeze=json.loads((e/'freeze.json').read_text());protocol=json.loads((a/'protocol.json').read_text())
    ledger=json.loads((e/'ledger.json').read_text());assert sum(r['batches'] for r in ledger)==200
    paths={'initial':e/'initial.pt',**{str(m):e/f'milestone-{m}.pt' for m in [25,50,100,200]},'reference':a/'epoch-15.pt'}
    for name,path in paths.items():
        h=digest(path)
        if name in ['25','50','100','200']:assert h==freeze['milestones'][name]['sha256']
        elif name=='initial':assert h==protocol['sha256']['editor/initial.pt']
        else:assert h==protocol['sha256']['author/epoch-15.pt']
    hashes={k:digest(p) for k,p in paths.items()}
    lock=a/'evaluation-lock.json'
    if lock.exists():assert json.loads(lock.read_text())==hashes
    write_json(lock,hashes)
    models={k:load(p).cuda() for k,p in paths.items()}
    report={'protocol':protocol,'freeze':freeze,'hashes':hashes,'splits':{},
            'candidate_weight_edits':len(list(e.glob('c*.patch.json'))),'ledger':ledger}
    data={}
    for name in ['confirmation','holdout']:
        d=torch.load(a/(name+'.pt'),weights_only=True);data[name]=(d['x'],d['y'])
    data['official_test']=get_data('test')
    for split,(x,y) in data.items():
        zz={k:torch.cat([model(b.cuda()).cpu() for b in x.split(512)]) for k,model in models.items()}
        ref=float((zz['reference'].argmax(1)==y).double().mean()*100)
        baseline=float((zz['initial'].argmax(1)==y).double().mean()*100)
        result={'examples':len(y),'initial_pct':baseline,'reference_pct':ref,'milestones':{}}
        for m in ['25','50','100','200']:
            c=compare(zz['initial'],zz[m],y)
            c['gap_closed_pct']=100*c['gain_pp']/(ref-baseline) if ref>baseline else None
            c['remaining_gap_pp']=ref-c['after_pct'];result['milestones'][m]=c
        result['longer_vs_shorter']={f'{later}_vs_{earlier}':compare(zz[earlier],zz[later],y)
                                   for earlier,later in [('25','50'),('50','100'),('100','200'),('25','200'),('50','200')]}
        torch.save({'y':y,**zz},a/(split+'-predictions.pt'));report['splits'][split]=result
    report['changes']={}
    initial=models['initial'].state_dict()
    for m in ['25','50','100','200']:
        s=models[m].state_dict();report['changes'][m]={k:int((v!=s[k]).sum()) for k,v in initial.items()}
    Path('results').mkdir(exist_ok=True);write_json(Path('results/long-run.json'),report)
    print(json.dumps({'candidate_weight_edits':report['candidate_weight_edits'],'splits':report['splits'],'changes':report['changes']},indent=2))

if __name__=='__main__':main()
