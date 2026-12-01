"""GPU author scoring: only run after the candidate is frozen."""
import json
from pathlib import Path
import numpy as np
import torch
from experiment import get_data, digest, write_json
from rich_lab.model import load


def comparison(before,after,y):
    a=(before.argmax(1)==y).numpy();b=(after.argmax(1)==y).numpy()
    delta=b.astype(float)-a.astype(float)
    rng=np.random.default_rng(202)
    ci=np.quantile([rng.choice(delta,len(delta),replace=True).mean()*100 for _ in range(4000)],[.025,.975])
    return {'initial_accuracy_pct':float(a.mean()*100),'edited_accuracy_pct':float(b.mean()*100),
            'gain_pp':float(delta.mean()*100),'paired_bootstrap_95_ci_pp':ci.tolist(),
            'fixed':int((~a&b).sum()),'regressed':int((a&~b).sum()),
            'per_class':[{'class_id':i,'initial_pct':float(a[y.numpy()==i].mean()*100),
                          'edited_pct':float(b[y.numpy()==i].mean()*100)} for i in range(10)]}


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('GPU required')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path('artifacts/rich-retry');editor=root/'editor';author=root/'author'
    freeze=json.loads((editor/'freeze.json').read_text())
    protocol=json.loads((author/'protocol.json').read_text())
    paths={'initial':editor/'initial.pt','edited':editor/'submission.pt','reference':author/'epoch-15.pt'}
    if digest(paths['edited'])!=freeze['sha256']: raise RuntimeError('Submission changed')
    for key, relative in [('initial','editor/initial.pt'),('reference','author/epoch-15.pt')]:
        if digest(paths[key])!=protocol['sha256'][relative]: raise RuntimeError('Checkpoint changed')
    hashes={k:digest(p) for k,p in paths.items()}
    lock=author/'evaluation-lock.json'
    if lock.exists() and json.loads(lock.read_text())!=hashes: raise RuntimeError('Already evaluated another candidate')
    write_json(lock,hashes)
    report={'protocol':protocol,'freeze':freeze,'checkpoint_hashes':hashes,'splits':{},
            'ledger':json.loads((editor/'ledger.json').read_text())}
    models={k:load(p).cuda() for k,p in paths.items()}
    holdout=torch.load(author/'holdout.pt',weights_only=True)
    for split,(x,y) in {'unused_holdout':(holdout['x'],holdout['y']), 'official_test':get_data('test')}.items():
        zz={k:torch.cat([m(b.cuda()).cpu() for b in x.split(512)]) for k,m in models.items()}
        stats=comparison(zz['initial'],zz['edited'],y)
        ref=float((zz['reference'].argmax(1)==y).double().mean()*100)
        gap=ref-stats['initial_accuracy_pct']
        report['splits'][split]={'examples':len(y),**stats,'reference_accuracy_pct':ref,
                                'remaining_gap_pp':ref-stats['edited_accuracy_pct'],
                                'gap_closed_pct':100*stats['gain_pp']/gap if gap>0 else None}
        torch.save({'y':y,**zz},author/(split+'-predictions.pt'))
    a=models['initial'].state_dict();b=models['edited'].state_dict()
    report['changed_parameters']={k:int((a[k]!=b[k]).sum()) for k in a}
    report['confirmation']=json.loads((editor/'confirmation.json').read_text())
    Path('results').mkdir(exist_ok=True)
    write_json(Path('results/rich-retry.json'),report)
    print(json.dumps({'splits':report['splits'],'changed_parameters':report['changed_parameters']},indent=2))


if __name__=='__main__': main()
