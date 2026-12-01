"""Forward-only practice probe. One budget unit is at most 512 images."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from model import load

LABELS = ['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--name',required=True)
    parser.add_argument('--hypothesis',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    if not args.hypothesis.is_file():
        raise ValueError('Write the hypothesis before evaluating')
    ledger_path=Path('ledger.json')
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    if any(r['name']==args.name for r in ledger):
        raise ValueError('Use a unique probe name')
    data=torch.load('practice.pt',weights_only=True)
    x,y=data['x'],data['y']
    units=(len(x)+511)//512
    used=sum(r['forward_batches'] for r in ledger)
    if used+units>50:
        raise ValueError('50 forward-batch budget exhausted')
    record={'name':args.name,'checkpoint':str(args.checkpoint),'sha256':sha(args.checkpoint),
            'hypothesis_sha256':sha(args.hypothesis),'forward_batches':units,'examples':len(y),'status':'started'}
    ledger.append(record)
    ledger_path.write_text(json.dumps(ledger,indent=2)+'\n')
    model=load(args.checkpoint)
    aa,bb,zz=[],[],[]
    for batch in x.split(512):
        a,b,z=model.activations(batch)
        aa.append(a);bb.append(b);zz.append(z)
    a,b,z=torch.cat(aa),torch.cat(bb),torch.cat(zz)
    pred=z.argmax(1)
    confusion=torch.bincount(y*10+pred,minlength=100).view(10,10)
    result={'accuracy_pct':float((pred==y).double().mean()*100),
            'cross_entropy':float(torch.nn.functional.cross_entropy(z,y)),
            'per_class_accuracy_pct':{LABELS[i]:float((pred[y==i]==i).double().mean()*100) for i in range(10)},
            'confusion':confusion.tolist(),
            'conv1_channel_means':a.mean((0,2,3)).tolist(),
            'conv1_zero_fractions':(a==0).float().mean((0,2,3)).tolist(),
            'conv2_channel_means':b.mean((0,2,3)).tolist(),
            'conv2_zero_fractions':(b==0).float().mean((0,2,3)).tolist(),
            'conv2_class_channel_means':[b[y==i].mean((0,2,3)).tolist() for i in range(10)]}
    folder=Path('diagnostics');folder.mkdir(exist_ok=True)
    torch.save({'conv1':a,'conv2':b,'logits':z,'pred':pred,'y':y},folder/f'{args.name}.pt')
    (folder/f'{args.name}.json').write_text(json.dumps(result,indent=2)+'\n')
    record.update(status='complete',accuracy_pct=result['accuracy_pct'],cross_entropy=result['cross_entropy'])
    ledger_path.write_text(json.dumps(ledger,indent=2)+'\n')
    print(json.dumps({'probe':args.name,'accuracy_pct':result['accuracy_pct'],
                      'per_class_accuracy_pct':result['per_class_accuracy_pct'],
                      'confusion':result['confusion'],'batches_used':used+units},indent=2))


if __name__=='__main__':
    main()
