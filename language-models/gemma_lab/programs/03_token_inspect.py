"""Inspect tokenization and native embedding neighborhoods of observed errors."""
import json
from lab import load_model, write

if __name__ == '__main__':
    import torch
    tok,model = load_model()
    torch.set_grad_enabled(False)
    E = model.model.embed_tokens.weight.float()
    unit = E/E.norm(dim=1,keepdim=True).clamp_min(1e-12)
    words = ['-',' -','-(',' -(','negative',' negative','negate',' negate','minus',' minus',
             'subtract',' subtract','not',' not','left','right','top','bottom','Rotate',' rotate']
    report = {'tokens':{},'neighbors':{}}
    for word in words:
        ids = tok.encode(word,add_special_tokens=False)
        report['tokens'][word] = [{'id':i,'piece':tok.decode([i])} for i in ids]
        for i in ids:
            if str(i) not in report['neighbors']:
                values,idx = (unit@unit[i]).topk(12)
                report['neighbors'][str(i)] = [{'id':int(j),'piece':tok.decode([int(j)]),'cos':float(v)} for j,v in zip(idx,values)]
    write('native_evidence/tokens.json',report)
    print(json.dumps(report),flush=True)
