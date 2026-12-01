"""Inspect only supplied checkpoint and own fit baseline; AHA generic utilities (MIT)."""
import json,gzip,time
from pathlib import Path
from lab import load_model,write
from aha.model import decoder_layers
import torch

def main():
    tok,m=load_model()
    print('MODEL',m.__class__.__name__,flush=True)
    print('CONFIG',m.config.to_json_string(),flush=True)
    print('PARAMS',[(n,list(p.shape)) for n,p in m.named_parameters() if n.startswith('model.language_model.') and ('.layers.0.' in n or '.layers.23.' in n or '.layers.' not in n)],flush=True)
    rows=[]
    for p in sorted(Path('outputs/baseline_fit32_8k').glob('batch-*.json.gz')):
        with gzip.open(p,'rt') as f: rows.extend(json.load(f))
    print('ROWS',len(rows),flush=True)
    for i,r in enumerate(rows):
        print(json.dumps({'index':i,**{k:r[k] for k in ['id','gold','prediction','correct','tokens','cut','loop_onset','dup_frac']},'start':r['text'][:1000],'end':r['text'][-1200:]}),flush=True)
    # Timing and layer activation magnitudes on a short known model-generated prefix.
    if not rows:return
    ids=tok(rows[0]['prompt'],return_tensors='pt').input_ids.to('cuda')
    t=time.time()
    out=m(input_ids=ids,use_cache=False,logits_to_keep=1)
    torch.cuda.synchronize()
    print('FORWARD',time.time()-t,'shape',list(out.logits.shape),flush=True)
    write('evidence/architecture.json',{'class':m.__class__.__name__,'config':m.config.to_dict(),'layers':len(decoder_layers(m)),'forward_seconds':time.time()-t})
if __name__=='__main__':main()
