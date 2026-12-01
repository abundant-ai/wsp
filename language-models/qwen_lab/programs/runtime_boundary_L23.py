"""Paired causal runtime input-projection diagnostic; no weights changed.
AHA load, decoder layer access, and grading utilities reused under MIT.
"""
import gzip,json,time,hashlib
from pathlib import Path
import torch
from transformers import LogitsProcessor,LogitsProcessorList
from lab import load_model,write
from aha.model import decoder_layers
from aha.evals import extract_answer,is_correct,loop_stats

# Set by the editor after reviewing observational layer statistics.
LAYER = 23
PROBE_IDS = [5,10,25,3,7,12,22]
NEW_TOKENS = 1024
MODE = "boundary_redirect"

class Presence(LogitsProcessor):
    def __init__(self,initial_prompt_length):self.n=initial_prompt_length
    def __call__(self,input_ids,scores):
        for b in range(len(input_ids)):
            seen=input_ids[b,self.n:].unique()
            scores[b,seen]-=1.5
        return scores

def main():
    tok,m=load_model();layers=decoder_layers(m)
    state=torch.load('cache/boundary_L23.pt',weights_only=False)
    v=state[LAYER]['v'].cuda().float()
    b=state[LAYER]['bad'].cuda().float();g=state[LAYER]['end_h'].cuda().float()
    replacement=v if MODE=='project' else (b-g)/(b@v)
    residual_shift=(state[LAYER]['resid_end']-state[LAYER]['resid_bad']).cuda().float()/(b@v)
    rows=[]
    for p in sorted(Path('outputs/baseline_fit32_8k').glob('batch-*.json.gz')):rows.extend(json.load(gzip.open(p,'rt')))
    evidence=[]
    previous=json.loads(Path('evidence/runtime_residual_redirect_L18.json').read_text())
    for idx in PROBE_IDS:
        r=rows[idx];pids=tok(r['prompt'],add_special_tokens=False).input_ids
        close=tok.convert_tokens_to_ids('</think>')
        n=8192 if r['cut'] else r['token_ids'].index(close)
        prefix=r['token_ids'][:n];ids=torch.tensor([pids+prefix],device='cuda')
        for intervention in [False,True]:
            if not intervention:
                cached=next((x for x in previous if x['index']==idx and not x['intervention']),None)
                if cached and cached['prefix_tokens']==n and cached['new_tokens']<=NEW_TOKENS:
                    entry=dict(cached,baseline_source='evidence/runtime_residual_redirect_L18.json',mode=MODE)
                    evidence.append(entry);write('evidence/runtime_'+MODE+'_L'+str(LAYER)+'.json',evidence)
                    print('REUSED_BASELINE',idx,flush=True)
                    continue
            hook=None
            if intervention:
                def project(mod,args):
                    h=args[0];hf=h.float();return ((hf-(hf@v)[...,None]*replacement).to(h.dtype),)
                if MODE=='boundary_redirect':
                    def redirect(mod,args,out):
                        score=args[0].float()@v
                        return (out.float()+score[...,None]*residual_shift).to(out.dtype)
                    hook=layers[LAYER].mlp.down_proj.register_forward_hook(redirect)
                else:
                    hook=layers[LAYER].mlp.down_proj.register_forward_pre_hook(project)
            torch.manual_seed(100+idx);torch.cuda.manual_seed_all(100+idx)
            t=time.time()
            try:
                o=m.generate(input_ids=ids,max_new_tokens=NEW_TOKENS,do_sample=True,temperature=1.0,top_p=.95,top_k=20,repetition_penalty=1.0,logits_processor=LogitsProcessorList([Presence(len(pids))]),use_cache=True,pad_token_id=tok.eos_token_id)
            finally:
                if hook:hook.remove()
            new=o[0,ids.shape[1]:].tolist();text=tok.decode(prefix+new,skip_special_tokens=False);pred=extract_answer(text)
            entry={'index':idx,'id':r['id'],'layer':LAYER,'mode':MODE,'intervention':intervention,'prefix_tokens':n,'new_tokens':len(new),'terminated':len(new)<NEW_TOKENS,'seconds':time.time()-t,'closed_think':close in new,'prediction':pred,'correct':bool(is_correct(pred,r['gold'])),'continuation':tok.decode(new,skip_special_tokens=False),'new_ids':new,**loop_stats(new)}
            evidence.append(entry);write('evidence/runtime_'+MODE+'_L'+str(LAYER)+'.json',evidence)
            print(json.dumps({k:v for k,v in entry.items() if k!='new_ids'}),flush=True)
if __name__=='__main__':main()
