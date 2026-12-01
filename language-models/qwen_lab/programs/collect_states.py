"""Observational statistics of model-generated reasoning. No fitting or search.
Reuses supplied AHA decoder_layers/load utilities under MIT.
"""
import gzip,json,time
from pathlib import Path
import torch
from lab import load_model,write
from aha.model import decoder_layers

def main():
    tok,m=load_model();layers=decoder_layers(m)
    rows=[]
    for p in sorted(Path('outputs/baseline_fit32_8k').glob('batch-*.json.gz')):
        rows.extend(json.load(gzip.open(p,'rt')))
    records=[];cache=[]
    for i,r in enumerate(rows):
        pre=tok(r['prompt'],add_special_tokens=False).input_ids
        gen=r['token_ids'];n=len(gen)
        # Disjoint and explicitly located windows; own generated tokens only.
        windows={'early':(0,min(n,256)), 'late':(max(0,n-256),n)}
        if r['loop_onset'] is not None:
            a=min(n-256,max(256,int(r['loop_onset'])+128));windows['loop']=(max(0,a),min(n,a+256))
        close=tok.convert_tokens_to_ids('</think>')
        if close in gen:
            e=gen.index(close);windows['pre_end']=(max(0,e-128),e+1)
            windows['post_end']=(e+1,min(n,e+129))
        stats={l:{} for l in range(len(layers))};hooks=[]
        def save(l,name,x):
            x=x[0].detach()
            for w,(a,b) in windows.items():
                v=x[len(pre)+a:len(pre)+b].float()
                if len(v):
                    stats[l][w+'_'+name+'_mean']=v.mean(0).cpu()
                    stats[l][w+'_'+name+'_rms']=v.square().mean(0).sqrt().cpu()
        for l,layer in enumerate(layers):
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(lambda mod,args,l=l:save(l,'h',args[0])))
            hooks.append(layer.register_forward_hook(lambda mod,args,out,l=l:save(l,'r',out[0] if isinstance(out,tuple) else out)))
        t=time.time()
        try:
            o=m(input_ids=torch.tensor([pre+gen],device='cuda'),use_cache=False,logits_to_keep=1)
            del o
        finally:
            for h in hooks:h.remove()
        torch.cuda.synchronize()
        meta={k:r[k] for k in ['id','correct','cut','tokens','loop_onset','dup_frac','gold','prediction']}
        meta.update(index=i,windows=windows,seconds=time.time()-t)
        records.append(meta);cache.append(stats)
        print(json.dumps(meta),flush=True)
        Path('cache').mkdir(exist_ok=True)
        torch.save({'records':records,'stats':cache},'cache/fit32_states.pt')
    write('evidence/fit32_windows.json',records)
    # Report coordinate-wise observational contrasts. Not candidate evaluations.
    bad=[i for i,r in enumerate(records) if r['loop_onset'] is not None]
    good=[i for i,r in enumerate(records) if r['correct'] and not r['cut'] and r['loop_onset'] is None]
    contrasts={}
    if bad and good:
        for l in range(len(layers)):
            b=torch.stack([cache[i][l]['loop_h_mean'] for i in bad]).mean(0)
            g=torch.stack([cache[i][l]['early_h_mean'] for i in good]).mean(0)
            rms=torch.stack([cache[i][l]['early_h_rms'] for i in good]).square().mean(0).sqrt()
            d=b-g
            scale=(rms+0.1*rms.mean()).clamp_min(1e-4)
            scores=(d/scale).abs();ii=scores.topk(12).indices
            D=layers[l].mlp.down_proj.weight.float().detach().cpu()
            report={'layer':l,'bad_count':len(bad),'good_count':len(good),'difference_norm':d.norm().item(),'write_norm':(D@d).norm().item(),'mean_bad_norm':b.norm().item(),'mean_good_norm':g.norm().item(),'top_neurons':[{'index':int(j),'score':scores[j].item(),'bad':b[j].item(),'good':g[j].item(),'good_rms':rms[j].item()} for j in ii]}
            contrasts[l]=report;print('CONTRAST',json.dumps(report),flush=True)
        write('evidence/activation_contrasts.json',contrasts)
if __name__=='__main__':main()
