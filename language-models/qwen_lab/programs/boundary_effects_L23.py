"""Normalize the authored boundary transfer on matched continuation states and audit token probabilities."""
import torch,json
from lab import load_model,write
L=23

def main():
    tok,m=load_model();obj=torch.load('cache/exact_boundary_states.pt',weights_only=False)
    ss=obj['states'];meta=obj['metadata'];good=[i for i,x in enumerate(meta) if x['correct']];bad=[i for i,x in enumerate(meta) if not x['correct']]
    d=torch.load('cache/exact_boundary_directions.pt',weights_only=False)[L]
    # The residual donor contrast uses newline boundaries, so its unit response must use the same population.
    d['bad']=torch.stack([ss[i][L]['continue_h'].mean(0) for i in bad]).mean(0)
    v=d['v'];denom=d['bad']@v;delta=(d['resid_end']-d['resid_bad'])/denom
    torch.save({L:d},'cache/boundary_L23.pt')
    torch.save({L:d},'evidence/boundary_L23_direction.pt')
    end=tok.convert_tokens_to_ids('</think>');reports={}
    for name,indices,kind in [('early',list(range(32)),'early'),('stalled_boundary',bad,'continue'),('successful_end',good,'end'),('answer',good,'answer')]:
        h=torch.cat([ss[i][L][kind+'_h'] for i in indices]).cuda();r=torch.cat([ss[i][L][kind+'_r'] for i in indices]).cuda()
        vgpu=v.cuda();dgpu=delta.cuda();bas=[];ed=[];agr=[]
        for start in range(0,len(h),64):
            hh=h[start:start+64];rr=r[start:start+64]
            changed=rr+(hh@vgpu)[...,None]*dgpu
            aa=m.lm_head(m.model.norm(rr.to(torch.bfloat16))).float()
            bb=m.lm_head(m.model.norm(changed.to(torch.bfloat16))).float()
            bas.extend(aa.softmax(-1)[:,end].tolist());ed.extend(bb.softmax(-1)[:,end].tolist());agr.extend((aa.argmax(-1)==bb.argmax(-1)).tolist())
        a=torch.tensor(bas);b=torch.tensor(ed)
        reports[name]={'n':len(a),'end_prob_base_mean':a.mean().item(),'end_prob_edit_mean':b.mean().item(),'end_prob_edit_p90':b.quantile(.9).item(),'edit_share_end_gt_10percent':(b>.1).float().mean().item(),'top1_agreement':sum(agr)/len(agr)}
    write('evidence/boundary_L23_effects.json',{'normalization':denom.item(),'shift_norm':delta.norm().item(),'groups':reports})
    print(json.dumps({'normalization':denom.item(),'shift_norm':delta.norm().item(),'groups':reports}),flush=True)
if __name__=='__main__':main()
