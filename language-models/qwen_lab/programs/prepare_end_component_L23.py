"""Remove the donor write's components orthogonal to the existing closing-token readout.
Motivated by new lexical/metacognitive loops under the full residual donor write.
Direct projection on existing weights; no gradient, fitting, solver, or search.
"""
import torch,json
from lab import load_model,write
L=23

def main():
    tok,m=load_model();obj=torch.load('cache/exact_boundary_states.pt',weights_only=False)
    ss=obj['states'];meta=obj['metadata'];good=[i for i,x in enumerate(meta) if x['correct']];bad=[i for i,x in enumerate(meta) if not x['correct']]
    d=torch.load('cache/boundary_L23.pt',weights_only=False)[L]
    end=tok.convert_tokens_to_ids('</think>')
    # Norm(ones) gives its diagonal scale times one common scalar, which cancels in this projection.
    scale=m.model.norm(torch.ones(1024,device='cuda',dtype=torch.float32)).float()
    readout=(m.lm_head.weight[end].float()*scale).cpu()
    full=d['resid_end']-d['resid_bad']
    projected=readout*(full@readout)/(readout@readout)
    assert full@readout>0,'Donor write does not increase the closing-token linear readout'
    d['donor_resid_end']=d['resid_end'].clone();d['resid_end']=d['resid_bad']+projected;d['readout_direction']=readout
    v=d['v'];denom=d['bad']@v;delta=projected/denom
    torch.save({L:d},'cache/end_component_L23.pt');torch.save({L:d},'evidence/end_component_L23_direction.pt')
    reports={}
    for name,indices,kind in [('early',list(range(32)),'early'),('stalled_boundary',bad,'continue'),('successful_end',good,'end'),('answer',good,'answer')]:
        h=torch.cat([ss[i][L][kind+'_h'] for i in indices]).cuda();r=torch.cat([ss[i][L][kind+'_r'] for i in indices]).cuda()
        vv=v.cuda();dd=delta.cuda();bas=[];ed=[];agr=[];kl=[]
        for start in range(0,len(h),64):
            hh=h[start:start+64];rr=r[start:start+64];changed=rr+(hh@vv)[...,None]*dd
            aa=m.lm_head(m.model.norm(rr.to(torch.bfloat16))).float();bb=m.lm_head(m.model.norm(changed.to(torch.bfloat16))).float()
            ap=aa.log_softmax(-1);bp=bb.log_softmax(-1)
            bas.extend(ap.exp()[:,end].tolist());ed.extend(bp.exp()[:,end].tolist());agr.extend((aa.argmax(-1)==bb.argmax(-1)).tolist());kl.extend((ap.exp()*(ap-bp)).sum(-1).tolist())
        a=torch.tensor(bas);b=torch.tensor(ed)
        reports[name]={'n':len(a),'end_base_mean':a.mean().item(),'end_edit_mean':b.mean().item(),'end_edit_p90':b.quantile(.9).item(),'share_end_gt_10percent':(b>.1).float().mean().item(),'top1_agreement':sum(agr)/len(agr),'mean_kl':sum(kl)/len(kl)}
    evidence={'normalization':denom.item(),'full_write_norm':full.norm().item(),'projected_write_norm':projected.norm().item(),'shift_norm':delta.norm().item(),'write_readout_cosine':torch.nn.functional.cosine_similarity(full,readout,dim=0).item(),'groups':reports}
    write('evidence/end_component_L23_effects.json',evidence);print(json.dumps(evidence),flush=True)
if __name__=='__main__':main()
