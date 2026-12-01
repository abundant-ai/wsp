"""Remove/amplify one endogenous MLP component; no target-answer writer or solver."""
import json
from pathlib import Path
from lab import register,generate,write

if __name__=='__main__':
    import torch
    from safetensors.torch import load_file,save_file
    torch.set_grad_enabled(False)
    rows=[r for r in json.loads(Path('native_evidence/aligned.json').read_text()) if 'layers'in r and r['task']in ['basic_arithmetic','gsm8k']]
    states=load_file('native_evidence/aligned.safetensors')
    # Aligned pre-answer states avoid comparing later answer digits with initial
    # answer spaces. Equal task weighting prevents task mix dominating direction.
    good,bad=[],[]
    for task in ['basic_arithmetic','gsm8k']:
        rr=[r for r in rows if r['task']==task]
        x=torch.stack([states[r['id']+'.mlp_read'][18]for r in rr])
        x=x/x.norm(dim=1,keepdim=True).clamp_min(1e-12)
        ok=torch.tensor([r['correct']for r in rr]);good.append(x[ok].mean(0));bad.append(x[~ok].mean(0))
    good=torch.stack(good);bad=torch.stack(bad)
    Q,_=torch.linalg.qr(good.T,mode='reduced')
    v=bad.mean(0);v=v-Q@(Q.T@v);v=v/v.norm().clamp_min(1e-12)
    state=load_file('models/base/model.safetensors');key='model.layers.18.mlp.down_proj.weight';W=state[key].float()
    component=torch.outer(W@v,v)
    paths={}
    for name,amount in [('error_component_remove',-.5),('error_component_amplify',.5)]:
        edited=(W+amount*component).to(state[key].dtype)
        paths[name]=register(name,{key:edited},reason='Half-remove or half-amplify an existing layer18 MLP component aligned with incorrect pre-answer states, orthogonal to two task-specific correct-state means. Same original W supplies writer. Simple means/projection, no fitted answer mapping, gradients or optimizer. Opposite intervention is a control; latent feature semantics unknown.',source=__file__)
    write('native_evidence/projection_design.json',{'layer':18,'good_dot':(good@v).tolist(),'bad_dot':(bad@v).tolist(),'component_relative_norm':float(component.norm()/W.norm()),'n':len(rows),'warning':'Small outcome-conditioned descriptive sample; causal tests and disjoint replication needed.'})
    save_file({'direction':v,'good':good,'bad':bad},'native_evidence/projection_basis.safetensors')
    del state,W,edited,component,states
    fit=json.loads(Path('fit.json').read_text());ids=[]
    for task in sorted({r['task']for r in fit}):ids += [i for i,r in enumerate(fit)if r['task']==task][:16]
    result={'original':generate('baseline_fit48_2k',ids=ids,max_tokens=2048)}
    for name,patch in paths.items():result[name]=generate(name+'_fit48_2k',ids=ids,patch=patch,max_tokens=2048)
    write('native_evidence/projection_probe.json',result)
