"""Forward-only interaction audit around the selected diagnostic pathway.

No checkpoint is edited or selected. Probe paired incoming connections to conv2
channel5 to distinguish additive evidence from ReLU/max-pool interactions.
"""
import pathlib,json,torch
import torch.nn.functional as F
torch.set_num_threads(4);torch.set_grad_enabled(False)
ROOT=pathlib.Path(__file__).resolve().parents[1];A=ROOT/'artifacts/causal-run/remote';OUT=ROOT/'artifacts/mechanistic-audit'
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
s=load(A/'weight-submission.pt');d=load(A/'cache/discovery-clean.pt');a=d['a'];pre=d['pre2'];b=d['b'];z=d['z'];y=d['y'];pred=z.argmax(1);ok=pred==y
groups={'shirt_as_pullover':(y==6)&(pred==2),'correct_shirt':(y==6)&(pred==6),'correct_pullover':(y==2)&(pred==2),'pullover_as_shirt':(y==2)&(pred==6)}
target=5;head=s['head.weight'].reshape(10,16,25)[:,target];parts=[F.conv2d(a[:,i:i+1],s['conv2.weight'][target:target+1,i:i+1]) for i in range(8)]
def ablate(channels):
    new=pre[:,target:target+1]-sum(parts[c] for c in channels)
    hh=F.max_pool2d(F.relu(new),2).flatten(1)
    return z+(hh-b[:,target].flatten(1))@head.T
single={c:ablate([c]) for c in range(8)}
# Check the efficient intervention against a literal full-layer weight ablation.
weight=s['conv2.weight'].clone();weight[target,3]=0
literal=F.linear(F.max_pool2d(F.relu(F.conv2d(a,weight,s['conv2.bias'])),2).flatten(1),s['head.weight'],s['head.bias'])
error=float((literal-single[3]).abs().max());diff=int((literal.argmax(1)!=single[3].argmax(1)).sum());assert error<5e-5 and diff==0
report=[]
for c in range(8):
    if c==3:continue
    joint=ablate([3,c]);linear=single[3]+single[c]-z;interaction=(joint[:,6]-joint[:,2])-(linear[:,6]-linear[:,2]);after=joint.argmax(1)==y
    r={'ablated_sources':[3,c],'target':target,'overall_gain_pp':float((after.double()-ok.double()).mean()*100),'overall_rescues':int((~ok&after).sum()),'overall_regressions':int((ok&~after).sum()),'groups':{}}
    for name,mask in groups.items():r['groups'][name]={'mean_interaction_margin':float(interaction[mask].mean()),'mean_absolute_interaction_margin':float(interaction[mask].abs().mean()),'rescues':int((mask&~ok&after).sum()),'regressions':int((mask&ok&~after).sum())}
    report.append(r)
out={'scope':'discovery-only interaction diagnostics; no candidate selected','literal_ablation_verification_max_error':error,'literal_ablation_prediction_disagreements':diff,'interventions':report}
(OUT/'interactions.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
