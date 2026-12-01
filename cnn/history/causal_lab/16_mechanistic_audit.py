"""Exact logit attribution plus forward-only connection ablations.

Uses only the fixed discovery subset. No gradients, fitted probes, retrieval
classifier, weight-candidate search, checkpoint edits or final evaluation.
The exhaustive ablation table is a circuit diagnostic, not a model selector.
"""
import pathlib,json,hashlib,time,torch
import torch.nn.functional as F
torch.set_num_threads(4);torch.set_grad_enabled(False)
ROOT=pathlib.Path(__file__).resolve().parents[1];A=ROOT/'artifacts/causal-run/remote'
OUT=ROOT/'artifacts/mechanistic-audit';OUT.mkdir(exist_ok=True)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
s=load(A/'weight-submission.pt');d=load(A/'cache/discovery-clean.pt');a=d['a'];pre=d['pre2'];b=d['b'];z=d['z'];y=d['y'];pred=z.argmax(1)
groups={'shirt_as_pullover':(y==6)&(pred==2),'correct_shirt':(y==6)&(pred==6),'correct_pullover':(y==2)&(pred==2),'pullover_as_shirt':(y==2)&(pred==6)}
head=s['head.weight'].reshape(10,16,5,5)
contribution=b*(head[6]-head[2]);bias=s['head.bias'][6]-s['head.bias'][2]
reconstruction=contribution.flatten(1).sum(1)+bias
logit_error=float((reconstruction-(z[:,6]-z[:,2])).abs().max());assert logit_error<5e-5
attribution={name:{'n':int(mask.sum()),'mean_margin_6_minus_2':float((z[mask,6]-z[mask,2]).mean()),'mean_channel_contributions':contribution[mask].sum((2,3)).mean(0).tolist(),'mean_bias_contribution':float(bias)} for name,mask in groups.items()}
print('ATTRIBUTION',json.dumps(attribution),flush=True)
# Exact preactivation contributions of each incoming conv1 channel. Do not treat
# them as additive OUTPUT effects: ReLU and max-pooling will be recomputed below.
parts=[F.conv2d(a[:,i:i+1],s['conv2.weight'][:,i:i+1]) for i in range(8)]
pre_error=float((sum(parts)+s['conv2.bias'][None,:,None,None]-pre).abs().max());assert pre_error<5e-5
base_ok=pred==y;rows=[];deltas=[];predictions=[];started=time.monotonic()
for source in range(8):
    for target in range(16):
        old=pre[:,target:target+1];new=old-parts[source][:,target:target+1]
        pooled,indices=F.max_pool2d(F.relu(new),2,return_indices=True)
        _,old_indices=F.max_pool2d(F.relu(old),2,return_indices=True)
        delta_b=pooled[:,0]-b[:,target]
        delta_z=delta_b.flatten(1)@head[:,target].flatten(1).T
        zz=z+delta_z;pp=zz.argmax(1);ok=pp==y;dm=delta_z[:,6]-delta_z[:,2]
        active=(pooled>0)|(b[:,target:target+1]>0)
        r={'source_conv1':source,'target_conv2':target,'parameter_count':9,'weight_norm':float(s['conv2.weight'][target,source].norm()),'accuracy':float(ok.double().mean()*100),'gain_pp':float((ok.double()-base_ok.double()).mean()*100),'rescues':int((~base_ok&ok).sum()),'regressions':int((base_ok&~ok).sum()),'relu_state_changed_fraction':float(((old>0)!=(new>0)).float().mean()),'active_pool_winner_changed_fraction':float(((indices!=old_indices)&active).sum()/active.sum().clamp_min(1)),'groups':{}}
        for name,mask in groups.items():r['groups'][name]={'mean_margin_change_6_minus_2':float(dm[mask].mean()),'rescues':int((~base_ok&ok&mask).sum()),'regressions':int((base_ok&~ok&mask).sum())}
        rows.append(r);deltas.append(dm);predictions.append(pp)
    print('Completed input-channel ablations',source,flush=True)
# Necessity/sufficiency are not inferred merely from attribution rank. Keep every
# result, including collateral damage, rather than reporting only a successful patch.
top=sorted(rows,key=lambda r:r['groups']['shirt_as_pullover']['mean_margin_change_6_minus_2'],reverse=True)[:5]
report={'scope':'discovery-only mechanistic diagnostic; no weight candidate selected','n':len(y),'baseline_accuracy':float(base_ok.double().mean()*100),'target_margin':'shirt(6) minus pullover(2)','logit_reconstruction_max_error':logit_error,'conv2_preactivation_reconstruction_max_error':pre_error,'attribution':attribution,'ablations':rows,'largest_error_margin_effects':top,'seconds':time.monotonic()-started,'source_sha256':sha(pathlib.Path(__file__)),'checkpoint_sha256':sha(A/'weight-submission.pt'),'cache_sha256':sha(A/'cache/discovery-clean.pt')}
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
torch.save({'ids':d['ids'],'y':y,'base_z':z,'margin_contributions':contribution,'edge_margin_deltas':torch.stack(deltas,1),'edge_predictions':torch.stack(predictions,1)},OUT/'per-example.pt')
print('TOP_ERROR_MARGIN_EFFECTS',json.dumps(top),flush=True)
print('VERIFIED',json.dumps({'logit_max_error':logit_error,'preactivation_max_error':pre_error,'edges':len(rows),'seconds':report['seconds']}),flush=True)
