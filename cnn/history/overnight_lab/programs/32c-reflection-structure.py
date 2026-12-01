from lab import *
check_open()
s=state('iter-32.pt'); h=s['head.weight'].view(10,16,5,5)
n=cached('i17-footwear-offset-practice'); m=cached('i04-mirror-practice')
# Conv tensors have not changed since the mirrored probe; update only head biases.
mi={**m,'z':m['z']+(s['head.bias']-state('initial.pt')['head.bias'])}
y=n['y']; clothing=torch.isin(y,torch.tensor([0,1,2,3,4,6,8]))
b=n['b'][clothing]; bm=m['b'][clothing].flip(-1)
center=b.mean((0,2,3),keepdim=True); c=b-center; d=bm-bm.mean((0,2,3),keepdim=True)
corr=(c*d).sum((0,2,3))/(c.square().sum((0,2,3))*d.square().sum((0,2,3))).sqrt().clamp_min(1e-10)
asym=(h-h.flip(-1))/2
# No edited scores are calculated here: these are contributions already in the model.
contrib=torch.einsum('nkhw,ckhw->nc',n['b'],asym)
r={'same_channel_reflection_correlation':corr.tolist(),'feature_reflection_rms':(b-bm).square().mean((0,2,3)).sqrt().tolist(),'feature_rms':b.square().mean((0,2,3)).sqrt().tolist(),'head_asymmetric_norm_fraction':(asym.flatten(1).norm(dim=1)/h.flatten(1).norm(dim=1)).tolist(),'natural_metrics':metrics(n['z'],y),'reflected_metrics':metrics(mi['z'],y),'class_mean_asymmetric_logits':[contrib[y==k].mean(0).tolist() for k in range(10)],'asymmetric_logit_std':contrib.std(0).tolist(),'per_channel_asymmetric_head_norm':asym.square().sum((0,2,3)).sqrt().tolist()}
# Spatial support of the head's asymmetric component, for physical interpretation.
r['clothing_asym_by_channel']={str(k):{str(c):asym[c,k].tolist() for c in [0,2,3,4,6]} for k in range(16)}
write('diagnostics/i32c-reflection-structure.json',r)
small={k:v for k,v in r.items() if k!='clothing_asym_by_channel'};print('REFLECTION_STRUCTURE',json.dumps(small))
record={'name':'i32c-reflection-structure','source':__file__,'source_hash':sha(__file__),'checkpoint':'iter-32.pt','checkpoint_hash':sha('iter-32.pt'),'inputs':{x:sha('cache/'+x+'.pt') for x in ['i17-footwear-offset-practice','i04-mirror-practice']},'new_model_evaluations':0,'cached_score_operations':'Only exact bias update to previously observed mirrored logits and decomposition of existing head contributions; no candidate scoring.'}
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append(record);write(p,rows)
write('research-state.json',{'iteration':32,'incumbent':'iter-32.pt','next':'Inspect feature equivariance and asymmetric head contributions. Shirt-offset confidence groups overlap; no shirt sharpening candidate justified.'})
