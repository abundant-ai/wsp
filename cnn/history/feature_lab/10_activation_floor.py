from common import *
sets=data();s=load('input/base.pt');h=sets['derive']['h'].reshape(-1,16,25)
# Most learned channels are positive at >90% of pooled locations. Test whether
# low-amplitude channel responses are noise by raising their activation floor.
# A single unlabeled 20th percentile per channel; no per-channel performance fit.
t=torch.quantile(h.permute(1,0,2).flatten(1),.20,dim=1)
edit={k:v.clone() for k,v in s.items()};edit['conv2.bias']-=t.cpu()
newsets={}
for key,ds in sets.items():
    hh=F.relu(ds['h'].reshape(-1,16,25)-t[None,:,None]).flatten(1)
    newsets[key]=dict(ds,h=hh)
# Preserve unconditional mean logits exactly on the derivation pool.
dm=(sets['derive']['h']-newsets['derive']['h']).mean(0).cpu()
edit['head.bias']+=s['head.weight']@dm
torch.save({'threshold':t.cpu(),'mean_activation_removed':dm},'floor10.pt')
print('FLOOR',json.dumps({'threshold':t.tolist(),'before_positive':(h>0).float().mean((0,2)).tolist(),'after_positive':(newsets['derive']['h'].reshape(-1,16,25)>0).float().mean((0,2)).tolist()}),flush=True)
evaluate('10-numerical-activation-floor',edit,newsets,
 'Raise each conv2 bias threshold by the unlabeled 20th percentile of its pooled activation, then compensate the resulting unconditional mean-logit shift. This clips weak numerical feature responses without naming them. Pool/ReLU identity makes the cached intervention exactly realizable by conv2 bias edits.',__file__)
