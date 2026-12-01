from common import *
from model import load as load_model
sets=data();s=load('input/base.pt');r=load('directions03.pt')['4-6'];obs=load('conv-diagnostics04.pt')
U,S,Vh=torch.linalg.svd(r['v'].reshape(16,25),full_matrices=False)
u=U[:,0];spatial=Vh[0]
# A new rectified combination of existing convolutional channels. This is NOT
# equivalent to reweighting already-pooled activations: mixing precedes ReLU/pool.
mu_pre=torch.einsum('ncij,c->nij',obs['pre'],u).mean()
edit={k:v.clone() for k,v in s.items()}
edit['conv2.weight'][4]=torch.einsum('c,ckij->kij',u,s['conv2.weight'])
edit['conv2.bias'][4]=u@s['conv2.bias']-mu_pre
oldhead=s['head.weight'].reshape(10,16,25)[:,4,:]
mu_old=sets['derive']['h'].reshape(-1,16,25)[:,4,:].mean(0).cpu()
edit['head.bias']+=oldhead@mu_old
edit['head.weight'].reshape(10,16,25)[:,4,:]=0
torch.save({'u':u,'spatial':spatial,'singular_values':S,'mean_pre':mu_pre,'old_channel_mean':mu_old},'circuit06.pt')
m=load_model('input/base.pt').cuda();m.load_state_dict(edit)
fresh={}
for split in ['development','practice']:
    raw=load('input/'+split+'.pt');h=[]
    for x in raw['x'].split(512):h.append(m.activations(x.cuda())[1].flatten(1).cpu())
    fresh[split]=torch.cat(h)
ids=load('input/split.pt')
newsets={k:dict(ds,h=fresh['practice'].cuda() if k=='practice' else fresh['development'][ids[k]].cuda()) for k,ds in sets.items()}
hd=newsets['derive']['h'].reshape(-1,16,25)[:,4,:];q=hd@spatial.cuda()
z=sets['derive']['z'];y=sets['derive']['y'];top=z.topk(2,dim=1).indices
boundary=(((top[:,0]==4)&(top[:,1]==6))|((top[:,0]==6)&(top[:,1]==4)))&((z[:,4]-z[:,6]).abs()<2)&((y==4)|(y==6))
center=(q[boundary&(y==4)].mean()+q[boundary&(y==6)].mean())/2
scale=q[boundary].std().clamp_min(1e-6)
out={'rank1_fraction':float(S[0].square()/S.square().sum()),'mean_q_coat':float(q[boundary&(y==4)].mean()),'mean_q_shirt':float(q[boundary&(y==6)].mean()),'center':float(center),'scale':float(scale),'new_channel_positive_fraction':float((hd>0).float().mean())}
print('CIRCUIT',json.dumps(out),flush=True);write('diagnosis06.json',out)
weights=.25*spatial/scale.cpu()
edit['head.weight'].reshape(10,16,25)[4,4,:]=weights
edit['head.weight'].reshape(10,16,25)[6,4,:]=-weights
edit['head.bias'][4]-=.25*(center/scale).cpu();edit['head.bias'][6]+=.25*(center/scale).cpu()
evaluate('06-hidden-distributed-circuit',edit,newsets,
 'Replace low-amplitude channel4 with the leading channel mixture of the numerical coat/shirt contrast, before ReLU/maxpool. Center preactivation on derive-only observations; wire its spatial factor to coat/shirt at 0.5-logit-RMS margin strength. Compensate the removed old channel mean. Explicit coordinated conv2 and head edit.',__file__)
torch.save(newsets['diagnose']['h'].cpu(),'circuit06-diagnose-h.pt')
