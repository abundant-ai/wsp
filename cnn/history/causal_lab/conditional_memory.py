"""Frozen-feature memory prototype. This is NOT a fixed-CNN weight edit.

Inference uses the CNN and a labeled reference bank, never query labels.
Only uncertain predictions are queried against the bank. Exact input duplicates
are excluded. No fitting, optimizer, or backward pass is performed at inference.
"""
import hashlib,pathlib,torch
import torch.nn.functional as F
from model import load as load_model
def image_hashes(x):
    x=x.detach().cpu().contiguous()
    return [hashlib.sha256(a.numpy().tobytes()).hexdigest() for a in x]
class ConditionalMemory:
    def __init__(self,checkpoint,bank_path,device='cuda'):
        self.device=device;self.model=load_model(checkpoint).to(device)
        self.bank=torch.load(bank_path,map_location='cpu',weights_only=True)
        self.mean=self.bank['mean'].to(device);self.features=self.bank['features'].to(device);self.labels=self.bank['labels'].to(device)
        self.lookup={}
        for i,h in enumerate(self.bank['image_sha256']):self.lookup.setdefault(h,[]).append(i)
    @torch.inference_mode()
    def predict(self,x):
        rows={k:[] for k in ['base_z','base_prediction','prediction','gate','vote','vote_count','uncertain','excluded_duplicate_count']}
        for xx in x.split(256):
            _,b,z=self.model.activations(xx.to(self.device));top=z.topk(2,dim=1);uncertain=(top.values[:,0]-top.values[:,1])<1
            prediction=z.argmax(1);vote=prediction.clone();counts=torch.zeros(len(xx),device=self.device,dtype=torch.long);excluded=torch.zeros_like(counts)
            if uncertain.any():
                query=F.normalize(b.flatten(1)[uncertain]-self.mean,dim=1);sim=query@self.features.T
                positions=uncertain.nonzero().flatten();hashes=image_hashes(xx[uncertain.cpu()])
                for j,h in enumerate(hashes):
                    matches=self.lookup.get(h,[])
                    if matches:sim[j,matches]=-torch.inf;excluded[positions[j]]=len(matches)
                ii=sim.topk(5,dim=1).indices;vc=F.one_hot(self.labels[ii],10).sum(1);n,p=vc.max(1);vote[positions]=p;counts[positions]=n
            gate=uncertain&(counts>=4);result=torch.where(gate,vote,prediction)
            values={'base_z':z,'base_prediction':prediction,'prediction':result,'gate':gate,'vote':vote,'vote_count':counts,'uncertain':uncertain,'excluded_duplicate_count':excluded}
            for k in rows:rows[k].append(values[k].cpu())
        return {k:torch.cat(v) for k,v in rows.items()}
