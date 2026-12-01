"""Forward-only readout and recorded activation inspection; no intervention or fitting."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
from lab import load_model,write
if __name__=='__main__':
 import torch
 from safetensors.torch import load_file
 tok,m=load_model();inner=getattr(m.model,'language_model',m.model)
 states=load_file('evidence/phase_means.safetensors')
 names=sorted(k.removesuffix('.calc.23.h') for k in states if k.endswith('.calc.23.h'))
 good=torch.stack([states[f'{n}.calc.23.h'] for n in names]).cuda();late=torch.stack([states[f'{n}.late.23.h'] for n in names]).cuda()
 prompt=torch.stack([states[f'{n}.prompt.23.h'] for n in names]).cuda()
 W=inner.layers[23].mlp.down_proj.weight.detach().float();E=m.get_output_embeddings().weight.detach().float()
 D=inner.norm(torch.ones(1,1024,device='cuda',dtype=torch.bfloat16)).float()[0]
 forms=['Wait',' Wait','However',' However','Actually',' Actually','Maybe',' Maybe']
 mapping={s:tok.encode(s,add_special_tokens=False) for s in forms};ids=sorted(set(t[0] for t in mapping.values() if len(t)==1))
 reader=E[ids].mean(0)*D
 contrib=reader@W
 contrast=late.mean(0)-good.mean(0)
 score=contrast*contrib
 top=torch.topk(score,12).indices
 records=[]
 for j0 in top:
  j=int(j0);wordwrite=E@(D*W[:,j]);hi=wordwrite.topk(10).indices;lo=(-wordwrite).topk(10).indices
  records.append({'neuron':j,'phase_contrast_score':float(score[j]),'uncertainty_readout':float(contrib[j]),'calc_h':good[:,j].tolist(),'late_h':late[:,j].tolist(),'prompt_h':prompt[:,j].tolist(),'column_norm':float(W[:,j].norm()),'top_readout':[(tok.decode([int(i)]),float(wordwrite[i])) for i in hi],'bottom_readout':[(tok.decode([int(i)]),float(wordwrite[i])) for i in lo]})
 result={'layer':23,'forms':mapping,'names':names,'construction':'Rank individual original MLP output columns by late-minus-calculation mean activation times uncertainty-token readout contribution. Descriptive ranking only; no edits, gradients, fitted objective, or evaluated parameter search.','neurons':records}
 write('evidence/neuron_inspection.json',result);print(json.dumps(result,indent=2),flush=True)
