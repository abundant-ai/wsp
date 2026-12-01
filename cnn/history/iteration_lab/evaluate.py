"""Author-only evaluation after immutable freeze and exact edit replay."""
import json
from pathlib import Path
import numpy as np
import torch
from experiment import get_data,digest,write_json
from iteration_lab.model import load

def compare(a,b,y):
 aa=(a.argmax(1)==y).numpy();bb=(b.argmax(1)==y).numpy();fixed=int((~aa&bb).sum());lost=int((aa&~bb).sum());n=len(y)
 rng=np.random.default_rng(404);draws=rng.multinomial(n,[fixed/n,lost/n,1-(fixed+lost)/n],size=10000);ci=np.quantile((draws[:,0]-draws[:,1])*100/n,[.025,.975])
 return {'before_pct':float(aa.mean()*100),'after_pct':float(bb.mean()*100),'gain_pp':100*(fixed-lost)/n,'ci95_pp':ci.tolist(),'fixed':fixed,'regressed':lost}
@torch.inference_mode()
def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 root=Path('artifacts/iteration-run');e=root/'editor';a=root/'author';freeze=json.loads((e/'freeze.json').read_text());audit=json.loads((e/'audit.json').read_text());assert audit['all_bit_exact']
 assert digest(e/'final.pt')==freeze['hash'];assert digest(e/'ledger.json')==freeze['ledger_hash']
 protocol=json.loads((a/'protocol.json').read_text())
 paths={'initial':e/'initial.pt',**{str(i):e/f'iter-{i:02}.pt' for i in range(1,51)},'reference':a/'epoch-15.pt'}
 for i in range(1,51):assert digest(paths[str(i)])==freeze['iterations'][str(i)]['hash']
 assert digest(paths['initial'])==protocol['sha256']['editor/initial.pt'];assert digest(paths['reference'])==protocol['sha256']['author/epoch-15.pt']
 hashes={k:digest(p) for k,p in paths.items()};lock=a/'evaluation-lock.json'
 if lock.exists():assert json.loads(lock.read_text())==hashes
 write_json(lock,hashes)
 models={};owners={}
 for k,p in paths.items():
  if hashes[k] not in models:models[hashes[k]]=load(p).cuda()
  owners[k]=hashes[k]
 report={'protocol':protocol,'audit':audit,'freeze':freeze,'splits':{},'changes':{},'hashes':hashes}
 data={}
 for name in ['confirmation','holdout']:
  d=torch.load(a/(name+'.pt'),weights_only=True);data[name]=(d['x'],d['y'])
 data['official_test']=get_data('test')
 for split,(x,y) in data.items():
  unique={h:torch.cat([m(b.cuda()).cpu() for b in x.split(512)]) for h,m in models.items()};z={k:unique[h] for k,h in owners.items()}
  result={'examples':len(y),'initial_pct':float((z['initial'].argmax(1)==y).double().mean()*100),'reference_pct':float((z['reference'].argmax(1)==y).double().mean()*100),'iterations':{str(i):compare(z['initial'],z[str(i)],y) for i in range(1,51)}}
  result['final']=result['iterations']['50'];result['final_vs_reference']=compare(z['reference'],z['50'],y)
  result['final_vs_10']=compare(z['10'],z['50'],y);report['splits'][split]=result
  torch.save({'y':y,**z},a/(split+'-predictions.pt'))
 original=load(e/'initial.pt').state_dict();final=load(e/'final.pt').state_dict();report['changes']={k:int((v!=final[k]).sum()) for k,v in original.items()}
 Path('results').mkdir(exist_ok=True);write_json(Path('results/iteration-run.json'),report)
 print(json.dumps({'usage':audit,'changes':report['changes'],'splits':{k:{n:v for n,v in r.items() if n!='iterations'} for k,r in report['splits'].items()}},indent=2))
if __name__=='__main__':main()
