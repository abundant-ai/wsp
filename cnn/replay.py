"""Replay accepted fresh-agent formulas, or evaluate frozen CNNs on Fashion-MNIST."""
import argparse,json
from pathlib import Path
import torch
from experiment import get_data,load_model,predict
from edits import apply
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--evaluate',choices=['holdout','official']);p.add_argument('--threads',type=int,default=4);a=p.parse_args();torch.set_num_threads(a.threads)
 initial=torch.load(ROOT/'checkpoints/epoch-3.pt',weights_only=True)
 edited=apply(initial);saved=torch.load(ROOT/'checkpoints/fresh-agent-edited.pt',weights_only=True)
 equal={k:torch.equal(v,saved[k]) for k,v in edited.items()}
 max_error=max(float((v-saved[k]).abs().max()) for k,v in edited.items())
 # SVD implementation differences may change low-order bits across BLAS versions.
 if not all(equal.values()) and max_error>1e-5:raise AssertionError({'equal':equal,'max_error':max_error})
 print(json.dumps({'formula_replay_bit_exact':all(equal.values()),'max_absolute_error':max_error,'changed_parameters':{k:int((initial[k]!=v).sum()) for k,v in saved.items()}},indent=2))
 if a.evaluate:
  x,y=get_data('test' if a.evaluate=='official' else 'train')
  if a.evaluate=='holdout':
   ix=torch.load(ROOT/'checkpoints/partitions.pt',weights_only=True)['selection'];x,y=x[ix],y[ix]
  scores={}
  for name in ['epoch-3','overnight-edited','fresh-agent-edited','epoch-15']:
   z=predict(load_model(ROOT/'checkpoints'/f'{name}.pt'),x);scores[name]={'correct':int((z.argmax(1)==y).sum()),'n':len(y)}
  print(json.dumps({'split':a.evaluate,'scores':scores},indent=2))
if __name__=='__main__':main()
